# el_hazirla.py — el noktaları modelini (MediaPipe Hands "hand_landmark_full", Apache 2.0) kart için hazırlar:
# önüne el kırpması ve renk dönüşümü eklenir (ortak.ElKirpma; kartta C7x_1'de çalışır), gereksiz çıkışlar atılır.
# Kullanım:
#   1) python derleme/el_hazirla.py --indir       (TFLite dosyasını indirir)
#   2) python -m tf2onnx.convert --tflite onnx/ti/hand_landmark_full.tflite \
#          --output onnx/ti/hand_landmark_full.onnx --opset 13       (tensorflow + tf2onnx gerekir, bir kez)
#   3) python derleme/el_hazirla.py               (onnx/el.onnx ve onnx/el_kirpik.onnx yazar)
# Çıktılar:
#   onnx/el.onnx         kartın modeli. Girişler: y [1,1,640,640] uint8, uv [1,320,320,2] uint8 (iskelet modelinin
#                        girişiyle aynı tampon) ve kırpma ağırlıkları ay, bxT, sec, auv, bcT (ortak.ElKirpmaGirdileri)
#   onnx/el_kirpik.onnx  aynı model, kırpılmış giriş alır: y [1,1,224,224], uv [1,112,112,2] (PC'de özellik çıkarma
#                        için hızlı yol; kırpma numpy'de ortak.el_kirp_model_ici ile yapılır)
#   Çıkışlar: noktalar [1,63] (21 nokta x (x, y, z), 224 piksellik kırpmada), var [1,1] (el var mı, 0..1)
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import os
import sys
import urllib.request

import numpy as np
import onnx
import torch
from onnx import compose, helper

import ortak
from ortak import EL, POZ

ADRES = "https://storage.googleapis.com/mediapipe-assets/hand_landmark_full.tflite"
TFL, ONX = "onnx/ti/hand_landmark_full.tflite", "onnx/ti/hand_landmark_full.onnx"

if "--indir" in sys.argv:
    os.makedirs("onnx/ti", exist_ok=True)
    urllib.request.urlretrieve(ADRES, TFL + ".part")
    os.replace(TFL + ".part", TFL)
    print("indirildi:", TFL, "-> şimdi tf2onnx ile ONNX'e çevirin (dosyanın başındaki 2. adım)")
    sys.exit(0)
if not os.path.exists(ONX):
    sys.exit(f"{ONX} yok: önce dosyanın başındaki 1. ve 2. adımları çalıştırın")


def mediapipe():
    """MediaPipe modeli: NCHW "rgb" (0..255) girişli, yalnız noktalar ve var çıkışlı."""
    mp = onnx.load(ONX)
    g = mp.graph
    # 1) NHWC girişini ve onu çeviren Transpose'u kaldır: model doğrudan NCHW "rgb" okur
    tr = [n for n in g.node if n.op_type == "Transpose" and n.input[0] == g.input[0].name]
    assert len(tr) == 1, "beklenen giriş Transpose'u bulunamadı"
    tr = tr[0]
    for n in g.node:
        for i, ad in enumerate(n.input):
            if ad == tr.output[0]:
                n.input[i] = "rgb"
    g.node.remove(tr)
    g.input.remove(g.input[0])
    g.input.append(helper.make_tensor_value_info("rgb", onnx.TensorProto.FLOAT, [1, 3, EL, EL]))
    # 2) 0..1 ölçeği ilk evrişimin ağırlıklarına katılır (ön kısım 0..255 RGB verir): ek işlem yok
    ilk = [n for n in g.node if "rgb" in n.input][0]
    assert ilk.op_type == "Conv"
    w = [t for t in g.initializer if t.name == ilk.input[1]][0]
    dizi = onnx.numpy_helper.to_array(w).astype(np.float32) / 255.0
    w.CopyFrom(onnx.numpy_helper.from_array(dizi, w.name))
    # 3) Yalnız 2D noktalar (Identity) ve el var mı (Identity_1) kalsın; kullanılmayan düğümler atılır
    cikislar = {"Identity": "noktalar", "Identity_1": "var"}
    for o in list(g.output):
        if o.name not in cikislar:
            g.output.remove(o)
    for n in g.node:
        for i, ad in enumerate(n.output):
            if ad in cikislar:
                n.output[i] = cikislar[ad]
    for o in g.output:
        o.name = cikislar[o.name]
    gerekli = {o.name for o in g.output}
    for n in reversed(list(g.node)):              # düğümler sıralı: tüketiciden üreticiye doğru gidilir
        if any(o in gerekli for o in n.output):
            gerekli.update(n.input)
        else:
            g.node.remove(n)
    for t in list(g.initializer):
        if t.name not in gerekli:
            g.initializer.remove(t)
    return mp


def on_kisim(modul, girisler, adlar, dosya, mp):
    torch.onnx.export(modul, girisler, dosya, input_names=adlar, output_names=["rgb_on"],
                      opset_version=mp.opset_import[0].version, dynamo=False)
    on = onnx.load(dosya)
    on.ir_version = mp.ir_version
    return compose.add_prefix(on, prefix="on_", rename_inputs=False, rename_outputs=False)


mp = mediapipe()
u8 = torch.uint8
# Kartın modeli: kırpma + renk dönüşümü + MediaPipe
kirp_adlar = ["y", "uv", "ay", "bxT", "sec", "auv", "bcT"]
kirp_giris = (torch.zeros(1, 1, POZ, POZ, dtype=u8), torch.zeros(1, POZ // 2, POZ // 2, 2, dtype=u8),
              torch.zeros(1, 1, EL, POZ), torch.zeros(1, 1, POZ, EL), torch.zeros(1, 1, 2 * EL, EL),
              torch.zeros(1, 1, EL, POZ), torch.zeros(1, 1, POZ, EL // 2))
on = on_kisim(ortak.ElKirpma().eval(), kirp_giris, kirp_adlar, "onnx/ti/el_kirpma.onnx", mp)
birlesik = compose.merge_models(on, mp, io_map=[("rgb_on", "rgb")])
onnx.checker.check_model(birlesik)
onnx.save(birlesik, "onnx/el.onnx")
# PC'nin hızlı yolu: kırpılmış NV12 girişli
on2 = on_kisim(ortak.ModelIciOnIsleme().eval(), (torch.zeros(1, 1, EL, EL, dtype=u8),
                                                   torch.zeros(1, EL // 2, EL // 2, 2, dtype=u8)),
               ["y", "uv"], "onnx/ti/el_on_kisim.onnx", mediapipe())
birlesik2 = compose.merge_models(on2, mediapipe(), io_map=[("rgb_on", "rgb")])
onnx.checker.check_model(birlesik2)
onnx.save(birlesik2, "onnx/el_kirpik.onnx")

# Kontrol: kırpmalı model = numpy kırpma + kırpık model (gerçek kareler ve rastgele kutular)
import onnxruntime as ort
a_s = ort.InferenceSession("onnx/el.onnx", providers=["CPUExecutionProvider"])
b_s = ort.InferenceSession("onnx/el_kirpik.onnx", providers=["CPUExecutionProvider"])
rng = np.random.default_rng(0)
Y = rng.integers(16, 236, (1, 1, POZ, POZ), dtype=np.uint8)
UV = rng.integers(16, 241, (1, POZ // 2, POZ // 2, 2), dtype=np.uint8)
gir = ortak.ElKirpmaGirdileri()
fark = []
for aci in (0.3, 1.6, -2.9, -1.4):
    m = ortak.el_kirpma((300.0, 280.0, 150.0, aci))
    a = a_s.run(None, {"y": Y, "uv": UV, **gir(m)})
    y, uv = ortak.el_kirp_model_ici(Y[0, 0], UV[0], m, yuvarla=False)
    # kırpık model uint8 alır: yuvarlama farkı (< 0,5 gri seviye) beklenir
    b = b_s.run(None, {"y": np.clip(np.rint(y), 0, 255).astype(np.uint8)[None, None],
                       "uv": np.clip(np.rint(uv), 0, 255).astype(np.uint8)[None]})
    fark.append(np.abs(a[0] - b[0]).reshape(21, 3)[:, :2].max())
print(f"onnx/el.onnx hazır: {len(birlesik.graph.node)} düğüm, girişler {[i.name for i in birlesik.graph.input]}; "
      f"kırpık modelle en büyük nokta farkı {max(fark):.2f} px (yuvarlama kadar)")
