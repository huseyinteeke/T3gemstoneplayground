# el_hazirla.py — el noktaları modelini (MediaPipe Hands "hand_landmark_full", Apache 2.0) kart için hazırlar:
# girişi NV12'ye çevirir (renk dönüşümü modelin ilk katmanı, kartta C7x'te çalışır), gereksiz çıkışları atar.
# Kullanım:
#   1) python el_hazirla.py --indir       (TFLite dosyasını indirir)
#   2) python -m tf2onnx.convert --tflite onnx/ti/hand_landmark_full.tflite \
#          --output onnx/ti/hand_landmark_full.onnx --opset 13       (tensorflow + tf2onnx gerekir, bir kez)
#   3) python el_hazirla.py               (onnx/el.onnx yazar)
# Çıktı: onnx/el.onnx  girişler: y [1,1,224,224] uint8, uv [1,112,112,2] uint8 (ortak.el_kirp'in çıktısı)
#                      çıkışlar: noktalar [1,63] (21 nokta x (x, y, z), 224 piksellik kırpmada), var [1,1] (el var mı, 0..1)
import os
import sys
import urllib.request

import numpy as np
import onnx
import torch
from onnx import compose, helper

from ortak import EL, ModelIciOnIsleme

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
opset = mp.opset_import[0].version

# 4) Ön kısım: NV12 -> RGB (0..255), normalizasyon yok
on = ModelIciOnIsleme(normalize=False).eval()
y = torch.zeros(1, 1, EL, EL, dtype=torch.uint8)
uv = torch.zeros(1, EL // 2, EL // 2, 2, dtype=torch.uint8)
torch.onnx.export(on, (y, uv), "onnx/ti/el_on_kisim.onnx", input_names=["y", "uv"], output_names=["rgb_on"],
                  opset_version=opset, dynamo=False)
on_model = onnx.load("onnx/ti/el_on_kisim.onnx")
on_model.ir_version = mp.ir_version
on_model = compose.add_prefix(on_model, prefix="on_", rename_inputs=False, rename_outputs=False)
birlesik = compose.merge_models(on_model, mp, io_map=[("rgb_on", "rgb")])
onnx.checker.check_model(birlesik)
onnx.save(birlesik, "onnx/el.onnx")

# 5) Kontrol: aynı görüntüde birleşik model ile özgün model (NHWC, 0..1 RGB) aynı sonucu vermeli
import onnxruntime as ort
rng = np.random.default_rng(0)
Y = rng.integers(16, 236, (1, 1, EL, EL), dtype=np.uint8)
UV = rng.integers(16, 241, (1, EL // 2, EL // 2, 2), dtype=np.uint8)
with torch.no_grad():
    rgb = on(torch.from_numpy(Y), torch.from_numpy(UV)).numpy() / 255.0
a = ort.InferenceSession("onnx/el.onnx", providers=["CPUExecutionProvider"]).run(None, {"y": Y, "uv": UV})
b = ort.InferenceSession(ONX, providers=["CPUExecutionProvider"]).run(
    ["Identity", "Identity_1"], {"input_1": rgb.transpose(0, 2, 3, 1).astype(np.float32)})
fark = max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max())
print(f"onnx/el.onnx hazır: {len(birlesik.graph.node)} düğüm, çıkışlar {[o.name for o in birlesik.graph.output]}, "
      f"özgün modele göre en büyük fark {fark:.5f}", "(tamam)" if fark < 1e-3 else "UYARI")
