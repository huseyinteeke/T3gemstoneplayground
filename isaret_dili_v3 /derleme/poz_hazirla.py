# poz_hazirla.py — TI'ın iskelet modelini (KD-7060, YOLOX-s-pose, COCO 17 nokta) indirir ve girişini
# NV12'ye çevirir: renk dönüşümü (YUV -> BGR) modelin ilk katmanı olur, kartta C7x'te çalışır.
# Kullanım:  python derleme/poz_hazirla.py
# Çıktı:     onnx/poz.onnx (girişler: y [1,1,640,640] uint8, uv [1,320,320,2] uint8; çıkış: detections [N,57])
#            onnx/poz.prototxt (TIDL'in algılama katmanı tanımı; derle.py kullanır)
# Not: TI'ın hazır derlenmiş dosyaları daha yeni bir TIDL (11_00_08) ile derlendiği için bizim araçlarımızla
#      (11_00_06) çalışmıyor; model derle.py ile yeniden derlenir.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import os
import urllib.request

import numpy as np
import onnx
import torch
from onnx import compose

from ortak import POZ, ModelIciOnIsleme

ADRES = "https://software-dl.ti.com/jacinto7/esd/modelzoo/11_00_00/models/vision/keypoint/coco/edgeai-yolox/"
AD = "yolox_s_pose_ti_lite_640_20220301_model"
os.makedirs("onnx/ti", exist_ok=True)
for uzanti in (".onnx", ".prototxt"):
    hedef = f"onnx/ti/{AD}{uzanti}"
    if not os.path.exists(hedef):
        print("indiriliyor:", AD + uzanti, flush=True)
        urllib.request.urlretrieve(ADRES + AD + uzanti, hedef + ".part")
        os.replace(hedef + ".part", hedef)

ti = onnx.load(f"onnx/ti/{AD}.onnx")
opset = ti.opset_import[0].version

# 1) Ön kısım: NV12 -> BGR (0..255; TI modeli 0..255 BGR bekler)
on = ModelIciOnIsleme(bgr=True).eval()
y = torch.zeros(1, 1, POZ, POZ, dtype=torch.uint8)
uv = torch.zeros(1, POZ // 2, POZ // 2, 2, dtype=torch.uint8)
torch.onnx.export(on, (y, uv), "onnx/ti/on_kisim.onnx", input_names=["y", "uv"], output_names=["bgr"],
                  opset_version=opset, dynamo=False)
on_model = onnx.load("onnx/ti/on_kisim.onnx")
on_model.ir_version = ti.ir_version
on_model = compose.add_prefix(on_model, prefix="on_", rename_inputs=False, rename_outputs=False)

# 2) Birleştir: ön kısmın "bgr" çıkışı TI modelinin "images" girişine bağlanır
birlesik = compose.merge_models(on_model, ti, io_map=[("bgr", "images")])
onnx.checker.check_model(birlesik)
onnx.save(birlesik, "onnx/poz.onnx")
with open(f"onnx/ti/{AD}.prototxt") as f, open("onnx/poz.prototxt", "w") as g:
    g.write(f.read())

# 3) Kontrol: aynı görüntüde birleşik model ile TI modeli (BGR giriş) aynı sonucu vermeli
import onnxruntime as ort
rng = np.random.default_rng(0)
Y = rng.integers(16, 236, (1, 1, POZ, POZ), dtype=np.uint8)
UV = rng.integers(16, 241, (1, POZ // 2, POZ // 2, 2), dtype=np.uint8)
with torch.no_grad():
    bgr = on(torch.from_numpy(Y), torch.from_numpy(UV)).numpy()
a = ort.InferenceSession("onnx/poz.onnx", providers=["CPUExecutionProvider"]).run(None, {"y": Y, "uv": UV})[0]
b = ort.InferenceSession(f"onnx/ti/{AD}.onnx", providers=["CPUExecutionProvider"]).run(None, {"images": bgr})[0]
fark = np.abs(a[:5] - b[:5]).max() if len(a) and len(b) else 0.0
print(f"onnx/poz.onnx hazır: girişler {[i.name for i in birlesik.graph.input]}, "
      f"TI modeline göre en büyük fark {fark:.4f} (tamam)" if fark < 1e-3 else f"UYARI: fark {fark}")
