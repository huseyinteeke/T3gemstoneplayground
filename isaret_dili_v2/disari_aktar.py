# disari_aktar.py — zaman modelini (ve görüntü deneylerinde CNN'i) ONNX'e çevirir ve PyTorch ile karşılaştırır.
# Kullanım:  python disari_aktar.py [zaman_modeli.pt]
# Çıktı:     onnx/zaman.onnx  son model: girişler iskelet [1,34,16,1], el [1,82,16,1] float -> cikti [1,5]
#            (görüntü deneyleri: cnn [1,1280,16,1] girişi ve onnx/cnn.onnx: y [1,1,224,224], uv [1,112,112,2] uint8;
#             renk dönüşümü ve normalizasyon cnn.onnx'in ilk katmanları, kartta C7x'te çalışır)
#            İskelet modeli onnx/poz.onnx poz_hazirla.py ile, el modeli onnx/el.onnx el_hazirla.py ile hazırlanır.

import os
import sys

import numpy as np
import onnxruntime as ort
import torch

import ortak
from ortak import C, E, GORUNTU, KELIMELER, N, P

kayit = torch.load(sys.argv[1] if len(sys.argv) > 1 else "zaman_modeli.pt")
os.makedirs("onnx", exist_ok=True)

ayar = kayit["ayar"]
goruntu = ayar["giris"] in ("cnn", "ikisi")

# 1) CNN (yalnız görüntü okuyan deneyler)
if goruntu:
    cnn = ortak.CNNGovde().eval()
    y = torch.zeros(1, 1, GORUNTU, GORUNTU, dtype=torch.uint8)
    uv = torch.zeros(1, GORUNTU // 2, GORUNTU // 2, 2, dtype=torch.uint8)
    torch.onnx.export(cnn, (y, uv), "onnx/cnn.onnx", input_names=["y", "uv"], output_names=["cikti"],
                      opset_version=17, dynamo=False)

# 2) Zaman modeli
zaman = ortak.ZamanModeli(len(KELIMELER), giris=ayar["giris"], **kayit.get("model_ayar", {}))
zaman.load_state_dict(kayit["durum"])
zaman.eval()
ornek = {"ikisi": (torch.zeros(1, C, N, 1), torch.zeros(1, P, N, 1)),
         "cnn": (torch.zeros(1, C, N, 1),), "iskelet": (torch.zeros(1, P, N, 1),),
         "iskelet+el": (torch.zeros(1, P, N, 1), torch.zeros(1, E, N, 1))}[ayar["giris"]]
adlar = {"ikisi": ["cnn", "iskelet"], "cnn": ["cnn"], "iskelet": ["iskelet"],
         "iskelet+el": ["iskelet", "el"]}[ayar["giris"]]
torch.onnx.export(zaman, ornek, "onnx/zaman.onnx", input_names=adlar, output_names=["cikti"],
                  opset_version=17, dynamo=False)

# 3) Kontrol: ONNX ile PyTorch aynı sonucu vermeli
rng = np.random.default_rng(0)
if goruntu:
    Y = rng.integers(16, 236, (1, 1, GORUNTU, GORUNTU), dtype=np.uint8)
    UV = rng.integers(16, 241, (1, GORUNTU // 2, GORUNTU // 2, 2), dtype=np.uint8)
    with torch.no_grad():
        a = cnn(torch.from_numpy(Y), torch.from_numpy(UV)).numpy()
    b = ort.InferenceSession("onnx/cnn.onnx", providers=["CPUExecutionProvider"]).run(None, {"y": Y, "uv": UV})[0]
    print(f"onnx/cnn.onnx   en büyük fark {np.abs(a - b).max():.2e}", "(tamam)" if np.abs(a - b).max() < 1e-3 else "(SORUN)")
g = {ad: rng.normal(0, 1, tuple(t.shape)).astype(np.float32) for ad, t in zip(adlar, ornek)}
with torch.no_grad():
    a = zaman(*[torch.from_numpy(g[ad]) for ad in adlar]).numpy()
b = ort.InferenceSession("onnx/zaman.onnx", providers=["CPUExecutionProvider"]).run(None, g)[0]
print(f"onnx/zaman.onnx en büyük fark {np.abs(a - b).max():.2e}", "(tamam)" if np.abs(a - b).max() < 1e-3 else "(SORUN)")
with open("siniflar.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(KELIMELER) + "\n")
