# disari_aktar.py — zaman modelini ONNX'e çevirir ve PyTorch ile karşılaştırır.
# Kullanım:  python egitim/disari_aktar.py [zaman_modeli.pt]
# Çıktı:     onnx/zaman.onnx  girişler iskelet [1,34,32,1], el [1,82,32,1] float -> cikti [1,21] logit
#            (19 kelime + işaret yok). Kayıtta birden çok model varsa (egit.py --tohumlar) logit'ler modellerin
#            ortalamasıdır (topluluk, tek son katman).
#            siniflar.txt     sınıfların sırası
#            İskelet modeli onnx/poz.onnx poz_hazirla.py ile, el modeli onnx/el.onnx el_hazirla.py ile hazırlanır.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import os
import sys

import numpy as np
import onnxruntime as ort
import torch

import ortak
from ortak import E, N, P

kayit = torch.load(sys.argv[1] if len(sys.argv) > 1 else "zaman_modeli.pt")
ayar, siniflar = kayit["ayar"], kayit["siniflar"]
if siniflar != ortak.KELIMELER or ayar["n"] != N:
    raise SystemExit(f"model bu sürümün değil: {len(siniflar)} sınıf, pencere {ayar['n']} (beklenen "
                     f"{len(ortak.KELIMELER)} sınıf, {N} kare)")
os.makedirs("onnx", exist_ok=True)

giris = "iskelet" if ayar["el"] is None else "iskelet+el"
modeller = []
for durum in kayit.get("durumlar", [kayit.get("durum")]):
    m = ortak.ZamanModeli(len(siniflar), giris=giris, **ortak.model_ayari(ayar))
    m.load_state_dict(durum)
    modeller.append(m.eval())


class TekCikis(torch.nn.Module):
    """Modellerin logit ortalaması tek bir son katmanda (topluluk). Her modelin evrişimleri ayrı çalışır,
    havuzlamadan önce kanallar birleşir; son katmanların ağırlıkları yan yana konup model sayısına bölünür.
    Sonuç logit'lerin ortalamasıyla aynıdır. Son katman (Gemm) kartta A53'te çalışır (derle.py)."""

    def __init__(self, modeller):
        super().__init__()
        for m in modeller:
            assert isinstance(m.ortak[-4], torch.nn.AdaptiveAvgPool2d), "ZamanModeli.ortak beklenen sırada değil"
        self.modeller = torch.nn.ModuleList(modeller)
        self.havuz = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
        sonlar = [m.ortak[-1] for m in modeller]
        k, g = sonlar[0].weight.shape
        self.son = torch.nn.Linear(g * len(modeller), k)
        with torch.no_grad():
            self.son.weight.copy_(torch.cat([s.weight for s in sonlar], 1) / len(modeller))
            self.son.bias.copy_(torch.stack([s.bias for s in sonlar]).mean(0))

    @staticmethod
    def evrisimler(m, girdiler):
        """ZamanModeli'nin havuzlamadan önceki çıkışı [B,gizli,T',1] (forward'daki adımların aynısı)."""
        dallar = [m.iskelet_dali(girdiler[0])]
        if m.giris == "iskelet+el":
            dallar.append(m.el_dali(girdiler[1]))
        x = dallar[0] if len(dallar) == 1 else torch.cat(dallar, dim=1)
        return m.ortak[:-4](x)

    def forward(self, *girdiler):
        x = torch.cat([self.evrisimler(m, girdiler) for m in self.modeller], dim=1)
        return self.son(self.havuz(x))


zaman = TekCikis(modeller).eval()
adlar = ["iskelet", "el"] if giris == "iskelet+el" else ["iskelet"]
ornek = (torch.zeros(1, P, N, 1), torch.zeros(1, E, N, 1))[:len(adlar)]
torch.onnx.export(zaman, ornek, "onnx/zaman.onnx", input_names=adlar, output_names=["cikti"],
                  opset_version=17, dynamo=False)

# Kontrol: çıktı modellerin logit ortalaması olmalı, ONNX ile PyTorch aynı sonucu vermeli
rng = np.random.default_rng(0)
g = {ad: rng.normal(0, 1, tuple(t.shape)).astype(np.float32) for ad, t in zip(adlar, ornek)}
with torch.no_grad():
    t = [torch.from_numpy(g[ad]) for ad in adlar]
    a = zaman(*t).numpy()
    ort_logit = torch.stack([m(*t) for m in modeller]).mean(0).numpy()
b = ort.InferenceSession("onnx/zaman.onnx", providers=["CPUExecutionProvider"]).run(None, g)[0]
fark = max(np.abs(a - ort_logit).max(), np.abs(a - b).max())
print(f"onnx/zaman.onnx ({kayit.get('deney', '?')}, {len(modeller)} model, {len(siniflar)} sınıf) "
      f"en büyük fark {fark:.2e}", "(tamam)" if fark < 1e-3 else "(SORUN)")
with open("siniflar.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(siniflar) + "\n")
