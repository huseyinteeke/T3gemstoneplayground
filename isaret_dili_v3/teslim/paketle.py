# paketle.py — yarışma reposundaki takım klasörünü (sablon/ yapısı) bu klasörden kurar.
# Kullanım:  python teslim/paketle.py <hedef: takimlar/<takim-adi>> --sablon <referans repo>/sablon
#                              [--artifacts artifacts_16] [--test benim_testim]
# Hedef:
#   src/        kartta çalışan kod: kart_tani.py, ortak.py, tanima.py, el_bulucu.py, avuc_hazirla.py
#   model/      onnx/ ve artifacts/ (derlenmiş; tempDir hariç): zaman modelinin okuduğu modeller, siniflar.txt
#   training/   eğitim, derleme ve test betikleri (bu klasördekiler)
#   test-seti/  siniflar.txt ve goruntuler/<kelime>/<video> (--test klasöründen; adlar kurala uydurulur)
#   degerlendir.sh, requirements.txt, apt.txt, LICENSE (şablondan), README.md (yoksa iskeleti yazılır)

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import shutil
from pathlib import Path

import ortak
from ortak import KELIMELER

KAYNAK = Path(__file__).resolve().parents[1]      # proje kökü (isaret_dili_v3/)
# Pakette src/ ve training/ düzdür (dosyalar birbirini düz adla içe aktarır; yollar.py yoksa gerekmez).
SRC = ["kart/kart_tani.py", "kart/canli_tani.py", "kart/kamera.py", "kart/hiz_olc.py", "kart/olcum.py",
       "kart/ti_istatistik.py", "kart/ti_istatistik.cpp",
       "cekirdek/ortak.py", "cekirdek/tanima.py", "cekirdek/el_bulucu.py", "derleme/avuc_hazirla.py"]
TRAINING = ["cekirdek/ortak.py", "cekirdek/tanima.py", "cekirdek/el_bulucu.py",
            "egitim/autsl_indir.py", "egitim/v2_veri_bagla.py", "egitim/ozellik_cikar.py", "egitim/karsilastir.py",
            "egitim/egit.py", "egitim/disari_aktar.py", "egitim/test_et.py",
            "derleme/poz_hazirla.py", "derleme/el_hazirla.py", "derleme/avuc_hazirla.py",
            "derleme/kalibrasyon_hazirla.py", "derleme/ti_kurulum.sh", "derleme/derle.py", "derleme/emule_et.py",
            "derleme/onbellek_doldur.py", "deneyler/el_bulucu_olc.py", "teslim/paketle.py"]
BELGELER = ["docs/GELISTIRME.md", "docs/EL_BULUCU.md", "docs/ZAMAN_MODELI.md", "docs/kirpma_deneyi.md",
            "UCUNCU_TARAF.md"]

DEGERLENDIR = """#!/usr/bin/env bash
# Değerlendirme: test-seti/goruntuler/<kelime>/<video> videolarını kartta tanır, $CIKTI_DIZINI/sonuc.json yazar.
# Çözme A53'te (PyAV), ölçekleme VPAC'ta (tiovxmultiscaler), renk dönüşümü + normalizasyon + modeller C7x'te.
# Metrik: doğruluk (top-1). FPS: saniyede işlenen kare (çözme dahil). Gecikme: kare başına ölçekleme + modeller.
# El kırpması iskelet + takip yolundan (--el-bulucu iskelet_takip): 8 bit avuç bulucu Edge AI 11.0 kartında takılıyor.
set -euo pipefail
cd "${TAKIM_DIZINI:-$(dirname "$0")}"
python3 src/kart_tani.py "${TEST_SETI:-test-seti}" --el-bulucu iskelet_takip --sonuc "${CIKTI_DIZINI:-cikti}/sonuc.json"
"""

REQUIREMENTS = """# Referans ortamdaki numpy ve onnxruntime (TIDL'li) kullanılır; onnxruntime buraya yazılmaz.
av==13.1.0
"""

APT = """# Sistem paketi gerekmez: GStreamer ve TI'ın tiovx eklentileri Edge AI paketiyle gelir.
"""

TEST_README = """# test-seti/

Video sınıflandırma; biçim, Test Seti Biçimleri sayfasındaki sınıflandırma biçimiyle aynıdır:

```
test-seti/
├── siniflar.txt           19 Türk İşaret Dili kelimesi + isaret_yok (modelin sınıf sırası)
└── goruntuler/
    ├── selam/             bu kelimenin işaret dili videoları (.mp4)
    ├── ...
    └── isaret_yok/        işaret yapılmayan videolar (bekleme, başka hareketler)
```

Her video tek bir işaretin yapıldığı (ya da hiç işaret yapılmayan) 2–4 saniyelik bir kayıttır. Bu videolar
eğitimde kullanılmadı.
"""


def guvenli_ad(ad):
    ad = "".join(c if c.isalnum() or c in "-_" else "_" for c in ad.lower())
    return ad.encode("ascii", "ignore").decode() or "video"


def gerekli_modeller():
    """Kartta çalışacak modeller: zaman modelinin girişleri belirler (son model iskelet + el okur)."""
    import onnxruntime as ort
    s = ort.InferenceSession(str(KAYNAK / "onnx" / "zaman.onnx"), providers=["CPUExecutionProvider"])
    girisler = {g.name for g in s.get_inputs()}
    # el okuyan model: avuç bulucu avuc_d de gider (--el-bulucu iskelet_takip_avuc onu yükler)
    return ["zaman"] + (["poz"] if "iskelet" in girisler else []) + (["el", "avuc_d"] if "el" in girisler else [])


def kopyala_artifacts(kaynak, hedef, modeller):
    for model in modeller:
        k = Path(kaynak) / model
        if not k.is_dir():
            raise SystemExit(f"{k} yok: önce derle.py")
        shutil.copytree(k, hedef / model, ignore=shutil.ignore_patterns("tempDir"), dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hedef")
    ap.add_argument("--sablon", required=True, help="referans reponun sablon/ klasörü (LICENSE ve README için)")
    ap.add_argument("--artifacts", default="artifacts_16")
    ap.add_argument("--test", default=None, help="test videoları: <klasör>/<kelime>/<video>")
    a = ap.parse_args()
    hedef, sablon = Path(a.hedef), Path(a.sablon)

    for alt in ("src", "model/onnx", "model/artifacts", "training", "test-seti/goruntuler", "docs"):
        (hedef / alt).mkdir(parents=True, exist_ok=True)
    for f in SRC:
        shutil.copy2(KAYNAK / f, hedef / "src" / Path(f).name)
    for f in TRAINING:
        if (KAYNAK / f).exists():
            shutil.copy2(KAYNAK / f, hedef / "training" / Path(f).name)
    if (KAYNAK / "LICENSES").is_dir():                 # üçüncü taraf lisans metinleri (UCUNCU_TARAF.md bağlantı verir)
        shutil.copytree(KAYNAK / "LICENSES", hedef / "docs" / "LICENSES", dirs_exist_ok=True)
    for f in BELGELER:
        if (KAYNAK / f).exists():
            shutil.copy2(KAYNAK / f, hedef / "docs" / Path(f).name)
    modeller = gerekli_modeller()
    print("kartta çalışacak modeller:", ", ".join(modeller))
    for m in modeller:
        shutil.copy2(KAYNAK / "onnx" / f"{m}.onnx", hedef / "model" / "onnx" / f"{m}.onnx")
    shutil.copy2(KAYNAK / "onnx" / "poz.prototxt", hedef / "training" / "poz.prototxt")
    kopyala_artifacts(KAYNAK / a.artifacts, hedef / "model" / "artifacts", modeller)
    (hedef / "model" / "siniflar.txt").write_text("\n".join(KELIMELER) + "\n", encoding="utf-8")
    (hedef / "test-seti" / "siniflar.txt").write_text("\n".join(KELIMELER) + "\n", encoding="utf-8")
    (hedef / "test-seti" / "README.md").write_text(TEST_README, encoding="utf-8")
    (hedef / "degerlendir.sh").write_text(DEGERLENDIR, encoding="utf-8")
    (hedef / "degerlendir.sh").chmod(0o755)
    (hedef / "requirements.txt").write_text(REQUIREMENTS, encoding="utf-8")
    (hedef / "apt.txt").write_text(APT, encoding="utf-8")
    shutil.copy2(sablon / "LICENSE", hedef / "LICENSE")
    for alt in ("src", "training", "docs"):
        if (sablon / alt / "README.md").exists() and not (hedef / alt / "README.md").exists():
            shutil.copy2(sablon / alt / "README.md", hedef / alt / "README.md")
    if not (hedef / "README.md").exists():
        kaynak = KAYNAK / "teslim" / "takim_README.md"
        kaynak = kaynak if kaynak.exists() else sablon / "README.md"
        shutil.copy2(kaynak, hedef / "README.md")
        print("README.md yazıldı: köşeli parantezli yerler doldurulmalı")

    if a.test:
        n = 0
        for kelime, yol in ortak.videolari_listele(a.test):
            d = hedef / "test-seti" / "goruntuler" / kelime
            d.mkdir(parents=True, exist_ok=True)
            shutil.copy2(yol, d / (guvenli_ad(yol.stem) + yol.suffix.lower()))
            n += 1
        print(f"test-seti: {n} video")
    print(f"{hedef} hazır. Denetim: python3 olcum/kontrol.py --takim {hedef.name}")


if __name__ == "__main__":
    main()
