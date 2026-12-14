# olumsuz_indir.py — "işaret yok" havuzunu büyütmek için AUTSL'in YALNIZ eğitim bölümünden, 19 kelimemiz dışındaki
# işaretlerden klip indirir (doğrulama ve test bölümlerine dokunmaz). Videolar git'e girmez (AUTSL yalnız akademik
# kullanım, yeniden dağıtım yok); git'te duran yalnız seçim listesidir (olumsuz_klipleri.csv).
# Kaynak: huggingface.co/datasets/aipieces/AUTSL (test_klipleri_indir.py ile aynı; şifresiz zip, aralık istekleri).
# Seçim (tohum 0): elimizdeki 400 olumsuz eğitim klibi hariç, işaret başına en çok ADET klip, olabildiğince ayrı
# işaretçilerden.
# Kullanım (isaret_dili_v3/ içinde):  python3 egitim/olumsuz_indir.py [çıkış klasörü] [--adet 10]
# Çıktı: <çıkış>/secim.csv (ozellik_cikar.py biçimi) ve <çıkış>/train/<klip>_color.mp4

import csv
import io
import random
import sys
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yollar  # noqa: F401,E402
from ortak import KELIMELER  # noqa: E402
from test_klipleri_indir import ADRES, HttpDosya, metin  # noqa: E402

LISTE = Path(__file__).with_name("olumsuz_klipleri.csv")
PARCA = 57


def sec(adet):
    sinif = {r[1]: r[0] for r in csv.reader(io.StringIO(metin("SignList_ClassId_TR_EN.csv")))}
    hedef = {sinif[k] for k in KELIMELER if k in sinif}
    assert len(hedef) == len(KELIMELER) - 1, hedef
    with open(KOK / "autsl" / "secim.csv", encoding="utf-8") as f:
        var = {r["klip"].removeprefix("train_") for r in csv.DictReader(f) if r["bolum"] == "train"}
    ad = {v: k for k, v in sinif.items()}
    gruplar = {}
    for klip, no in csv.reader(io.StringIO(metin("train_labels.csv"))):
        if no in hedef or klip in var or not klip.startswith("signer"):
            continue
        gruplar.setdefault(no, {}).setdefault(klip.split("_")[0], []).append(klip)
    rnd = random.Random(0)
    satirlar = []
    for no in sorted(gruplar, key=int):
        kisiler = gruplar[no]
        secilen = []
        while len(secilen) < adet and any(kisiler.values()):
            for k in rnd.sample(sorted(kisiler), len(kisiler)):
                if kisiler[k] and len(secilen) < adet:
                    secilen.append(kisiler[k].pop(rnd.randrange(len(kisiler[k]))))
        satirlar += [(no, ad[no], klip) for klip in sorted(secilen)]
    with open(LISTE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["autsl_sinif", "autsl_ad", "klip"])
        w.writerows(satirlar)


def main():
    arg = sys.argv[1:]
    adet = 10
    if "--adet" in arg:
        i = arg.index("--adet"); adet = int(arg[i + 1]); del arg[i:i + 2]
    cikis = Path(arg[0]) if arg else KOK / "autsl_olumsuz"
    if not LISTE.exists():
        sec(adet)
    with open(LISTE, encoding="utf-8") as f:
        secim = list(csv.DictReader(f))
    (cikis / "train").mkdir(parents=True, exist_ok=True)
    with open(cikis / "secim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bolum", "klip", "autsl_sinif", "etiket", "autsl_ad", "olumsuz_grup"])
        # AUTSL adı "train_" önekiyle (secim.csv'deki gibi)
        w.writerows([("train", "train_" + s["klip"], s["autsl_sinif"], "isaret_yok", s["autsl_ad"], "genis")
                     for s in secim])
    eksik = {f"{s['klip']}_color.mp4": cikis / "train" / f"train_{s['klip']}_color.mp4" for s in secim}
    eksik = {a: y for a, y in eksik.items() if not y.exists()}
    print(f"{len(secim)} klip listede ({len({s['autsl_sinif'] for s in secim})} işaret), {len(eksik)} indirilecek",
          flush=True)
    for i in range(1, PARCA + 1):
        if not eksik:
            break
        with zipfile.ZipFile(io.BufferedReader(HttpDosya(f"{ADRES}/train/shard_{i:03d}_{PARCA:03d}.zip"),
                                               1 << 22)) as z:   # 4 MB: üye başına ~1 istek
            for uye in z.infolist():
                yol = eksik.pop(Path(uye.filename).name, None)
                if yol is None:
                    continue
                yol.write_bytes(z.read(uye))          # CRC burada denetlenir
        print(f"parça {i}/{PARCA} tamam, kalan {len(eksik)}", flush=True)
    if eksik:
        raise SystemExit(f"bulunamadı ({len(eksik)}): {sorted(eksik)[:5]}")
    print(f"hazır: {cikis}")


if __name__ == "__main__":
    main()
