# test_klipleri_39_indir.py — 39 kelimelik modelin kart testi: sınıf başına 10 AUTSL test klibi (39 kelime + isaret_yok).
# 19 kelimenin klipleri test_klipleri.csv'deki ile aynıdır. "isaret_yok" 39 kelimede olmayan işaretlerden seçilir.
# Videolar git'e girmez; git'te duran yalnız seçim listesidir (test_klipleri_39.csv).
# Kullanım (isaret_dili_v3/ içinde):  python3 egitim/test_klipleri_39_indir.py [çıkış klasörü]
import csv
import io
import os
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_klipleri_indir as ti  # noqa: E402

YENI = ("hasta ilac eczane igne tuvalet yorgun acikmak beklemek ben sen "
        "neden kim yarin kotu polis tehlike para aile uzgun saat").split()
LISTE = Path(__file__).with_name("test_klipleri_39.csv")


def sec():
    sinif = {r[1]: r[0] for r in csv.reader(io.StringIO(ti.metin("SignList_ClassId_TR_EN.csv")))}
    etiket = list(csv.reader(io.StringIO(ti.metin("test_labels.csv"))))
    no_of = dict(etiket)
    with open(ti.LISTE, encoding="utf-8") as f:
        eski = [(r["kelime"], r["klip"]) for r in csv.DictReader(f)]
    kelimeler = list(dict.fromkeys(k for k, _ in eski if k != "isaret_yok")) + YENI
    hedef = {sinif[k] for k in kelimeler + ["hastane"] if k in sinif}
    satirlar = [(k, c) for k, c in eski if k != "isaret_yok" or no_of[c] not in hedef]
    for kelime in YENI + ["isaret_yok"]:
        rnd = random.Random(f"0-39-{kelime}")
        aday = [c for c, no in etiket if (no not in hedef if kelime == "isaret_yok" else no == sinif[kelime])]
        secilen = [c for k, c in satirlar if k == kelime]
        kalan = sorted(set(aday) - set(secilen))
        rnd.shuffle(kalan)
        while len(secilen) < ti.ADET and kalan:     # önce klibi en az olan işaretçiler
            sayi = Counter(c.split("_")[0] for c in secilen)
            klip = min(kalan, key=lambda c: sayi[c.split("_")[0]])
            kalan.remove(klip)
            secilen.append(klip)
            satirlar.append((kelime, klip))
    sira = {k: i for i, k in enumerate(kelimeler + ["isaret_yok"])}
    satirlar.sort(key=lambda x: sira[x[0]])
    with open(LISTE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kelime", "klip"])
        w.writerows(satirlar)


def main():
    cikis = Path(sys.argv[1]) if len(sys.argv) > 1 else ti.KOK / "benim_testlerim" / "autsl39"
    if not LISTE.exists():
        sec()
    with open(LISTE, encoding="utf-8") as f:
        secim = [(r["kelime"], r["klip"]) for r in csv.DictReader(f)]
    eksik = {}
    for kelime, klip in secim:
        yol = cikis / kelime / f"{klip}_color.mp4"
        eski = ti.KOK / "benim_testlerim" / "autsl" / kelime / yol.name
        if not yol.exists() and eski.exists():
            yol.parent.mkdir(parents=True, exist_ok=True)
            os.link(eski, yol)                      # aynı klip ikinci kez inmesin
        if not yol.exists():
            eksik[yol.name] = yol
    print(f"{len(secim)} klip listede, {len(eksik)} indirilecek", flush=True)
    for i in range(1, 9):
        if not eksik:
            break
        with zipfile.ZipFile(io.BufferedReader(ti.HttpDosya(f"{ti.ADRES}/test/shard_{i:03d}_008.zip"), 1 << 16)) as z:
            for uye in z.infolist():
                yol = eksik.pop(Path(uye.filename).name, None)
                if yol is None:
                    continue
                yol.parent.mkdir(parents=True, exist_ok=True)
                yol.write_bytes(z.read(uye))        # CRC burada denetlenir
        print(f"parça {i}/8 tamam, kalan {len(eksik)}", flush=True)
    if eksik:
        raise SystemExit(f"bulunamadı: {sorted(eksik)}")
    print(f"hazır: {cikis}")


if __name__ == "__main__":
    main()
