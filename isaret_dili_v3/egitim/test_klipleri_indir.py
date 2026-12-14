# test_klipleri_indir.py — kart testi için AUTSL test bölümünden sınıf başına 10 video (19 kelime + isaret_yok),
# olabildiğince ayrı işaretçilerden.
# Videolar git'e girmez (yüz içeriyor; AUTSL yalnız akademik kullanım, yeniden dağıtım yok). Git'te duran yalnız
# seçim listesidir (test_klipleri.csv): betik her yerde aynı videoları indirir.
# Kaynak: huggingface.co/datasets/aipieces/AUTSL. Parçalar şifresiz zip; yalnız seçilen videoların baytları çekilir.
# Kullanım (isaret_dili_v3/ içinde):  python3 egitim/test_klipleri_indir.py [çıkış klasörü] [--sec]
# --sec: ADET büyütülünce listeyi tamamlar.
# Çıktı: <çıkış>/<kelime>/<klip>_color.mp4 (kart/kart_tani.py bu düzeni okur).

import csv
import io
import random
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
import yollar  # noqa: F401,E402
from ortak import KELIMELER  # noqa: E402

ADRES = "https://huggingface.co/datasets/aipieces/AUTSL/resolve/b2a1d742aff04182fe6c7ef12eb321c863272bc3"
LISTE = Path(__file__).with_name("test_klipleri.csv")
ADET = 10


def iste(url, basliklar={}, yontem="GET"):
    return urllib.request.urlopen(urllib.request.Request(url, headers=basliklar, method=yontem), timeout=120)


class HttpDosya(io.RawIOBase):
    """Uzak dosyayı aralık istekleriyle okur (zipfile için)."""

    def __init__(self, url):
        with iste(url, {"Range": "bytes=0-0"}) as y:
            self.boy = int(y.headers["Content-Range"].split("/")[1])
        self.url, self.yer = url, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.yer

    def seek(self, n, nereden=0):
        self.yer = n + (0 if nereden == 0 else self.yer if nereden == 1 else self.boy)
        return self.yer

    def readinto(self, b):
        n = min(len(b), self.boy - self.yer)
        if n <= 0:
            return 0
        with iste(self.url, {"Range": f"bytes={self.yer}-{self.yer + n - 1}"}) as y:
            if y.status != 206:
                raise IOError(f"aralık isteği desteklenmiyor: {y.status}")
            veri = y.read()
        b[:len(veri)] = veri
        self.yer += len(veri)
        return len(veri)


def metin(ad):
    with iste(f"{ADRES}/{ad}") as y:
        return y.read().decode("utf-8-sig")


def sec():
    """Listeyi kelime başına ADET klibe tamamlar (tohum 0); listede olanlar kalır. Önce klibi en az olan
    işaretçiler seçilir. "isaret_yok": 19 kelime (ve hastane) dışındaki işaretlerden."""
    sinif = {r[1]: r[0] for r in csv.reader(io.StringIO(metin("SignList_ClassId_TR_EN.csv")))}
    etiket = list(csv.reader(io.StringIO(metin("test_labels.csv"))))
    kelime_nolari = {sinif[k] for k in KELIMELER + ["hastane"] if k in sinif}
    satirlar = []
    if LISTE.exists():
        with open(LISTE, encoding="utf-8") as f:
            satirlar = [(r["kelime"], r["klip"]) for r in csv.DictReader(f)]
    for kelime in KELIMELER:
        rnd = random.Random(f"0-{kelime}")
        if kelime == "isaret_yok":
            aday = [klip for klip, no in etiket if no not in kelime_nolari]
        else:
            aday = [klip for klip, no in etiket if no == sinif[kelime]]
        secilen = [klip for k, klip in satirlar if k == kelime]
        kalan = sorted(set(aday) - set(secilen))
        rnd.shuffle(kalan)
        while len(secilen) < ADET and kalan:
            sayi = Counter(k.split("_")[0] for k in secilen)
            klip = min(kalan, key=lambda k: sayi[k.split("_")[0]])
            kalan.remove(klip)
            secilen.append(klip)
            satirlar.append((kelime, klip))
    sira = {k: i for i, k in enumerate(KELIMELER)}
    satirlar.sort(key=lambda x: sira[x[0]])
    with open(LISTE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kelime", "klip"])
        w.writerows(satirlar)


def main():
    yollar_ = [a for a in sys.argv[1:] if not a.startswith("--")]
    cikis = Path(yollar_[0]) if yollar_ else KOK / "benim_testlerim" / "autsl"
    if not LISTE.exists() or "--sec" in sys.argv:
        sec()
    with open(LISTE, encoding="utf-8") as f:
        secim = [(r["kelime"], r["klip"]) for r in csv.DictReader(f)]
    eksik = {f"{klip}_color.mp4": cikis / kelime / f"{klip}_color.mp4" for kelime, klip in secim}
    eksik = {ad: yol for ad, yol in eksik.items() if not yol.exists()}
    print(f"{len(secim)} klip listede, {len(eksik)} indirilecek", flush=True)
    for i in range(1, 9):
        if not eksik:
            break
        with zipfile.ZipFile(io.BufferedReader(HttpDosya(f"{ADRES}/test/shard_{i:03d}_008.zip"), 1 << 16)) as z:
            for uye in z.infolist():
                yol = eksik.pop(Path(uye.filename).name, None)
                if yol is None:
                    continue
                veri = z.read(uye)          # CRC burada denetlenir
                yol.parent.mkdir(parents=True, exist_ok=True)
                yol.write_bytes(veri)
        print(f"parça {i}/8 tamam, kalan {len(eksik)}", flush=True)
    if eksik:
        raise SystemExit(f"bulunamadı: {sorted(eksik)}")
    print(f"hazır: {cikis}")


if __name__ == "__main__":
    main()
