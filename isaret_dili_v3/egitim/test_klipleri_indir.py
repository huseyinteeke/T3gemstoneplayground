# test_klipleri_indir.py — kart testi için AUTSL test bölümünden kelime başına 5 video (ayrı işaretçilerden; doktor 4 kişi).
# Videolar git'e girmez (yüz içeriyor; AUTSL yalnız akademik kullanım, yeniden dağıtım yok). Git'te duran yalnız
# seçim listesidir (test_klipleri.csv): betik her yerde aynı videoları indirir.
# Kaynak: huggingface.co/datasets/aipieces/AUTSL. Parçalar şifresiz zip; yalnız seçilen videoların baytları çekilir.
# Kullanım (isaret_dili_v3/ içinde):  python3 egitim/test_klipleri_indir.py [çıkış klasörü]
# Çıktı: <çıkış>/<kelime>/<klip>_color.mp4 (kart/kart_tani.py bu düzeni okur).

import csv
import io
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
import yollar  # noqa: F401,E402
from ortak import KELIMELER  # noqa: E402

ADRES = "https://huggingface.co/datasets/aipieces/AUTSL/resolve/b2a1d742aff04182fe6c7ef12eb321c863272bc3"
LISTE = Path(__file__).with_name("test_klipleri.csv")
ADET = 5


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
    """Kelime başına ADET klip, olabildiğince ayrı işaretçilerden (tohum 0)."""
    sinif = {r[1]: r[0] for r in csv.reader(io.StringIO(metin("SignList_ClassId_TR_EN.csv")))}
    etiket = list(csv.reader(io.StringIO(metin("test_labels.csv"))))
    rnd = random.Random(0)
    satirlar = []
    for kelime in (k for k in KELIMELER if k != "isaret_yok"):
        kisiler = {}
        for klip, no in etiket:
            if no == sinif[kelime]:
                kisiler.setdefault(klip.split("_")[0], []).append(klip)
        secilen = [rnd.choice(sorted(kisiler[k])) for k in rnd.sample(sorted(kisiler), min(ADET, len(kisiler)))]
        # o kelimeyi yapan işaretçi 5'ten azsa (doktor: 4) kalanlar başka kayıtlarla tamamlanır
        kalan = sorted(set().union(*kisiler.values()) - set(secilen))
        secilen += rnd.sample(kalan, ADET - len(secilen))
        satirlar += [(kelime, klip) for klip in secilen]
    with open(LISTE, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["kelime", "klip"])
        w.writerows(satirlar)


def main():
    cikis = Path(sys.argv[1]) if len(sys.argv) > 1 else KOK / "benim_testlerim" / "autsl5"
    if not LISTE.exists():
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
