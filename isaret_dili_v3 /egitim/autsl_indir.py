# autsl_indir.py — AUTSL'in resmî arşivinden (ChaLearn) yalnız gereken renkli videoları indirir (~5000 video, ~1 GB).
#   Hedef: 20 kelimenin bütün klipleri (train, val, test); CIKARILAN'daki kelimeler (hastane) seçimden sonra atılır
#   (ne kelime ne "işaret yok" olarak kullanılır; "işaret yok" seçimi değişmez).
#   "İşaret yok" sınıfının "başka işaret" kısmı: diğer 206 AUTSL işaretinden rastgele klipler (tohum 0). 206 işaretin
#   156'sı eğitimde kullanılır (train + val'den 1500 klip); testte 150 klip bu işaretlerden, 150 klip eğitimde hiç
#   görülmeyen 50 işaretten.
# Arşiv parçalı ve şifreli zip'tir (train 18 parça, ~18 GB). Hepsini indirmek yerine yalnız zip'in merkez dizini ve
# seçilen videoların baytları HTTP aralık istekleriyle çekilir: mantıksal boyutta seyrek bir dosyaya yazılır, 7z onu
# tam bir zip gibi açar.
# Lisans: AUTSL yalnız akademik / araştırma amaçlı, ticari kullanım ve yeniden dağıtım yok. Şifreler ChaLearn'ün
# AUTSL sayfasından alınır (koşulları kabul ederek): https://chalearnlap.cvc.uab.cat/dataset/40/description/
# Kullanım:  python3 egitim/autsl_indir.py <çıkış klasörü> --sifreler train=...,val=...,test=...
# Gereken:   curl ve 7z (Ubuntu: sudo apt install curl p7zip-full)
# Çıktı:     <çıkış>/secim.csv ve <çıkış>/{train,val,test}/<klip>_color.mp4 (ozellik_cikar.py bunları okur);
#            ara dosyalar <çıkış>/_arsiv/ (indirme bitince silinebilir)

import argparse
import concurrent.futures as cf
import csv
import json
import os
import random
import struct
import subprocess
import threading
import zipfile

KAYNAK = "https://data.chalearnlap.cvc.uab.cat/AuTSL/data"
PARCALAR = {                    # parça dosyaları (.001, .002, ...) ve boyutları
    "train": ("train/train_set_vfbha39.zip", [1048576000] * 17 + [688988403]),
    "val": ("validation/val_set_bjhfy68.zip", [1048576000] * 2 + [1028644777]),
    "test": ("test/test_set_xsaft57.zip", [1048576000] * 2 + [596691542]),
}
ETIKETLER = {"train": "train/train_labels.csv", "val": "validation/validation_labels.zip",   # val ve test: şifreli zip
             "test": "test/test_labels.zip"}                                             # içinde ground_truth.csv
KELIMELER = ["selam", "tesekkur", "evet", "hayir", "tamam", "yardim", "ozur_dilemek", "hoscakal", "anne", "baba",
             "arkadas", "ev", "okul", "doktor", "hastane", "telefon", "icmek", "yemek", "nasil", "nerede"]
OLUMSUZ = {"havuz": 1500, "test": 300}
CIKARILAN = ["hastane"]       # ortak.CIKARILAN ile aynı


def curl(url, aralik=None, deneme=6):
    for i in range(deneme):
        komut = ["curl", "-sS", "--fail", "-L", "-m", "600"] + (["-r", aralik] if aralik else []) + [url]
        r = subprocess.run(komut, capture_output=True)
        if r.returncode == 0:
            return r.stdout
        print(f"  yeniden deneme {i + 1}: {url} {aralik or ''} (kod {r.returncode})", flush=True)
    raise RuntimeError(f"indirilemedi: {url} {aralik or ''}")


class UzakZip:
    """Parçalı zip'in mantıksal boyutunda seyrek yerel kopyası; yalnız istenen aralıklar indirilir."""

    def __init__(self, bolum, klasor):
        yol, boyutlar = PARCALAR[bolum]
        self.urller = [f"{KAYNAK}/{yol}.{i + 1:03d}" for i in range(len(boyutlar))]
        self.boyutlar = boyutlar
        self.baslar = [sum(boyutlar[:i]) for i in range(len(boyutlar))]
        self.toplam = sum(boyutlar)
        self.yol = os.path.join(klasor, f"{bolum}_seyrek.zip")
        if not os.path.exists(self.yol):
            with open(self.yol, "wb") as f:
                f.truncate(self.toplam)

    def getir(self, a, b):
        """Mantıksal [a, b] (dahil) aralığını indirip seyrek dosyaya yazar (iş parçacıklarından çağrılabilir)."""
        a, b = max(0, a), min(self.toplam - 1, b)
        fd = os.open(self.yol, os.O_WRONLY)
        try:
            for i, (bas, boy) in enumerate(zip(self.baslar, self.boyutlar)):
                x, y = max(a, bas), min(b, bas + boy - 1)
                if x <= y:
                    veri = curl(self.urller[i], f"{x - bas}-{y - bas}")
                    if len(veri) != y - x + 1:
                        raise RuntimeError(f"eksik veri: {self.urller[i]}")
                    os.pwrite(fd, veri, x)
        finally:
            os.close(fd)

    def merkez_dizin(self):
        """Arşivin sonundaki merkez dizini indirir; zipfile.ZipFile döndürür."""
        self.getir(self.toplam - 2 ** 20, self.toplam - 1)
        with open(self.yol, "rb") as f:
            f.seek(self.toplam - 2 ** 20)
            t = f.read()
        i = t.rfind(b"PK\x05\x06")
        _, _, _, _, n, boy, bas, _ = struct.unpack("<IHHHHIIH", t[i:i + 22])
        if bas == 0xFFFFFFFF or boy == 0xFFFFFFFF or n == 0xFFFF:          # zip64
            j = t.rfind(b"PK\x06\x06")
            (_, _, _, _, _, _, _, _, boy, bas) = struct.unpack("<IQHHIIQQQQ", t[j:j + 56])
        self.getir(bas, self.toplam - 1)
        return zipfile.ZipFile(self.yol)

    def uye_getir(self, zi):
        """Bir videonun yerel başlığını ve verisini indirir."""
        self.getir(zi.header_offset, zi.header_offset + 30 + len(zi.filename.encode()) + 1024 + zi.compress_size)


def etiketleri_al(arsiv, sifre):
    """Etiket dosyaları (klip, sınıf no) ve sınıf adları."""
    yol = os.path.join(arsiv, "SignList_ClassId_TR_EN.csv")
    if not os.path.exists(yol):
        open(yol, "wb").write(curl(f"{KAYNAK}/SignList_ClassId_TR_EN.csv"))
    siniflar = {int(r[0]): r[1] for r in list(csv.reader(open(yol, encoding="utf-8")))[1:]}
    kayit = {}
    for b, uzak in ETIKETLER.items():
        yerel = os.path.join(arsiv, os.path.basename(uzak))
        if not os.path.exists(yerel):
            open(yerel, "wb").write(curl(f"{KAYNAK}/{uzak}"))
        if yerel.endswith(".zip"):
            hedef = os.path.join(arsiv, f"{b}_etiket")
            r = subprocess.run(["7z", "e", "-y", f"-p{sifre[b]}", f"-o{hedef}", yerel, "ground_truth.csv"],
                               capture_output=True)
            if r.returncode != 0:
                raise SystemExit(f"{yerel} açılamadı: {b} şifresi doğru mu?")
            yerel = os.path.join(hedef, "ground_truth.csv")
        kayit[b] = [(a, int(c)) for a, c in csv.reader(open(yerel))]
    return siniflar, kayit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cikis")
    ap.add_argument("--sifreler", required=True, help="train=...,val=...,test=... (ChaLearn AUTSL sayfasından)")
    ap.add_argument("--is-parcacigi", type=int, default=8)
    a = ap.parse_args()
    sifre = dict(s.split("=", 1) for s in a.sifreler.split(","))
    if set(sifre) != {"train", "val", "test"}:
        raise SystemExit("--sifreler train=...,val=...,test=... biçiminde olmalı")
    arsiv = os.path.join(a.cikis, "_arsiv")
    os.makedirs(arsiv, exist_ok=True)
    siniflar, kayit = etiketleri_al(arsiv, sifre)
    hedef = {k for k, v in siniflar.items() if v in KELIMELER}
    assert len(hedef) == 20, "sınıf listesinde 20 kelimenin hepsi bulunamadı"

    rnd = random.Random(0)
    secim = {b: [(k, c) for k, c in kayit[b] if c in hedef] for b in kayit}
    diger = sorted(set(siniflar) - hedef)
    rnd.shuffle(diger)
    egitim_sinif = set(diger[:156])                     # kalan 50 sınıf eğitimde hiç görülmez
    havuz_olumsuz = [(b, k, c) for b in ("train", "val") for k, c in kayit[b] if c in egitim_sinif]
    test_gorulen = [("test", k, c) for k, c in kayit["test"] if c in egitim_sinif]
    test_gorulmeyen = [("test", k, c) for k, c in kayit["test"] if c not in hedef and c not in egitim_sinif]
    for b, k, c in (rnd.sample(havuz_olumsuz, OLUMSUZ["havuz"]) + rnd.sample(test_gorulen, OLUMSUZ["test"] // 2)
                    + rnd.sample(test_gorulmeyen, OLUMSUZ["test"] // 2)):
        secim[b].append((k, c))
    for b in secim:
        secim[b] = [(k, c) for k, c in secim[b] if siniflar[c] not in CIKARILAN]
    with open(os.path.join(a.cikis, "secim.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bolum", "klip", "autsl_sinif", "etiket", "autsl_ad", "olumsuz_grup"])
        for b in secim:
            for k, c in secim[b]:
                w.writerow([b, k, c, siniflar[c] if c in hedef else "isaret_yok", siniflar[c],
                            "" if c in hedef else ("egitimde_var" if c in egitim_sinif else "hic_gorulmeyen")])
    print("seçilen klipler:", {b: len(v) for b, v in secim.items()}, flush=True)

    for b in ("test", "val", "train"):
        klasor = os.path.join(a.cikis, b)
        os.makedirs(klasor, exist_ok=True)
        u = UzakZip(b, arsiv)
        z = u.merkez_dizin()
        ad_bilgi = {zi.filename: zi for zi in z.infolist()}
        uyeler = [ad_bilgi[f"{b}/{k}_color.mp4"] for k, _ in secim[b]
                  if not os.path.exists(os.path.join(klasor, f"{k}_color.mp4"))]
        print(f"{b}: {len(uyeler)} video indirilecek", flush=True)
        sayac, kilit = [0], threading.Lock()

        def getir(zi):
            u.uye_getir(zi)
            with kilit:
                sayac[0] += 1
                if sayac[0] % 200 == 0:
                    print(f"  {b}: {sayac[0]}/{len(uyeler)}", flush=True)

        with cf.ThreadPoolExecutor(a.is_parcacigi) as ex:
            list(ex.map(getir, uyeler))
        if uyeler:
            liste = os.path.join(arsiv, f"{b}_liste.txt")
            with open(liste, "w") as f:
                f.write("\n".join(zi.filename for zi in uyeler) + "\n")
            r = subprocess.run(["7z", "e", "-y", f"-p{sifre[b]}", f"-o{klasor}", u.yol, f"@{liste}"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"{b}: 7z açamadı (şifre?):\n{r.stdout[-1000:]}{r.stderr[-1000:]}")
        n = len([f for f in os.listdir(klasor) if f.endswith("_color.mp4")])
        print(f"{b}: klasörde {n} video", flush=True)
    json.dump({"kaynak": KAYNAK, "secim": {b: len(v) for b, v in secim.items()}},
              open(os.path.join(arsiv, "ozet.json"), "w"))
    print("bitti; ara dosyalar silinebilir:", arsiv)


if __name__ == "__main__":
    main()
