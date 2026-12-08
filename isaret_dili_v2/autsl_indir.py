# autsl_indir.py — AUTSL'den (Türk İşaret Dili, 226 kelime, 43 işaretçi) seçilen kelimelerin RENKLİ videolarını indirir.
# Kaynak: Hugging Face kopyası aipieces/AUTSL (train/val/test parçalı zip'ler, şifresiz). Zip'lerin tamamı indirilmez:
# veri_indir.py'deki gibi HTTP Range ile yalnızca seçilen kelimelerin *_color.mp4 dosyaları okunur.
# Çıktı veri_indir.py ile aynı biçimdedir (etiketler.csv: dosya, kelime, kaynak, imza, bolum, kalite, kutu), yani
# kopya_bul.py / ozellik_cikar.py / egit.py değişmeden çalışır.
#
# Lisans: AUTSL yalnızca akademik ve araştırma amaçlı kullanılabilir, ticari kullanım yasaktır. Videolar repoya
# konmaz ve dağıtılmaz (README'de kaynak ve lisans belirtilir).
#
# Kullanım:
#   python3 autsl_indir.py                                  varsayılan 20 kelime -> veri_autsl/
#   python3 autsl_indir.py --kelimeler anne,baba,ev         seçilen kelimeler
#   python3 autsl_indir.py --liste                          226 kelimenin listesi
#   python3 autsl_indir.py --sinir 5                        deneme: kelime başına en fazla 5 video
#   python3 autsl_indir.py --diger 40 --cikti veri_autsl_diger
#                                                           "diger" sınıfı: listede OLMAYAN 40 kelimeden kelime ve
#                                                           bölüm başına az sayıda video (train 10, val 3, test 3);
#                                                           hepsi "diger" etiketiyle (canlıda yanlış alarmı azaltır)

import argparse
import csv
import io
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_argv, sys.argv = sys.argv, sys.argv[:1]     # veri_indir.py içe aktarılırken komut satırını okumasın
from veri_indir import zip_icerigi, zipten_oku  # noqa: E402
sys.argv = _argv

KOK = "https://huggingface.co/datasets/aipieces/AUTSL/resolve/main"
PARCALAR = {"train": 57, "val": 9, "test": 8}
ETIKETLER = {"train": "train_labels.csv", "val": "validation_labels.csv", "test": "test_labels.csv"}

# Varsayılan: günlük iletişim ve acil durum için birbirinden farklı 20 kelime (değiştirilebilir)
VARSAYILAN = ["selam", "tesekkur", "evet", "hayir", "tamam", "yardim", "ozur_dilemek", "hoscakal", "anne", "baba",
              "arkadas", "ev", "okul", "doktor", "hastane", "telefon", "icmek", "yemek", "nasil", "nerede"]


def metin_indir(dosya):
    with urllib.request.urlopen(f"{KOK}/{dosya}", timeout=120) as y:
        return y.read().decode("utf-8")


def kelime_listesi():
    """{sınıf no: Türkçe ad}"""
    satirlar = csv.DictReader(io.StringIO(metin_indir("SignList_ClassId_TR_EN.csv")))
    return {int(s["ClassId"]): s["TR"] for s in satirlar}


DIGER_SINIR = {"train": 10, "val": 3, "test": 3}   # "diger" sınıfında kelime ve bölüm başına en fazla video


def diger_kelimeleri(haric, adet, tohum=0):
    """Listede olmayan kelimelerden rastgele (sabit tohum) adet tane."""
    import random
    aday = sorted(set(kelime_listesi().values()) - set(haric))
    return sorted(random.Random(tohum).sample(aday, adet))


def isler(kelimeler, sinir=0, diger=False):
    """diger=True: kelimeler "diger" sınıfına girer; kelime ve bölüm başına DIGER_SINIR kadar video."""
    siniflar = kelime_listesi()
    hedef = {no: ad for no, ad in siniflar.items() if ad in kelimeler}
    eksik = set(kelimeler) - set(hedef.values())
    if eksik:
        raise SystemExit(f"AUTSL'de olmayan kelime(ler): {', '.join(sorted(eksik))} (liste için --liste)")
    sayac, sonuc = {}, []
    for bolum, adet in PARCALAR.items():
        etiket = {}
        for satir in csv.reader(io.StringIO(metin_indir(ETIKETLER[bolum]))):
            if len(satir) >= 2 and satir[1].strip().isdigit() and int(satir[1]) in hedef:
                etiket[satir[0].strip()] = hedef[int(satir[1])]
        print(f"  {bolum}: {len(etiket)} örnek, {adet} parça okunuyor...", flush=True)
        for i in range(1, adet + 1):
            uyeler = zip_icerigi(f"{KOK}/{bolum}/shard_{i:03d}_{adet:03d}.zip")
            for ad, bilgi in uyeler.items():
                temel = Path(ad).name
                if not temel.endswith("_color.mp4"):
                    continue
                ornek = temel[: -len("_color.mp4")]           # signer12_sample345
                kelime = etiket.get(ornek)
                if kelime is None:
                    continue
                anahtar = (kelime, bolum) if diger else kelime
                if (diger and sayac.get(anahtar, 0) >= DIGER_SINIR[bolum]) or \
                        (sinir and sayac.get(anahtar, 0) >= sinir):
                    continue
                sayac[anahtar] = sayac.get(anahtar, 0) + 1
                imza = ornek.split("_")[0].replace("signer", "autsl")
                sonuc.append({"kelime": "diger" if diger else kelime, "id": f"{bolum}_{ornek}", "imza": imza,
                              "bolum": bolum, "bilgi": bilgi, "asil": kelime})
    return sonuc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kelimeler", default=",".join(VARSAYILAN), help="virgülle ayrılmış Türkçe kelime adları")
    ap.add_argument("--cikti", default="veri_autsl")
    ap.add_argument("--sinir", type=int, default=0, help="kelime başına en fazla video (0 = hepsi)")
    ap.add_argument("--liste", action="store_true", help="226 kelimeyi yaz ve çık")
    ap.add_argument("--diger", type=int, default=0,
                    help='K > 0: --kelimeler DIŞINDAKİ K kelimeden "diger" sınıfı indir (bölüm başına sınırlı)')
    ap.add_argument("--is-parcacigi", type=int, default=8)
    a = ap.parse_args()
    if a.liste:
        print(" ".join(kelime_listesi().values()))
        return
    kelimeler = [k.strip() for k in a.kelimeler.split(",") if k.strip()]
    cikti = Path(a.cikti)
    if a.diger:
        kelimeler = diger_kelimeleri(kelimeler, a.diger)
    print(f"{len(kelimeler)} kelime{' (diger sınıfı)' if a.diger else ''}: {', '.join(kelimeler)}", flush=True)
    print("İçindekiler okunuyor...", flush=True)
    liste = isler(kelimeler, a.sinir, diger=bool(a.diger))
    print(f"{len(liste)} video indirilecek", flush=True)

    def indir(is_):
        hedef = cikti / "autsl" / is_["kelime"] / f"{is_['id']}.mp4"
        if not hedef.exists():                       # yarıda kalırsa yeniden çalıştır: inenler atlanır
            hedef.parent.mkdir(parents=True, exist_ok=True)
            gecici = hedef.with_suffix(".part")
            gecici.write_bytes(zipten_oku(is_["bilgi"]))
            gecici.rename(hedef)
        return hedef

    with ThreadPoolExecutor(a.is_parcacigi) as havuz:
        for n, _ in enumerate(havuz.map(indir, liste), 1):
            if n % 100 == 0 or n == len(liste):
                print(f"  {n}/{len(liste)}", flush=True)
    with open(cikti / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["dosya", "kelime", "kaynak", "imza", "bolum", "kalite", "kutu"])
        for i in liste:
            yaz.writerow([f"autsl/{i['kelime']}/{i['id']}.mp4", i["kelime"], "autsl", i["imza"], i["bolum"],
                          "ozgun", ""])
    with open(cikti / ("diger_kelimeler.txt" if a.diger else "kelimeler.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(kelimeler) + "\n")
    sayim = {}
    for i in liste:
        sayim[i["asil"]] = sayim.get(i["asil"], 0) + 1
    print("Kelime başına video:", ", ".join(f"{k} {sayim.get(k, 0)}" for k in kelimeler))
    print("Bitti:", cikti / "etiketler.csv")


if __name__ == "__main__":
    main()
