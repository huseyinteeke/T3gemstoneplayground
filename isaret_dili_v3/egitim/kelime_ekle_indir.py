# kelime_ekle_indir.py — 39 kelimelik deneme modeli (dal zaman-39-kelime): 19 kelimemize eklenen 20 kelimenin
# AUTSL'deki BÜTÜN kliplerini (eğitim, doğrulama, test) indirir. Test klipleri yalnız ölçüm içindir; eğitime ve
# kalibrasyona girmez. Videolar git'e girmez (AUTSL yalnız akademik kullanım, yeniden dağıtım yok).
# Kaynak: huggingface.co/datasets/aipieces/AUTSL (test_klipleri_indir.py ile aynı; şifresiz zip, aralık istekleri).
# Kullanım (isaret_dili_v3/ içinde):  python3 egitim/kelime_ekle_indir.py <çıkış klasörü>
# Çıktı: <çıkış>/secim.csv (ozellik_cikar.py biçimi; klip adları "<bölüm>_signerX_sampleY") ve
#        <çıkış>/{train,val,test}/<klip>_color.mp4
import csv
import io
import sys
import zipfile
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import yollar  # noqa: F401,E402
from ortak import EK_KELIMELER  # noqa: E402
from test_klipleri_indir import ADRES, HttpDosya, metin  # noqa: E402

BOLUMLER = {"train": ("train_labels.csv", 57), "val": ("validation_labels.csv", 9), "test": ("test_labels.csv", 8)}


def main():
    cikis = Path(sys.argv[1])
    sinif = {r[1]: r[0] for r in csv.reader(io.StringIO(metin("SignList_ClassId_TR_EN.csv")))}
    no_ad = {sinif[k]: k for k in EK_KELIMELER}
    assert len(no_ad) == len(EK_KELIMELER) == 20
    satirlar, eksik = [], {}
    for b, (etiket_dosyasi, _) in BOLUMLER.items():
        (cikis / b).mkdir(parents=True, exist_ok=True)
        for klip, no in csv.reader(io.StringIO(metin(etiket_dosyasi))):
            if no in no_ad:
                satirlar.append((b, f"{b}_{klip}", no, no_ad[no], no_ad[no], ""))
                yol = cikis / b / f"{b}_{klip}_color.mp4"
                if not yol.exists():
                    eksik[(b, f"{klip}_color.mp4")] = yol
    with open(cikis / "secim.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["bolum", "klip", "autsl_sinif", "etiket", "autsl_ad", "olumsuz_grup"])
        w.writerows(satirlar)
    print(f"{len(satirlar)} klip ({', '.join(f'{b} {sum(s[0] == b for s in satirlar)}' for b in BOLUMLER)}), "
          f"{len(eksik)} indirilecek", flush=True)
    for b, (_, parca) in BOLUMLER.items():
        for i in range(1, parca + 1):
            if not any(k[0] == b for k in eksik):
                break
            with zipfile.ZipFile(io.BufferedReader(HttpDosya(f"{ADRES}/{b}/shard_{i:03d}_{parca:03d}.zip"),
                                                   1 << 22)) as z:
                for uye in z.infolist():
                    yol = eksik.pop((b, Path(uye.filename).name), None)
                    if yol is not None:
                        yol.write_bytes(z.read(uye))          # CRC burada denetlenir
            print(f"{b} parça {i}/{parca} tamam, kalan {len(eksik)}", flush=True)
    if eksik:
        raise SystemExit(f"bulunamadı ({len(eksik)}): {sorted(eksik)[:5]}")
    print(f"hazır: {cikis}")


if __name__ == "__main__":
    main()
