# v2_veri_bagla.py — v2'nin şifresi açılmış AUTSL kliplerini (isaret_dili_v2/veri_autsl ve veri_autsl_diger) v3'ün
# beklediği düzene bağlar: <çıkış>/secim.csv ve <çıkış>/{train,val,test}/<klip>_color.mp4 (sembolik bağ; kopya yok).
# autsl_indir.py'nin (şifre gerektirir) yerine geçer. Fark: "işaret yok" klipleri v2'nin 40 başka AUTSL işaretinden
# 640 klip (train 400, val 120, test 120; hepsi eğitimde görülen işaretler), v3'ün 1800 klibi yerine.
# Kullanım:  python egitim/v2_veri_bagla.py ../isaret_dili_v2 autsl
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import csv
import os
import sys

import ortak

if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
    raise SystemExit("Kullanım: python egitim/v2_veri_bagla.py <isaret_dili_v2 klasörü> <çıkış: autsl>")
v2, cikis = sys.argv[1], sys.argv[2]
satirlar = []
for alt, etiket_sabit in (("veri_autsl", None), ("veri_autsl_diger", ortak.ISARET_YOK)):
    kok = os.path.abspath(os.path.join(v2, alt))
    for s in csv.DictReader(open(os.path.join(kok, "etiketler.csv"), encoding="utf-8")):
        if s["kelime"] in ortak.CIKARILAN:            # çıkarılan kelime: klipleri hiç kullanılmaz
            continue
        klip = os.path.splitext(os.path.basename(s["dosya"]))[0]
        bolum = s["bolum"]
        hedef_kl = os.path.join(cikis, bolum)
        os.makedirs(hedef_kl, exist_ok=True)
        hedef = os.path.join(hedef_kl, klip + "_color.mp4")
        if not os.path.lexists(hedef):
            os.symlink(os.path.join(kok, s["dosya"]), hedef)
        etiket = etiket_sabit or s["kelime"]
        assert etiket in ortak.KELIMELER, etiket
        satirlar.append([bolum, klip, -1, etiket, s["kelime"], "egitimde_var" if etiket_sabit else ""])
with open(os.path.join(cikis, "secim.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["bolum", "klip", "autsl_sinif", "etiket", "autsl_ad", "olumsuz_grup"])
    w.writerows(satirlar)
say = {}
for r in satirlar:
    say[(r[0], r[3] == ortak.ISARET_YOK)] = say.get((r[0], r[3] == ortak.ISARET_YOK), 0) + 1
print({f"{b}{' isaret_yok' if y else ''}": n for (b, y), n in sorted(say.items())})
