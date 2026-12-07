# veri_indir.py — 5 kelimenin eğitim videolarını iki açık veri setinden indirir: WLASL ve MS-ASL.
# Kullanım:  python veri_indir.py            (çıktı: veri/ klasörü ve veri/etiketler.csv)
# İki veri seti de C-UDA lisanslıdır: eğitim için kullanılabilir, videolar başkalarına dağıtılamaz.
# Videolar HuggingFace'teki kopyalardan alınır. Zip dosyalarının tamamı indirilmez; HTTP Range ile
# yalnızca bu 5 kelimeye ait videolar okunur (toplam ~100 MB, 317 klip).

import csv
import json
import struct
import sys
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

KELIMELER = ["computer", "drink", "go", "help", "who"]
HF = "https://huggingface.co/datasets"
CIKTI = Path(sys.argv[1] if len(sys.argv) > 1 else "veri")


# ---------- Uzaktaki zip'ten seçerek okuma ----------
def _al(url, bas, son):
    istek = urllib.request.Request(url, headers={"Range": f"bytes={bas}-{son}", "User-Agent": "pilot-indir"})
    for deneme in range(4):
        try:
            with urllib.request.urlopen(istek, timeout=120) as y:
                return y.read()
        except Exception:
            if deneme == 3:
                raise


def zip_icerigi(url):
    """Zip'in sonundaki içindekiler tablosunu okur: {dosya adı: bilgi}."""
    istek = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "pilot-indir"})
    with urllib.request.urlopen(istek, timeout=60) as y:
        n, url = int(y.headers["Content-Length"]), y.geturl()
    kuyruk = _al(url, max(0, n - 65558), n - 1)
    i = kuyruk.rfind(b"PK\x05\x06")
    adet = struct.unpack("<H", kuyruk[i + 10:i + 12])[0]
    cd_boy, cd_ofs = struct.unpack("<II", kuyruk[i + 12:i + 20])
    if cd_ofs == 0xFFFFFFFF or adet == 0xFFFF:                      # ZIP64
        j = kuyruk.rfind(b"PK\x06\x07")
        z = _al(url, struct.unpack("<Q", kuyruk[j + 8:j + 16])[0], n - 1)
        adet, cd_boy, cd_ofs = struct.unpack("<QQQ", z[32:56])
    cd = _al(url, cd_ofs, cd_ofs + cd_boy - 1)
    uyeler, p = {}, 0
    while cd[p:p + 4] == b"PK\x01\x02":
        yontem = struct.unpack("<H", cd[p + 10:p + 12])[0]
        csize, usize = struct.unpack("<II", cd[p + 20:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        lofs = struct.unpack("<I", cd[p + 42:p + 46])[0]
        ad = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        ekstra = cd[p + 46 + nlen:p + 46 + nlen + elen]
        if 0xFFFFFFFF in (csize, usize, lofs):
            q = 0
            while q < len(ekstra):
                hid, hl = struct.unpack("<HH", ekstra[q:q + 4])
                if hid == 1:
                    r, degerler = q + 4, []
                    for v in (usize, csize, lofs):
                        if v == 0xFFFFFFFF:
                            v = struct.unpack("<Q", ekstra[r:r + 8])[0]
                            r += 8
                        degerler.append(v)
                    usize, csize, lofs = degerler
                q += 4 + hl
        uyeler[ad] = (url, yontem, csize, lofs)
        p += 46 + nlen + elen + clen
    return uyeler


def zipten_oku(bilgi):
    url, yontem, csize, lofs = bilgi
    bas = _al(url, lofs, lofs + 29)
    nlen, elen = struct.unpack("<HH", bas[26:30])
    veri = _al(url, lofs + 30 + nlen + elen, lofs + 30 + nlen + elen + csize - 1)
    return veri if yontem == 0 else zlib.decompress(veri, -15)


def json_indir(depo, dosya):
    with urllib.request.urlopen(f"{HF}/{depo}/resolve/main/{dosya}", timeout=120) as y:
        return json.loads(y.read())


# ---------- WLASL: 2000 kelime, 21.083 klip; bu 5 kelimeden 138 klip ----------
def wlasl_isleri():
    sozluk = json_indir("aipieces/WLASL", "WLASL_v0.3.json")
    # Aynı klibin birden çok kopyası var; en yüksek çözünürlüklü olan seçilir:
    # 1) aipieces: özgün çözünürlük, 2) Voxel51: 320x240, 3) lavinal712: 256 piksel genişlik (hepsi var)
    kaynaklar = []
    for z in ([f"aipieces/WLASL/resolve/main/videos/shard_{i:03d}_004.zip" for i in range(1, 5)] +
              [f"aipieces/WLASL/resolve/main/start_kit/videos/shard_{i:03d}_008.zip" for i in (1, 4, 5, 6, 7, 8)]):
        kaynaklar.append(("ozgun", zip_icerigi(f"{HF}/{z}")))
    kaynaklar.append(("kucuk", zip_icerigi(f"{HF}/lavinal712/WLASL/resolve/main/videos.zip")))
    isler = []
    for kayit in sozluk:
        if kayit["gloss"] not in KELIMELER:
            continue
        for ornek in kayit["instances"]:
            vid = ornek["video_id"]
            for tur, uyeler in kaynaklar:
                bilgi = next((uyeler[a] for a in (f"{vid}.mp4", f"videos/{vid}.mp4") if a in uyeler), None)
                if bilgi:
                    isler.append({"kelime": kayit["gloss"], "kaynak": "wlasl", "id": vid,
                                  "imza": f"wlasl{ornek['signer_id']}", "bolum": ornek["split"],
                                  "kalite": tur, "kutu": "", "bilgi": bilgi})
                    break
    return isler


# ---------- MS-ASL: 1000 kelime, YouTube'dan kesilmiş klipler; bu 5 kelimeden 179 klip ----------
def msasl_isleri():
    siniflar = json_indir("lavinal712/MS-ASL", "MSASL_classes.json")
    hedef = {siniflar.index(k): k for k in KELIMELER}
    isler = []
    for bolum in ("train", "val", "test"):
        ornekler = json_indir("lavinal712/MS-ASL", f"MSASL_{bolum}.json")
        uyeler = zip_icerigi(f"{HF}/lavinal712/MS-ASL/resolve/main/{bolum}.zip")
        for sira, o in enumerate(ornekler):
            ad = f"{bolum}/{sira:05d}.mp4"                 # zip'teki adı: json'daki sırası
            if o["label"] in hedef and ad in uyeler:
                isler.append({"kelime": hedef[o["label"]], "kaynak": "msasl", "id": f"{bolum}{sira:05d}",
                              "imza": f"msasl{o['signer_id']}", "bolum": bolum, "kalite": "ozgun",
                              "kutu": " ".join(f"{v:.4f}" for v in o["box"]), "bilgi": uyeler[ad]})
    return isler


def indir(is_):
    hedef = CIKTI / is_["kaynak"] / is_["kelime"] / f"{is_['id']}.mp4"
    if not hedef.exists():
        hedef.parent.mkdir(parents=True, exist_ok=True)
        gecici = hedef.with_suffix(".part")
        gecici.write_bytes(zipten_oku(is_["bilgi"]))
        gecici.rename(hedef)
    return hedef


if __name__ == "__main__":
    print("İçindekiler okunuyor...", flush=True)
    isler = wlasl_isleri() + msasl_isleri()
    print(f"{len(isler)} klip indirilecek", flush=True)
    with ThreadPoolExecutor(8) as havuz:
        for n, _ in enumerate(havuz.map(indir, isler), 1):
            if n % 50 == 0:
                print(f"  {n}/{len(isler)}", flush=True)
    with open(CIKTI / "etiketler.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.writer(f)
        yaz.writerow(["dosya", "kelime", "kaynak", "imza", "bolum", "kalite", "kutu"])
        for i in isler:
            yaz.writerow([f"{i['kaynak']}/{i['kelime']}/{i['id']}.mp4", i["kelime"], i["kaynak"],
                          i["imza"], i["bolum"], i["kalite"], i["kutu"]])
    print("Bitti:", CIKTI / "etiketler.csv")
