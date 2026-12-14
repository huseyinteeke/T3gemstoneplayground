# kuyruk.py — 14/15 Aralık gece zinciri: zaman modelini kartın yoluyla yeniden eğitme (19 kelime, dal zaman-yeniden)
# ve 39 kelimelik deneme (dal zaman-39-kelime). Bağımlılıklı iş kuyruğu: aynı anda en çok ENCOK iş, boş bellek
# BELLEK_MB'nin altındaysa yeni iş başlamaz. Durum: durum.txt; her işin günlüğü log/<iş>.txt.
# Çalıştırma: nohup ~/venvs/ozellik_env/bin/python kuyruk.py > kuyruk.txt 2>&1 &
import json
import os
import subprocess
import time

H = os.path.expanduser("~")
GECE = f"{H}/isaret_v3_calisma/gece"
Y = f"{H}/isaret_v3_calisma/yeniden_egitim"
M = f"{H}/isaret_v3_calisma/kelime39"
Z = f"{H}/T3_zaman/isaret_dili_v3"
K = f"{H}/T3_39kelime/isaret_dili_v3"
PY = f"{H}/venvs/ozellik_env/bin/python"
G = f"{H}/venvs/ozellik_gpu/bin/python"
TI = f"source {H}/ti_ortam.sh >/dev/null 2>&1;"
ENCOK = 6
BELLEK_MB = 3000
ACIL_MB = 500      # bunun altında en son başlayan iş durdurulup sıraya geri konur (14.12 gecesi bellek kilidi)
TMP = "/tmp/claude-1000/s/133259343573/scratchpad"

HUCRELER = {            # her biri öncekine tek değişiklik (F: B + olumsuz, karmadan ayrı etkisi için)
    "A": "--el avuct",                               # bugünkü S6b'nin düzeni (doğrulama dışarıda)
    "B": "--el iskt",                                # kartın yolu
    "C": "--el iskt --karma",                        # + bozulmalı veri
    "D": "--el iskt --karma --olumsuz",              # + geniş olumsuz havuz
    "E": "--el karisik --karma --olumsuz",           # iki el yolu birlikte
    "F": "--el iskt --olumsuz",                      # B + olumsuz (karmasız)
}
TOHUMLAR = (0, 1, 2)
OLUMSUZ_HUCRE = {"D", "E", "F"}


def bellek_mb():
    for s in open("/proc/meminfo"):
        if s.startswith("MemAvailable"):
            return int(s.split()[1]) // 1024
    return 0


def say(klasor):
    return len([f for f in os.listdir(klasor) if f.endswith(".npz") and not f.endswith(".part.npz")]) \
        if os.path.isdir(klasor) else 0


def dosyada(yol, metin):
    return os.path.exists(yol) and metin in open(yol, encoding="utf-8", errors="ignore").read()


def satir_say(csv_yol, kosul=lambda s: True):
    import csv
    return sum(1 for s in csv.DictReader(open(csv_yol, encoding="utf-8")) if kosul(s))


ISLER = []          # dict(ad, komut (str ya da işlev -> str), bag (adlar), cwd, bekle (işlev -> bool))


def is_(ad, komut=None, bag=(), cwd=Z, bekle=None):
    ISLER.append(dict(ad=ad, komut=komut, bag=list(bag), cwd=cwd, bekle=bekle))


# ---- dış işler (zaten çalışıyor): yalnız beklenir ----
is_("cikar19", bekle=lambda: os.path.exists(f"{Y}/log/cikar_bitti"))
is_("indir_olumsuz", bekle=lambda: dosyada(f"{Y}/log/olumsuz_indir.txt", "hazır"))
is_("indir39", bekle=lambda: dosyada(f"{M}/log/indir.txt", "hazır"))


def cikar(ad, kaynak, cikti, kirp, parca, cwd):
    is_(ad, f"OMP_NUM_THREADS=1 nice -n 5 {G} egitim/ozellik_cikar.py {kaynak} {cikti} --gpu --el-gpu "
        f"--turler avuct,iskt {'--kirp' if kirp else ''} --parca {parca}", bag=["o19"] + bag_ek[ad], cwd=cwd)


def karma(ad, kaynak, cikti, kirp, parca, cwd):
    is_(ad, f"OMP_NUM_THREADS=1 TMPDIR={TMP} nice -n 5 {G} deneyler/el_ust_sinir/bozuk_cikar.py karma {cikti} "
        f"--veri {kaynak} --bolum train,val --her 3 --turler avuct,iskt --el-gpu {'--kirp' if kirp else ''} "
        f"--parca {parca}", bag=["o19"] + bag_ek[ad], cwd=cwd)


def egitim(ad, hucre, tohum, kok, cikti, ek="", bag=(), cwd=Z, bayrak=None):
    is_(ad, lambda: f"nice -n 3 {PY} deneyler/zaman_yeniden/deney.py {hucre} "
        f"{bayrak() if bayrak else HUCRELER[hucre]} --tohum {tohum} --cihaz cuda --veri {kok} {ek} --cikti {cikti}",
        bag=bag, cwd=cwd)


def onbellek(ad, kok, altlar, bag, cwd):
    """Önbelleği (egit.veri_yukle'nin _onbellek_<el>_15.pkl'si) tek süreçte kurar: aynı anda başlayan eğitimler aynı
    dosyayı birlikte yazmasın."""
    is_(ad, f"""{PY} -c "import sys; sys.path.insert(0, 'deneyler/zaman_yeniden'); import deney
for a in {list(altlar)!r}:
    for el in ('iskt', 'avuct'):
        print(a, el, len(deney.yukle('{kok}/' + a, el)), flush=True)" """, bag=bag, cwd=cwd)


bag_ek = {}
# ---- 19 kelime: eğitimler A, B, C, F (olumsuzsuz önce), olumsuz çıkarımı, D, E ----
onbellek("o19", Y, ["ozellik_iskt", "kirpik_iskt", "karma_iskt", "karma_kirpik_iskt"], ["cikar19"], Z)
for h in ("A", "B", "C"):
    for t in TOHUMLAR:
        egitim(f"e19_{h}{t}", h, t, Y, f"{Y}/sonuc", bag=["o19"])
for i in (0, 1):
    for kd, kirp in (("olumsuz_iskt", False), ("olumsuz_kirpik_iskt", True)):
        bag_ek[f"c_{kd}_{i}"] = ["indir_olumsuz"]
        cikar(f"c_{kd}_{i}", f"{Z}/autsl_olumsuz", f"{Y}/{kd}", kirp, f"{i}/2", Z)
OLUMSUZ_C = [f"c_{kd}_{i}" for i in (0, 1) for kd in ("olumsuz_iskt", "olumsuz_kirpik_iskt")]
onbellek("o_olumsuz", Y, ["olumsuz_iskt", "olumsuz_kirpik_iskt"], OLUMSUZ_C + ["o19"], Z)
OLUMSUZ_C = ["o_olumsuz"]
# 39 kelime çıkarımı (19'un olumsuzlu eğitimleriyle aynı anda)
C39 = []
for i in range(3):
    for kd, kirp in (("ozellik_iskt", False), ("kirpik_iskt", True)):
        n = f"c39_{kd}_{i}"; bag_ek[n] = ["indir39"]; C39.append(n)
        cikar(n, f"{M}/autsl_ek", f"{M}/{kd}", kirp, f"{i}/3", K)
for i in range(2):
    for kd, kirp in (("karma_iskt", False), ("karma_kirpik_iskt", True)):
        n = f"k39_{kd}_{i}"; bag_ek[n] = ["indir39"]; C39.append(n)
        karma(n, f"{M}/autsl_ek", f"{M}/{kd}", kirp, f"{i}/2", K)
onbellek("o39", M, ["ozellik_iskt", "kirpik_iskt", "karma_iskt", "karma_kirpik_iskt"], list(C39), K)
C39 = ["o39", "o19"]
for h in ("F", "D", "E"):
    for t in TOHUMLAR:
        egitim(f"e19_{h}{t}", h, t, Y, f"{Y}/sonuc", bag=["o19"] + OLUMSUZ_C)
E19 = [f"e19_{h}{t}" for h in HUCRELER for t in TOHUMLAR]


def secim_isi(on, sonuc, cwd, bag):
    is_(f"{on}_secim", f"{PY} deneyler/zaman_yeniden/ozet.py {sonuc} --hucreler {','.join(HUCRELER)} "
        f"--sec {sonuc}/../secim.json > {sonuc}/../ozet_dog.txt 2>&1 && {PY} deneyler/zaman_yeniden/ozet.py {sonuc} "
        f"--hucreler {','.join(HUCRELER)} --kume test > {sonuc}/../ozet_test.txt 2>&1", bag=bag, cwd=cwd)


def secilen_bayrak(kok):
    def f():
        return HUCRELER[json.load(open(f"{kok}/secim.json"))["secilen"]] + " --tam-val"
    return f


secim_isi("s19", f"{Y}/sonuc", Z, E19)
for t in TOHUMLAR:
    egitim(f"son19_{t}", "SON", t, Y, f"{Y}/son_egitim", bag=["s19_secim"], bayrak=secilen_bayrak(Y))

# ---- 19 kelime: paketleme (S6b'yi geçerse ONNX, 16 bit derleme, kart taklidi; S6b yedekte) ----
PAKET19 = f"""set -e
{PY} deneyler/zaman_yeniden/degerlendir.py {Y}/SON.pt SON {Y}/son --birlestir {' '.join(f'{Y}/son_egitim/SON__t{t}.pt' for t in TOHUMLAR)}
{PY} deneyler/zaman_yeniden/degerlendir.py zaman_modeli.pt S6b {Y}/son
{PY} deneyler/zaman_yeniden/ozet.py {Y}/son --kume test > {Y}/son/ozet_test.txt
{PY} - <<'EOF'
import json, sys
sys.path.insert(0, "deneyler/zaman_yeniden")
import numpy as np, ozet
h = ozet.yukle("{Y}/son")
p = {{}}
for ad in ("SON", "S6b"):
    ts = h[ad]; p[ad] = {{}}
    for km in [k[:-2] for k in ts[0] if k.endswith("_p") and k.startswith("test")]:
        lp = np.mean([np.log(np.clip(t[km + "_p"], 1e-9, 1)) for t in ts], 0)
        p[ad][km] = ozet.olcu(ts[0][km + "_g"], lp)
ort = {{ad: float(np.mean([o["f1"] for o in v.values()])) for ad, v in p.items()}}
gecti = ort["SON"] > ort["S6b"] and p["SON"]["test_kart_iskt"]["f1"] >= p["S6b"]["test_kart_iskt"]["f1"]
json.dump({{"gecti": gecti, "test_f1_ort": ort, "olcu": p}}, open("{Y}/karar.json", "w"), indent=1)
print("karar:", gecti, ort)
EOF
"""
PAKET_DEVAM = """
if {py} -c "import json,sys; sys.exit(0 if json.load(open('{kok}/karar.json'))['gecti'] else 1)"; then
  test -e zaman_modeli_S6b.pt || cp zaman_modeli.pt zaman_modeli_S6b.pt
  test -e onnx/zaman_S6b.onnx || cp onnx/zaman.onnx onnx/zaman_S6b.onnx
  test -e siniflar_S6b.txt || cp siniflar.txt siniflar_S6b.txt
  test -d artifacts_16/zaman_S6b || cp -r artifacts_16/zaman artifacts_16/zaman_S6b
  cp {kok}/SON.pt zaman_modeli.pt
  {py} egitim/disari_aktar.py zaman_modeli.pt
  {py} derleme/kalibrasyon_hazirla.py autsl {kalib} --yalniz-zaman
  bash -c '{ti} python3 derleme/derle.py artifacts_16 16 zaman'
  xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin
  {py} deneyler/zaman_yeniden/emule_test.py --hazirla {kok}/test_pencereleri.npz {ek}
  bash -c '{ti} python3 deneyler/zaman_yeniden/emule_test.py artifacts_16/zaman --pencereler {kok}/test_pencereleri.npz' | grep "^test_" > {kok}/emule_SON.txt
  bash -c '{ti} python3 derleme/emule_et.py artifacts_16 --modeller zaman' > {kok}/emule_et_SON.txt 2>&1 || true
  echo PAKET_TAMAM
else
  echo "S6b geçilemedi: dışa aktarılmadı"
fi
"""
is_("paket19", PAKET19 + PAKET_DEVAM.format(py=PY, kok=Y, kalib=f"{Y}/ozellik_iskt", ti=TI, ek=""),
    bag=[f"son19_{t}" for t in TOHUMLAR])

# ---- 39 kelime ----
E39 = []
for h in HUCRELER:
    for t in TOHUMLAR:
        n = f"e39_{h}{t}"; E39.append(n)
        egitim(n, h, t, Y, f"{M}/sonuc", ek=f"--ek-veri {M}", bag=C39 + (OLUMSUZ_C if h in OLUMSUZ_HUCRE else []),
               cwd=K)
secim_isi("s39", f"{M}/sonuc", K, E39)
for t in TOHUMLAR:
    egitim(f"son39_{t}", "SON", t, Y, f"{M}/son_egitim", ek=f"--ek-veri {M}", bag=["s39_secim"], cwd=K,
           bayrak=secilen_bayrak(M))
PAKET39 = f"""set -e
{PY} deneyler/zaman_yeniden/degerlendir.py {M}/SON.pt SON {M}/son --ek-veri {M} --birlestir {' '.join(f'{M}/son_egitim/SON__t{t}.pt' for t in TOHUMLAR)}
{PY} deneyler/zaman_yeniden/ozet.py {M}/son --kume test > {M}/son/ozet_test.txt
echo '{{"gecti": true, "not": "39 kelime deneme dalı: karşılaştırma ölçüsü yok, her durumda dışa aktarılır"}}' > {M}/karar.json
"""
is_("paket39", PAKET39 + PAKET_DEVAM.format(py=PY, kok=M, kalib=f"{Y}/ozellik_iskt", ti=TI, ek=f"--ek {M}"),
    bag=[f"son39_{t}" for t in TOHUMLAR] + ["paket19"], cwd=K)


# ---- yürütücü ----
def main():
    os.makedirs(f"{GECE}/log", exist_ok=True)
    durum = {i["ad"]: "bekliyor" for i in ISLER}
    if os.path.exists(f"{GECE}/tamam.txt"):        # yeniden başlatmada biten işler atlanır
        for a in open(f"{GECE}/tamam.txt").read().split():
            durum[a] = "bitti"
    calisan = {}
    bas = {}
    son_baslatma = 0
    while True:
        for ad, p in list(calisan.items()):
            r = p.poll()
            if r is not None:
                durum[ad] = "bitti" if r == 0 else f"HATA({r})"
                del calisan[ad]
                if r == 0:
                    open(f"{GECE}/tamam.txt", "a").write(ad + "\n")
                print(f"{time.strftime('%H:%M')} {ad}: {durum[ad]} ({(time.time() - bas[ad]) / 60:.0f} dk)", flush=True)
        if calisan and bellek_mb() < ACIL_MB:
            ad = max(calisan, key=lambda a: bas[a])
            subprocess.run(["pkill", "-TERM", "-P", str(calisan[ad].pid)]); calisan[ad].terminate(); calisan[ad].wait()
            del calisan[ad]; durum[ad] = "bekliyor"; son_baslatma = time.time() + 120
            print(f"{time.strftime('%H:%M')} {ad}: bellek azaldı, durduruldu, sıraya geri kondu", flush=True)
        for i in ISLER:
            ad = i["ad"]
            if durum[ad] != "bekliyor":
                continue
            if any(durum[b].startswith("HATA") or durum[b] == "atlandı" for b in i["bag"]):
                durum[ad] = "atlandı"
                print(f"{time.strftime('%H:%M')} {ad}: atlandı (bağımlılık hatalı)", flush=True)
                continue
            if i["bekle"] is not None:
                if i["bekle"]():
                    durum[ad] = "bitti"
                    print(f"{time.strftime('%H:%M')} {ad}: hazır (dış iş)", flush=True)
                continue
            if not all(durum[b] == "bitti" for b in i["bag"]):
                continue
            if len(calisan) >= ENCOK or bellek_mb() < BELLEK_MB or time.time() - son_baslatma < 20:
                break           # sıra korunur: öndeki iş yer bulmadan arkadaki başlamaz
            komut = i["komut"]() if callable(i["komut"]) else i["komut"]
            log = open(f"{GECE}/log/{ad}.txt", "w")
            log.write(f"# {time.strftime('%d.%m %H:%M')} cwd={i['cwd']}\n# {komut}\n")
            log.flush()
            calisan[ad] = subprocess.Popen(["bash", "-c", komut], cwd=i["cwd"], stdout=log, stderr=subprocess.STDOUT)
            durum[ad] = "çalışıyor"; bas[ad] = son_baslatma = time.time()
            print(f"{time.strftime('%H:%M')} {ad}: başladı (boş bellek {bellek_mb()} MB)", flush=True)
        with open(f"{GECE}/durum.txt", "w") as f:
            f.write(time.strftime("%d.%m %H:%M") + f", boş bellek {bellek_mb()} MB\n")
            for d in ("çalışıyor", "bekliyor", "bitti", "atlandı"):
                f.write(f"{d}: {' '.join(a for a, v in durum.items() if v == d)}\n")
            f.write(f"HATA: {' '.join(a for a, v in durum.items() if v.startswith('HATA'))}\n")
        if not calisan and all(v != "bekliyor" for v in durum.values()):
            print("KUYRUK BİTTİ", flush=True)
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
