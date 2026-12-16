# canli_tani.py — kameradan canlı işaret dili tanıma (T3 Gemstone O1).
#
#   Kamera (IMX500) -> ISP + MSC (VPAC) -> uzun kenar 512 -> 15 FPS kare seçimi -> 640x640 gri tuval (sol üst)
#   -> iskelet (C7x_2) + el kırpması ve el modeli (C7x_1) -> son 32 kare (~2,1 s) -> zaman modeli -> kelime
#   (v3: Türk İşaret Dili, 19 kelime + "isaret_yok")
#
# Sonuç terminale yazılır ve tarayıcıda görüntülenir: http://<BIND>:<port> (iskelet noktaları, kelime, olasılıklar).
# "İşaret yok": en yüksek olasılık --esik'in altındaysa, son pencerenin çoğunda el görünmüyorsa ya da en olası sınıf
# "isaret_yok" ise kelime yazılmaz.
#
# Kullanım (TIDL root ister):
#   sudo BIND=<kart-IP> python3 kart/canli_tani.py                       IMX500 kamerası
#   sudo BIND=<kart-IP> python3 kart/canli_tani.py --kaynak video.mp4    kamera yerine video dosyası (deneme)
#   python3 kart/canli_tani.py --kaynak video.mp4 --cpu --sure 20       root'suz duman testi (modeller A53'te float)

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import collections
import csv
import json
import urllib.parse
import os
import queue
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

# Proje kökü (isaret_dili_v3/; yarışma paketinde takım klasörü): modeller onnx/ + artifacts_16/ ya da model/
KOK = Path(__file__).resolve().parents[1]
# Modeller: bu klasörde (repo düzeni: onnx/, artifacts_16/) ya da yarışma paketinde ../model/ (onnx/, artifacts/)
MODEL_ONNX = KOK / "onnx" if (KOK / "onnx").is_dir() else KOK / "model" / "onnx"
MODEL_ARTIFACTS = KOK / "artifacts_16" if (KOK / "artifacts_16").is_dir() else KOK / "model" / "artifacts"
import ortak    # noqa: E402
import tanima   # noqa: E402
import kamera   # noqa: E402
import ti_istatistik  # noqa: E402
from ortak import KELIMELER, N, EL_OZ  # noqa: E402

CUBUK = 5          # ekranda olasılığı gösterilen kelime sayısı (en olasılar)
DIGER = ortak.ISARET_YOK   # "işaret yok" sınıfı (başka işaret, durgun duruş, kişi yok): kelime olarak yazılmaz

KOL = ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6))   # omuz-dirsek-bilek, omuz-omuz
# El noktaları (MediaPipe): 0 bilek, 1-4 başparmak, 5-8 işaret, 9-12 orta, 13-16 yüzük, 17-20 serçe
EL_BAG = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
          (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17))
EL_AD = ("sol", "sag")                             # kişinin kendi solu/sağı (COCO); kamera aynalı değil
EL_RENK = ((255, 80, 255), (255, 200, 0))          # BGR: sol macenta, sağ camgöbeği
SAKLA = 4 * N                                      # bellekte tutulan kare sayısı

# Tarayıcı sayfası: solda görüntü (MJPEG), sağda kartın istatistikleri (/istatistik, saniyede bir).
# İstatistikler TI'ın perf_stats işlevlerinden gelir (kart/ti_istatistik.cpp); çizim tarayıcıda yapılır, A53'e yük değil.
SAYFA = """<!doctype html><meta charset=utf-8><title>Isaret dili</title>
<style>
body{margin:0;background:#111;color:#ddd;font:13px system-ui,sans-serif;display:flex;height:100vh}
#g{flex:1;min-width:0;display:flex;align-items:center;justify-content:center;position:relative}
#geri{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font-size:22vh;font-weight:700;color:#fff;text-shadow:0 0 20px #000;pointer-events:none}
#yan{width:250px;overflow:auto;background:#1a1a1a;border-left:1px solid #333}
#kayit{padding:10px 12px;border-bottom:1px solid #333}
button{font:inherit;color:#eee;background:#333;border:1px solid #555;border-radius:5px;padding:6px 8px;margin:2px;cursor:pointer}
button.ana{background:#c0392b;border-color:#c0392b;font-size:16px;width:100%}button.sec{background:#2d6cdf;border-color:#2d6cdf}
#g img{max-width:100%;max-height:100vh;object-fit:contain}
#p{padding:10px 12px}
h3{margin:12px 0 4px;font-size:11px;color:#888;text-transform:uppercase;letter-spacing:.05em}
.s{display:flex;align-items:center;gap:6px;margin:3px 0}.s b{width:70px;font-weight:500;white-space:nowrap}
.c{flex:1;height:8px;background:#333;border-radius:4px;overflow:hidden}.c i{display:block;height:100%;background:#4a9eff}
.s span{width:62px;text-align:right;font-variant-numeric:tabular-nums}
#k{font-size:11px;color:#777;margin-top:12px}
@media(max-width:800px){body{flex-direction:column;height:auto}#yan{width:auto;border:0}}
</style>
<div id=g><img src='/akis'><div id=geri></div></div><div id=yan><div id=kayit></div><div id=p>Bekleniyor...</div></div>
<script>
const ADI={mpu1_0:"A53 (top.)",mcu2_0:"R5F (VPAC)",c7x_1:"C7x_1 el",c7x_2:"C7x_2 iskelet"};
function s(ad,deger,en,birim,yuzde){let o=en?Math.min(100,100*deger/en):0;
 return `<div class=s><b>${ad}</b><div class=c><i style="width:${o}%;background:${o>85?'#e5534b':o>60?'#d29922':'#4a9eff'}"></i></div><span>${deger.toFixed(yuzde?0:1)}${birim}</span></div>`}
async function yenile(){try{const d=await (await fetch('/istatistik')).json();let h='';const u=d.uygulama||{};
 h+='<h3>Uygulama</h3>';
 if(u.fps!=null)h+=s('İşlenen',u.fps,u.hedef_fps||15,' FPS');
 if(u.kamera_fps)h+=s('Kamera',u.kamera_fps,40,' FPS');
 if(u.kare_ms!=null)h+=s('Kare',u.kare_ms,1000/(u.hedef_fps||15),' ms');
 if(u.iskelet_ms!=null)h+=s('İskelet',u.iskelet_ms,1000/(u.hedef_fps||15),' ms');
 if(u.el_ms!=null)h+=s('El',u.el_ms,1000/(u.hedef_fps||15),' ms');
 const t=d.ti||{};
 if(t.cpu){h+='<h3>Çekirdek yükü (TI)</h3>';for(const[k,v]of Object.entries(t.cpu))h+=s(ADI[k]||k,v,100,'%',1)}
 if(t.hwa&&Object.keys(t.hwa).length){h+='<h3>Donanım hızlandırıcı</h3>';for(const[k,v]of Object.entries(t.hwa))h+=s(k.replace('VPAC1_',''),v,100,'%',1)}
 if(t.a53&&Object.keys(t.a53).length){h+='<h3>A53 çekirdekleri</h3>';for(const[k,v]of Object.entries(t.a53))h+=s(k,v,100,'%',1)}
 if(t.ddr&&t.ddr.toplam){h+='<h3>DDR (MB/s)</h3>';h+=s('Okuma',t.ddr.okuma,t.ddr.toplam,'',1);h+=s('Yazma',t.ddr.yazma,t.ddr.toplam,'',1);
  h+=`<div id=k>tepe ${t.ddr.tepe_okuma} / ${t.ddr.tepe_yazma}, kapasite ${t.ddr.toplam} MB/s</div>`}
 if(t.sicaklik){h+='<h3>Sıcaklık</h3>';for(const[k,v]of Object.entries(t.sicaklik))h+=s(k.replace('thermal_zone','bölge '),v,105,' °C')}
 h+=`<div id=k>kaynak: ${t.kaynak==='ti'?'TI perf_stats':'yalnız Linux (root değil ya da derlenemedi)'}</div>`;
 document.getElementById('p').innerHTML=h}catch(e){document.getElementById('p').textContent='Bağlantı yok'}}
yenile();setInterval(yenile,1000);

// --- video kaydı: 3-2-1, hareket, Bitti, kelime seç, kaydet ya da sil ---
const KELIMELER=__KELIMELER__;
const K=document.getElementById('kayit'),G=document.getElementById('geri');
let secili=null,saat=null,sayimda=false,son='';
async function iste(yol){const r=await fetch('/kayit/'+yol,{method:'POST'});const d=await r.json();if(!r.ok)throw new Error(d.hata||r.status);return d}
function bas(not_){secili=null;K.innerHTML=`<button class=ana onclick="basla()">● Kayıt (boşluk)</button><div id=k>${not_||son}</div>`}
async function basla(){if(sayimda)return;sayimda=true;K.innerHTML='Hazırlan...';
 for(const n of [3,2,1]){G.textContent=n;await new Promise(t=>setTimeout(t,1000))}
 try{await iste('basla')}catch(e){G.textContent='';sayimda=false;return bas('Başlatılamadı: '+e.message)}
 sayimda=false;G.textContent='YAP';setTimeout(()=>{if(G.textContent==='YAP')G.textContent=''},600);
 K.innerHTML='<button class=ana onclick="bitir()">■ Bitti (boşluk)</button><div id=k>kaydediliyor (en çok 10 s)</div>';
 saat=setTimeout(bitir,10000)}
async function bitir(){if(!saat)return;clearTimeout(saat);saat=null;G.textContent='';
 let d;try{d=await iste('bitir')}catch(e){return bas('Hata: '+e.message)}
 if(!d.kare)return bas('Kare alınamadı');
 sec(d)}
function sec(d){const n=`${d.sure} s, model: <b>${d.tahmin||'(kelime yazmadı)'}</b>`;
 K.innerHTML=`<div id=k>${n}</div><div>Ne yaptın?</div>`+KELIMELER.map(k=>`<button data-k="${k}">${k}</button>`).join('')+
  '<div style="margin-top:8px">Kaydedilsin mi?</div><button class=sec id=evet disabled>Evet, kaydet</button><button id=hayir>Hayır, sil</button>';
 K.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>{secili=b.dataset.k;K.querySelectorAll('[data-k]').forEach(x=>x.className=x===b?'sec':'');document.getElementById('evet').disabled=false});
 document.getElementById('evet').onclick=async()=>{try{const r=await iste('kaydet?kelime='+secili);son=`Kaydedildi: ${secili} (bu kelimede ${r.adet})`;bas()}catch(e){alert('Kaydedilemedi: '+e.message)}};
 document.getElementById('hayir').onclick=async()=>{await iste('sil');son='Silindi';bas()}}
document.addEventListener('keydown',e=>{if(e.code!=='Space')return;e.preventDefault();if(saat)bitir();else if(!secili&&K.querySelector('.ana'))basla()});
bas();
</script>"""


# ------------------------------------------------------------------------------------------------
# Tarayıcı görüntüsü (MJPEG)
# ------------------------------------------------------------------------------------------------

class Yayin:
    def __init__(self, adres, port):
        self.jpeg, self.sayac = None, 0
        self.kosul = threading.Condition()
        self.izleyici = 0               # /akis'e bağlı tarayıcı sayısı: kimse izlemiyorsa çizim/JPEG yapılmaz
        self.sonuc_sayac = 0
        self.istatistik_fn = None       # /istatistik: sayfanın yan panelindeki sayılar (saniyede bir istenir)
        yayin = self
        self.klip = KlipKayit(KOK / "benim_testlerim" / "canli", ortak.HEDEF_FPS)

        class Isleyici(BaseHTTPRequestHandler):
            def do_GET(s):
                if s.path == "/":
                    veri = SAYFA.replace("__KELIMELER__", json.dumps(list(KELIMELER))).encode()
                    s.send_response(200)
                    s.send_header("Content-Type", "text/html; charset=utf-8")
                    s.send_header("Content-Length", str(len(veri)))
                    s.end_headers()
                    s.wfile.write(veri)
                    return
                if s.path == "/istatistik":
                    try:
                        veri = json.dumps(yayin.istatistik_fn() if yayin.istatistik_fn else {}).encode()
                    except Exception as e:  # noqa: BLE001  sayfa yenilemesi tanımayı asla durdurmasın
                        veri = json.dumps({"hata": str(e)}).encode()
                    s.send_response(200)
                    s.send_header("Content-Type", "application/json")
                    s.send_header("Cache-Control", "no-store")
                    s.send_header("Content-Length", str(len(veri)))
                    s.end_headers()
                    s.wfile.write(veri)
                    return
                if s.path == "/ham.nv12" and getattr(yayin.kaynak, "son_ham", None) is not None:
                    veri = yayin.kaynak.son_ham.tobytes()    # renk ayarı için ham kamera karesi (NV12)
                    s.send_response(200)
                    s.send_header("Content-Type", "application/octet-stream")
                    s.send_header("Content-Length", str(len(veri)))
                    s.end_headers()
                    s.wfile.write(veri)
                    return
                if s.path != "/akis":
                    s.send_error(404)
                    return
                s.send_response(200)
                s.send_header("Content-Type", "multipart/x-mixed-replace; boundary=kare")
                s.send_header("Cache-Control", "no-store")
                s.end_headers()
                son = -1
                with yayin.kosul:
                    yayin.izleyici += 1
                try:
                    while True:
                        with yayin.kosul:
                            yayin.kosul.wait_for(lambda: yayin.sayac != son, timeout=5)
                            son, veri = yayin.sayac, yayin.jpeg
                        if veri is None:
                            continue
                        s.wfile.write(b"--kare\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                      + str(len(veri)).encode() + b"\r\n\r\n" + veri + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    with yayin.kosul:
                        yayin.izleyici -= 1

            def do_POST(s):
                yol = urllib.parse.urlsplit(s.path)
                kod, yanit = 200, {}
                try:
                    if yol.path == "/kayit/basla":
                        yayin.klip.basla()
                    elif yol.path == "/kayit/bitir":
                        yanit = yayin.klip.bitir()
                    elif yol.path == "/kayit/kaydet":
                        yanit = yayin.klip.kaydet(urllib.parse.parse_qs(yol.query).get("kelime", [""])[0])
                    elif yol.path == "/kayit/sil":
                        yayin.klip.sil()
                    else:
                        kod = 404
                except Exception as e:  # noqa: BLE001  kayıt hatası tanımayı durdurmasın, sayfada görünsün
                    kod, yanit = 400, {"hata": str(e)}
                veri = json.dumps(yanit).encode()
                s.send_response(kod)
                s.send_header("Content-Type", "application/json")
                s.send_header("Content-Length", str(len(veri)))
                s.end_headers()
                s.wfile.write(veri)

            def log_message(*_):
                pass

        self.sunucu = ThreadingHTTPServer((adres, port), Isleyici)
        self.sunucu.daemon_threads = True
        threading.Thread(target=self.sunucu.serve_forever, daemon=True).start()

        # Ekran tanımadan bağımsız: kameranın her yeni karesi, tanımanın son sonuçlarıyla çizilip sıkıştırılır
        # (görüntü kamera hızında akar; JPEG ~10-45 ms tanıma döngüsünü bekletmez).
        self.sonuc = (None, None, None, 0.0, 0.0, 0.0, None)   # noktalar, karar, p, el_orani, fps, ms, eller
        self.kaynak, self.donustur = None, None
        # --senkron: ekrana kameranın en son karesi yerine, çizimi (iskelet + eller) hesaplanmış karenin kendisi basılır
        self.senkron, self._senkron = False, (0, None, None)

    @property
    def sonuc(self):
        return self._sonuc

    @sonuc.setter
    def sonuc(self, deger):             # her yeni tanıma sonucu ekranda bir kare demek (işlenen hızda)
        self._sonuc = deger
        self.sonuc_sayac += 1

    def senkron_koy(self, rgb, sonuc):
        with self.kosul:
            self._senkron = (self._senkron[0] + 1, rgb, sonuc)

    def baslat(self, kaynak, donustur):
        self.kaynak, self.donustur = kaynak, donustur
        threading.Thread(target=self._ciz_sikistir, daemon=True).start()

    def _ciz_sikistir(self):
        son = 0
        while True:
            if not self.izleyici:
                time.sleep(0.05)
                continue
            if self.senkron:
                with self.kosul:
                    sayac, rgb, sonuc = self._senkron
            else:
                # kameranın en son karesi, ama yalnız yeni bir tanıma sonucu gelince (kamera hızında değil)
                sayac, sonuc = self.sonuc_sayac, self.sonuc
                rgb = None
                if sayac != son:
                    try:
                        _, yuv, rgb = self.kaynak.son()
                    except RuntimeError:
                        return
                    if rgb is None and yuv is not None:
                        rgb = self.kaynak.rgb_cevir(yuv)
            if rgb is None or sayac == son:
                time.sleep(0.005)
                continue
            son = sayac
            ok, j = cv2.imencode(".jpg", ciz(rgb if self.senkron else self.donustur(rgb), *sonuc), [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok:
                with self.kosul:
                    self.jpeg, self.sayac = j.tobytes(), self.sayac + 1
                    self.kosul.notify_all()


class KlipKayit:
    """Sayfadaki "Kayıt" düğmesi: tanımaya giren kareleri (çizimsiz) bellekte tutar; "Evet" denirse
    benim_testlerim/canli/<kelime>/<kelime>__<zaman>.mp4 olarak yazar (kart_tani.py ile ölçülebilir) ve
    modelin o sıradaki kararlarını yanındaki .csv'ye koyar. Yüz içerir: git'e girmez, paylaşma."""

    EN_COK = 180                                     # kare (~12 s): unutulan kayıt belleği doldurmasın

    def __init__(self, klasor, fps):
        self.klasor, self.fps = klasor, fps
        self.kilit = threading.Lock()
        self.kareler, self.kararlar, self.acik = [], [], False

    def kare(self, rgb, karar, p):
        with self.kilit:
            if not self.acik or len(self.kareler) >= self.EN_COK:
                return
            self.kareler.append(rgb.copy())
            self.kararlar.append((karar or "", "" if p is None else KELIMELER[int(np.argmax(p))],
                                  0.0 if p is None else float(np.max(p))))

    def basla(self):
        with self.kilit:
            self.kareler, self.kararlar, self.acik = [], [], True

    def bitir(self):
        with self.kilit:
            self.acik = False
            yazilan = collections.Counter(k for k, _, _ in self.kararlar if k)
            return {"kare": len(self.kareler), "sure": round(len(self.kareler) / self.fps, 1),
                    "tahmin": yazilan.most_common(1)[0][0] if yazilan else ""}

    def sil(self):
        with self.kilit:
            self.kareler, self.kararlar, self.acik = [], [], False

    def kaydet(self, kelime):
        if kelime not in KELIMELER:                  # dosya yoluna yalnız bilinen adlar girer
            raise ValueError(f"bilinmeyen kelime: {kelime!r}")
        with self.kilit:
            if not self.kareler:
                raise ValueError("kaydedilecek kare yok")
            hedef = self.klasor / kelime
            os.makedirs(hedef, exist_ok=True)
            for d in (self.klasor.parent, self.klasor, hedef):
                try:
                    os.chmod(d, 0o777)               # sudo ile çalışsa da kullanıcı okuyup silebilsin
                except PermissionError:
                    pass
            ad = f"{kelime}__{time.strftime('%Y%m%d_%H%M%S')}_{int(time.time() * 1000) % 1000:03d}"
            h, w = self.kareler[0].shape[:2]
            yazici = cv2.VideoWriter(str(hedef / f"{ad}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not yazici.isOpened():
                raise OSError("video yazıcı açılamadı")
            for rgb in self.kareler:
                yazici.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            yazici.release()
            with open(hedef / f"{ad}.csv", "w", newline="", encoding="utf-8") as f:
                y = csv.writer(f)
                y.writerow(["kare", "karar", "en_olasi", "olasilik"])
                y.writerows([i, k, e, f"{o:.3f}"] for i, (k, e, o) in enumerate(self.kararlar))
            for u in ("mp4", "csv"):
                os.chmod(hedef / f"{ad}.{u}", 0o666)
            self.kareler, self.kararlar = [], []
            print(f"KLİP kaydedildi: {hedef / ad}.mp4", flush=True)
            return {"adet": len(list(hedef.glob("*.mp4")))}


class KayitYazici:
    """--video-kaydet: tanımaya giren her karenin görüntüsünü (çizimsiz) canli_kayit/<zaman>/goruntu.avi'ye (MJPEG,
    işlenen FPS'te) ve her karenin tahminini tahmin.csv'ye yazar. Yazma ayrı iş parçacığında; kuyruk dolarsa kare
    atlanır (sayılır) ki tanıma yavaşlamasın. Veri yerelde kalır (canli_kayit/ git'e girmez; yüz içerir, paylaşma)."""

    def __init__(self, klasor, fps):
        self.klasor, self.fps = klasor, fps
        os.makedirs(klasor, exist_ok=True)
        os.chmod(klasor, 0o777)                      # sudo ile çalışsa da kullanıcı dosyaları okuyup silebilsin
        self.kuyruk, self.dusen, self.yazilan = queue.Queue(maxsize=90), 0, 0
        self.is_ = threading.Thread(target=self._calis, daemon=True)
        self.is_.start()

    def yaz(self, rgb, kare, karar, p, el_orani):
        try:
            self.kuyruk.put_nowait((rgb.copy(), kare, time.time(), karar, p, el_orani))
        except queue.Full:
            self.dusen += 1

    def _calis(self):
        yazici, f, w = None, open(self.klasor / "tahmin.csv", "w", newline="", encoding="utf-8"), None
        w = csv.writer(f)
        w.writerow(["kare", "unix_zaman", "karar", "en_olasi", "olasilik", "el_orani"])
        while True:
            oge = self.kuyruk.get()
            if oge is None:
                break
            rgb, kare, t, karar, p, el_orani = oge
            if yazici is None:
                yazici = cv2.VideoWriter(str(self.klasor / "goruntu.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                         self.fps, (rgb.shape[1], rgb.shape[0]))
            yazici.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            en = "" if p is None else KELIMELER[int(np.argmax(p))]
            w.writerow([kare, f"{t:.3f}", karar or "", en, "" if p is None else f"{float(np.max(p)):.3f}",
                        f"{el_orani:.2f}"])
            self.yazilan += 1
            if self.yazilan % 30 == 0:
                f.flush()
        if yazici:
            yazici.release()
        f.close()

    def kapat(self):
        self.kuyruk.put(None)
        self.is_.join(timeout=30)


def ciz(rgb, noktalar, karar, p, el_orani, fps, ms, eller=None):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    k = max(1, w // 500)
    if noktalar is not None:
        for a, b in KOL:
            if noktalar[a, 2] > 0.3 and noktalar[b, 2] > 0.3:
                cv2.line(bgr, tuple(int(v) for v in noktalar[a, :2]), tuple(int(v) for v in noktalar[b, :2]),
                         (0, 200, 255), 2 * k)
        for x, y, g in noktalar:
            if g > 0.3:
                cv2.circle(bgr, (int(x), int(y)), 4 * k, (0, 255, 0), -1)
    for i, el in enumerate(eller or ()):               # el kutusu + C7x'teki el modelinin 21 noktası
        if el is None:
            continue
        renk = EL_RENK[i]
        cv2.polylines(bgr, [np.round(el["kutu"]).astype(np.int32)], True, renk, 1 * k)
        if el["n"] is not None:
            n = np.round(el["n"]).astype(np.int32)
            for a, b in EL_BAG:
                cv2.line(bgr, tuple(n[a]), tuple(n[b]), renk, 1 * k)
            for x, y in n:
                cv2.circle(bgr, (int(x), int(y)), 2 * k, (255, 255, 255), -1)
        x0, y0 = np.round(el["kutu"][0]).astype(int)
        cv2.putText(bgr, f"{EL_AD[i]} {el['var']:.2f}", (int(x0), max(int(y0) - 6 * k, 70 * k)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k, renk, 1 * k)
    cv2.rectangle(bgr, (0, 0), (w, 60 * k), (0, 0, 0), -1)
    metin = karar.upper() if karar else "-"
    cv2.putText(bgr, metin, (12 * k, 45 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.5 * k,
                (80, 255, 80) if karar else (160, 160, 160), 3 * k)
    cv2.putText(bgr, f"{fps:.1f} FPS  {ms:.0f} ms/kare  el %{100 * el_orani:.0f}", (w - 330 * k, 38 * k),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6 * k, (220, 220, 220), 1 * k)
    if p is not None:                                # olasılık çubukları: en olası CUBUK kelime
        sira = np.argsort(-p)[:CUBUK]
        for i, (kel, q) in enumerate((KELIMELER[j], p[j]) for j in sira):
            y = h - (len(sira) - i) * 26 * k
            cv2.rectangle(bgr, (10 * k, y), (10 * k + int(200 * k * q), y + 18 * k), (0, 160, 255), -1)
            cv2.putText(bgr, f"{kel} {q:.2f}", (14 * k, y + 14 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * k,
                        (255, 255, 255), 1 * k)
    return bgr


# ------------------------------------------------------------------------------------------------

def kirp(tanici):
    """Canlıda listeler sınırsız büyümesin: son SAKLA kare tutulur (el özellikleri iskeletlerle hizalı kalır)."""
    fazla = len(tanici.iskeletler) - SAKLA
    if fazla > 0:
        del tanici.iskeletler[:fazla]
        del tanici.el_ozellikleri[:fazla]
    if len(tanici.sureler) > SAKLA:
        del tanici.sureler[:len(tanici.sureler) - SAKLA]


def dondur(yuv, rgb, aci, ayna):
    k = (aci // 90) % 4
    if k:
        yuv = tuple(np.ascontiguousarray(np.rot90(a, k)) for a in yuv)
        rgb = np.ascontiguousarray(np.rot90(rgb, k))
    if ayna:
        yuv = tuple(np.ascontiguousarray(a[:, ::-1]) for a in yuv)
        rgb = np.ascontiguousarray(rgb[:, ::-1])
    return yuv, rgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaynak", default="imx500-isp",
                    help="'imx500-isp' (donanım ISP + ölçekleyici, varsayılan), 'imx500' (CPU'da renk) ya da video dosyası")
    ap.add_argument("--uv-duz", action="store_true", help="imx500-isp: U, V düzeltmesini kapat (renkler ters çıkarsa)")
    ap.add_argument("--ccm-ozgun", action="store_true", help="IMX219'un renk matrisini olduğu gibi kullan (eski)")
    ap.add_argument("--wb-kapali", action="store_true", help="imx500-isp: yazılım beyaz dengesini kapat")
    ap.add_argument("--dcc", default="1920x1080", choices=("1920x1080", "1640x1232"), help="imx500-isp: ödünç DCC")
    ap.add_argument("--onnx", default=str(MODEL_ONNX))
    ap.add_argument("--artifacts", default=str(MODEL_ARTIFACTS))
    ap.add_argument("--profil", action="store_true", help="her raporda kare işleminin parça parça sürelerini yaz")
    ap.add_argument("--senkron", action=argparse.BooleanOptionalAction, default=True,
                    help="ekranda modelin işlediği kare gösterilir (varsayılan): noktalar elin tam üstünde, ekran ~işlenen "
                         "FPS'te ve ~0,2 s gecikmeli. --no-senkron: kameranın en son karesi, son sonuçlarla (daha akıcı, "
                         "noktalar hızlı harekette elin biraz gerisinde)")
    ap.add_argument("--oto-poz", default="yazilim", choices=("yazilim", "2a"),
                    help="otomatik pozlama: yazilim (varsayılan; titremesiz, üst sınır --poz-ust) ya da 2a (TI 2A + kazanç çevirici; titreyebilir)")
    ap.add_argument("--poz-ust", type=int, default=2615,
                    help="yazılım pozlamasının en uzun pozlaması (satır, ~12,6 us/satır; 800 ~ 10 ms, 2615 ~ 33 ms en fazla). "
                         "Kısa: hareketli el keskin ama loşta karanlık/gürültülü; uzun: aydınlık ama bulanık")
    ap.add_argument("--renk", default="rgb", choices=("uv", "rgb"),
                    help="model girişi: rgb (varsayılan; RGB'de gri dünya beyaz dengesi, canlı denemede daha doğru, A53'e ~9 ms/kare) ya da uv (ISP NV12 doğrudan, U/V kaydırması; ~0,7 FPS daha hızlı ama daha az doğru)")
    ap.add_argument("--kazanc-ozgun", action="store_true",
                    help="2A'nın IMX219 kazanç kodunu IMX500'e çevirme (eski davranış: loş ışıkta karanlık görüntü)")
    ap.add_argument("--cpu", action="store_true", help="modelleri C7x yerine A53'te float çalıştır")
    ap.add_argument("--iskelet-her", type=int, default=2, metavar="K",
                    help="iskelet modeli K karede bir (2: seyrek iskelet, varsayılan; aradaki karede iskelet bir öncekinin aynısı, avuç bulucu boş C7x_2'de). 1: eski davranış, her karede iskelet")
    ap.add_argument("--el-bulucu", default="iskelet_takip_avuc", choices=tanima.EL_BULUCULAR,
                    help="el kırpması: iskelet_takip_avuc (varsayılan; önce önceki karenin el noktaları, el kaybolunca "
                         "iskelet), iskelet (yalnız iskelet) ya da avuc (avuç bulucu + takip; zaman modeli bununla "
                         "eğitildi, ama 8 bit avuç modeli Edge AI 11.0 kartında ilk karede takılıyor: docs/SORUNLAR.md)")
    ap.add_argument("--takipsiz", action="store_true", help="yalnız avuç bulucu (takip ve iskelet yedeği yok; zaman modeli takipli yolla eğitildi)")
    ap.add_argument("--yok-kayma", type=float, default=1.0,
                    help="'isaret_yok' logit'inden çıkarılır: büyüdükçe kelimeler daha az kaçırılır, yanlış alarm artar")
    ap.add_argument("--esik", type=float, default=0.6, help="kelime yazmak için en düşük olasılık")
    ap.add_argument("--el-esik", type=float, default=0.25, help="pencerede elin görünmesi gereken kare oranı")
    ap.add_argument("--karar-her", type=int, default=2,
                    help="zaman modeli ve karar kaç karede bir (2: saniyede ~7 karar; kare süresinden ~4 ms düşer)")
    ap.add_argument("--yumusat", type=int, default=3, help="ortalaması alınan son tahmin sayısı")
    ap.add_argument("--dondur", type=int, default=0, choices=(0, 90, 180, 270), help="görüntüyü döndür (derece)")
    ap.add_argument("--ayna", action="store_true", help="görüntüyü yatay çevir")
    ap.add_argument("--el-yaz", type=int, default=15, metavar="K",
                    help="el modelinin (C7x) 21 noktasını her K işlenen karede bir terminale yaz (15 = saniyede bir); 0 = yazma")
    ap.add_argument("--kamera-fps", type=float, default=40.0,
                    help="imx500-isp: kamera iş parçacığının işleyeceği en yüksek kare hızı (sensör 30 FPS verir). Düşürmek "
                         "A53'te CPU boşaltır ama modele seçilen karelerin aralığı daha düzensiz olur")
    ap.add_argument("--bilek-esik", type=float, default=None,
                    help="DENEY: el modelinin çalışması için iskelet bileğinin en düşük güveni (varsayılan "
                         f"{ortak.EL_ESIK}); düşürmek yüze yakın ellerde kutuyu daha sık çıkarır")
    ap.add_argument("--el-var-esik", type=float, default=None,
                    help=f"DENEY: el modelinin 'el var' skorunun eşiği (varsayılan {ortak.EL_VAR_ESIK})")
    ap.add_argument("--kaydet", type=int, default=0, metavar="K",
                    help="DENEY: her K işlenen karede bir, iskelet modelinin girişini ve C7x çıktısını canli_kayit/ "
                         "klasörüne yaz (deneyler/poz_karsilastir.py: float modelle karşılaştırma). Yüz içerir, repoya konmaz")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--video-kaydet", action="store_true",
                    help="tanımaya giren kareleri (çizimsiz) canli_kayit/<zaman>/goruntu.avi'ye, tahminleri tahmin.csv'ye "
                         "yaz (veri seti için; yerelde kalır, yüz içerir, paylaşma)")
    ap.add_argument("--istatistiksiz", action="store_true",
                    help="sayfadaki TI istatistik panelini kapat (yardımcı süreç A53'ün tek çekirdeğinin ~%%0,2'si)")
    ap.add_argument("--sure", type=float, default=0, help="saniye; 0 = Ctrl+C'ye kadar")
    a = ap.parse_args()
    if a.bilek_esik is not None:
        ortak.EL_ESIK = a.bilek_esik            # ortak.el_kutulari modül değişkenini okur
    if a.el_var_esik is not None:
        ortak.EL_VAR_ESIK = a.el_var_esik       # ortak.el_ozelligi ve çizim aynı değişkeni okur
    if a.bilek_esik is not None or a.el_var_esik is not None:
        print(f"DENEY: bilek eşiği {ortak.EL_ESIK}, el var eşiği {ortak.EL_VAR_ESIK} (eğitimdekinden farklı: "
              "doğruluğu ayrıca doğrula)", flush=True)
    kayit_klasoru = KOK / "canli_kayit"
    if a.kaydet:
        kayit_klasoru.mkdir(exist_ok=True)
        os.chmod(kayit_klasoru, 0o777)               # sudo ile çalışsa da kullanıcı dosyaları okuyup silebilsin
        print(f"DENEY: her {a.kaydet}. karede iskelet girişi {kayit_klasoru} klasörüne yazılacak", flush=True)
    t = time.perf_counter()
    tanici = tanima.Tanici(a.onnx, None if a.cpu else a.artifacts, yok_kayma=a.yok_kayma, el_bulucu=a.el_bulucu, takip=not a.takipsiz, iskelet_her=a.iskelet_her)
    print(f"Modeller yüklendi ({'A53 float' if a.cpu else 'C7x TIDL'}), {time.perf_counter() - t:.1f} s", flush=True)

    if a.kaynak == "imx500-isp":
        try:
            kaynak = kamera.kaynak_ac(a.kaynak, cikis=ortak.poz_boyutu(kamera.Imx500IspKamera.W, kamera.Imx500IspKamera.H),
                                       uv_ters=not a.uv_duz, beyaz_dengesi=not a.wb_kapali, dcc=a.dcc,
                                       birim_ccm=not a.ccm_ozgun, en_fazla_fps=a.kamera_fps,
                                       kazanc_cevir=not a.kazanc_ozgun, oto_poz=a.oto_poz, poz_ust=a.poz_ust,
                                       renk=a.renk)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            print(f"UYARI: donanım kamera hattı açılamadı ({e}); CPU'da renk işleyen yola geçiliyor", flush=True)
            kaynak = kamera.kaynak_ac("imx500")
    else:
        kaynak = kamera.kaynak_ac(a.kaynak)
    poz_hazir = getattr(kaynak, "poz_hazir", False)
    adres = os.environ.get("BIND", "127.0.0.1")
    yayin = Yayin(adres, a.port)
    yayin.senkron = a.senkron
    yayin.baslat(kaynak, lambda rgb: dondur((rgb[..., 0],), rgb, a.dondur, a.ayna)[1])
    ti = None if a.istatistiksiz else ti_istatistik.TiIstatistik()
    kayitci = None
    if a.video_kaydet:
        kayitci = KayitYazici(KOK / "canli_kayit" / time.strftime("%Y%m%d_%H%M%S"), ortak.HEDEF_FPS)
        print(f"KAYIT: {kayitci.klasor} (goruntu.avi + tahmin.csv)", flush=True)

    def istatistik():
        # tarayıcı isteyince (saniyede bir) HTTP iş parçacığında hesaplanır; tanıma döngüsüne dokunmaz
        _, _, _, _, fps_, ms_, _ = yayin.sonuc
        u = {"fps": fps_, "kare_ms": ms_, "hedef_fps": ortak.HEDEF_FPS,
             "kamera_fps": getattr(kaynak, "olculen_fps", 0) or None}
        sr = tanici.sureler[-30:]                 # son ~2 s
        if sr:
            s_ = np.array(sr)
            u["iskelet_ms"], u["el_ms"] = float(s_[:, 0].mean()), float(s_[:, 1].mean())
        return {"uygulama": u, "ti": ti.son() if ti else {}}

    yayin.istatistik_fn = istatistik
    print(f"Kaynak: {kaynak.ad}; ölçekleme: {'kamera hattında (VPAC MSC)' if poz_hazir else 'A53 (cv2)'}; "
          f"görüntü: http://{adres}:{a.port}", flush=True)
    if adres == "127.0.0.1":
        print("  (tarayıcıdan bakmak için BIND=<kartın IP'si> ver; sayfa şifresizdir, güvendiğin ağda aç)", flush=True)

    aralik = 1.0 / ortak.HEDEF_FPS
    # karar karar_her karede bir: ortalama aynı süreyi (yumusat kare) kapsasın
    gecmis = deque(maxlen=max(1, round(a.yumusat / a.karar_her)))
    son_sayac, sonraki = 0, time.perf_counter()
    karar, onceki_karar, p, el_orani, noktalar, fps = None, None, None, 0.0, None, 0.0
    onceki_ekran = None
    islenen, t_bas, t_rapor, kare_ms = 0, time.perf_counter(), time.perf_counter(), deque(maxlen=30)
    try:
        while not a.sure or time.perf_counter() - t_bas < a.sure:
            sayac, yuv, rgb = kaynak.son()
            simdi = time.perf_counter()
            if yuv is None or sayac == son_sayac:
                if getattr(kaynak, "bitti", False):
                    break
                time.sleep(0.003)
                continue
            son_sayac = sayac
            if simdi < sonraki:       # bu kare tanımaya girmez (ekran ayrı iş parçacığında kameradan beslenir)
                continue
            # kareler eğitimdeki gibi 15 FPS'te seçilir; geride kalınırsa beklenmez
            sonraki = max(sonraki + aralik, simdi - aralik)
            if rgb is None and (a.senkron or a.dondur or a.ayna):
                rgb = kaynak.rgb_cevir(yuv)              # ISP kaynağı RGB üretmez; yalnız gerektiğinde
            yuv, rgb = dondur(yuv, rgb, a.dondur, a.ayna)

            t1 = time.perf_counter()
            pr = tanici._profil
            if poz_hazir:
                # kamera hattı (MSC) çıkışı zaten uzun kenarı 512 olan görüntü: 640x640 gri tuvale sol üste yerleştir
                y_, u_, v_ = yuv
                Y, UV = ortak.poz_tuvali(y_, np.stack([u_, v_], axis=-1))
                olcek, akis_olcek = y_.shape[1] / kaynak.W, 1.0
            else:
                # kamera dışı kaynaklar (CPU demosaik, video): cv2 ile uzun kenar 512'ye küçült (MSC'nin yaklaşığı)
                gh, gw = rgb.shape[:2]
                pw, ph = ortak.poz_boyutu(gw, gh)
                kucuk = cv2.resize(rgb, (pw, ph), interpolation=cv2.INTER_AREA)
                y_, u_, v_ = kamera.i420_duzlemler(cv2.cvtColor(kucuk, cv2.COLOR_RGB2YUV_I420), pw, ph)
                Y, UV = ortak.poz_tuvali(y_, np.stack([u_, v_], axis=-1))
                olcek, akis_olcek = pw / gw, pw / gw
            g = (Y, UV, olcek)
            pr("döngü: giriş tuvali (poz_tuvali)", t1)
            t2 = time.perf_counter()
            tanici.kare(*g)
            pr("döngü: tanici.kare (iskelet || el)", t2)
            t2 = time.perf_counter()
            if a.kaydet and islenen % a.kaydet == 0 and tanici.bekleyen is not None:
                tid = tanici.bekleyen[2]                 # C7x'in bu kare için bulduğu 11 nokta (640'lık giriş, güven 0..1)
                np.savez(kayit_klasoru / f"k{islenen:06d}.npz", Y=Y, UV=UV, tidl=np.full((11, 3), np.nan, np.float32)
                         if tid is None else tid.astype(np.float32))
            noktalar = None
            if tanici.eller and tanici.bekleyen is not None and tanici.bekleyen[2] is not None:
                noktalar = tanici.bekleyen[2].copy()
                noktalar[:, :2] /= akis_olcek            # 640'lık girişten ekrandaki kareye
            eller_ciz = None
            if tanici.eller and tanici.son_eller:
                # son_eller: el modelinin (C7x_1) en son bitirdiği kare (ardışık düzende iskeletten bir kare geride)
                eller_ciz = []
                for el in tanici.son_eller:
                    if el is None:
                        eller_ciz.append(None)
                        continue
                    kutu, n, var = el
                    cx, cy, kenar, aci = kutu
                    tq = np.round(aci / np.deg2rad(ortak.EL_DONUS)) * np.deg2rad(ortak.EL_DONUS) if ortak.EL_DONUS else 0.0
                    c, sn = np.cos(tq), np.sin(tq)
                    yar = kenar / 2
                    koseler = np.array([[-yar, -yar], [yar, -yar], [yar, yar], [-yar, yar]]) @ np.array([[c, sn], [-sn, c]])
                    n_giris = ortak.el_noktalari_giriste(kutu, n) if var >= ortak.EL_VAR_ESIK else None
                    eller_ciz.append({"kutu": (koseler + [cx, cy]) / akis_olcek, "var": var, "ham": n,
                                      "n": None if n_giris is None else n_giris / akis_olcek, "merkez": (cx, cy, kenar)})
                if a.el_yaz and islenen % a.el_yaz == 0:
                    for i, el in enumerate(eller_ciz):
                        if el is not None and el["n"] is not None:
                            nk = " ".join(f"{x:.0f},{y:.0f}" for x, y in el["n"])
                            print(f"[{time.strftime('%H:%M:%S')}] EL {EL_AD[i]} var={el['var']:.2f} "
                                  f"kutu=({el['merkez'][0]:.0f},{el['merkez'][1]:.0f},{el['merkez'][2]:.0f}) "
                                  f"21 nokta (x,y piksel): {nk}", flush=True)
            kirp(tanici)
            pr("döngü: çizim verisi", t2)
            t2 = time.perf_counter()

            if len(tanici.el_ozellikleri) >= N and islenen % a.karar_her == 0:
                gecmis.append(tanici.son_pencere())
                p = np.mean(gecmis, axis=0)
                el = np.stack(tanici.el_ozellikleri[-N:])
                el_orani = float(((el[:, EL_OZ - 1] > 0) | (el[:, -1] > 0)).mean())
                karar = KELIMELER[int(p.argmax())] if p.max() >= a.esik and el_orani >= a.el_esik else None
                if karar == DIGER:                       # "başka işaret / işaret yok" sınıfı: kelime yazılmaz
                    karar = None
            pr("döngü: zaman modeli + karar", t2)
            kare_ms.append((time.perf_counter() - t1) * 1000)
            if yayin.klip.acik:
                if rgb is None:
                    rgb = kaynak.rgb_cevir(yuv)
                yayin.klip.kare(rgb, karar, p)
            if kayitci:
                if rgb is None:
                    rgb = kaynak.rgb_cevir(yuv)
                kayitci.yaz(rgb, islenen, karar, p, el_orani)
            islenen += 1

            if karar != onceki_karar:
                if karar:
                    print(f"[{time.strftime('%H:%M:%S')}] {karar.upper()} ({p.max():.2f})", flush=True)
                onceki_karar = karar
            fps = islenen / max(time.perf_counter() - t_bas, 1e-6)
            yayin.sonuc = (noktalar, karar, None if p is None else p.copy(), el_orani, fps, float(np.mean(kare_ms)),
                           eller_ciz)
            if a.senkron:
                # eller (son_eller) bir önceki karenin: o kareyi, o karenin iskeletiyle ve bu ellerle göster
                if onceki_ekran is not None:
                    yayin.senkron_koy(onceki_ekran[0], (onceki_ekran[1],) + yayin.sonuc[1:])
                onceki_ekran = (rgb, noktalar)

            if time.perf_counter() - t_rapor > 3:
                t_rapor = time.perf_counter()
                s = np.array(tanici.sureler)
                kam = getattr(kaynak, "olculen_fps", 0)
                print(f"  {fps:.1f} işlenen FPS (hedef {ortak.HEDEF_FPS:g}){f', kamera {kam:.1f} FPS' if kam else ''}; "
                      f"kare {np.mean(kare_ms):.0f} ms (iskelet {s[:, 0].mean():.0f}, el {s[:, 1].mean():.0f}, elin A53 payı {s[:, 3].mean():.1f})",
                      flush=True)
                if getattr(kaynak, "kazanc_kodu", None):
                    print(f"  [kamera] {kaynak.kazanc_kodu[0]} -> IMX500 kazanç kodu {kaynak.kazanc_kodu[1]}", flush=True)
                if tanici.el_bulucu == "iskelet_takip_avuc" and tanici.avuc_sayac[1]:
                    c_, t_ = tanici.avuc_sayac
                    print(f"  [avuç] yalnız kayıpta: {c_}/{t_} karede çalıştı (%{100 * c_ / t_:.0f})", flush=True)
                if tanici.el_bulucu == "avuc":
                    import el_bulucu as eb
                    print(f"  [avuç] son karede eşiği geçen aday {eb.TANI['aday']}, en yüksek skor {eb.TANI['en_yuksek']:.3f} "
                          f"(eşik {eb.AVUC_ESIK})", flush=True)
                if a.profil and tanici.profil:
                    print("  [profil] kare başına ortalama ms (sayı):", flush=True)
                    for ad, (top, n) in sorted(tanici.profil.items()):
                        print(f"      {ad:44s} {top / n:6.1f} ms  ({n})", flush=True)
                    tanici.profil.clear()
                if fps < 0.9 * ortak.HEDEF_FPS:
                    print("  UYARI: hedef FPS'in altında; pencere 2,1 s'den uzun sürer, doğruluk düşebilir", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        kaynak.kapat()
        if ti:
            ti.kapat()
        if kayitci:
            kayitci.kapat()
            print(f"KAYIT bitti: {kayitci.yazilan} kare yazıldı, {kayitci.dusen} kare atlandı ({kayitci.klasor})", flush=True)
        yayin.sunucu.shutdown()
        print(f"{islenen} kare işlendi", flush=True)


if __name__ == "__main__":
    main()
