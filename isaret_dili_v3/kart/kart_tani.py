# kart_tani.py — kartta (T3 Gemstone O1, AM67A) işaret tanıma, ölçüm ve sonuc.json (v3: Türk İşaret Dili,
# 19 kelime + "işaret yok").
#   Çözme       PyAV, A53, ayrı iş parçacığında (işlemeyle aynı anda; eğitimdeki çözücüyle aynı kareler, 15 FPS)
#   Ölçekleme   Görüntünün uzun kenarı 512 olur, 640x640 gri tuvale yaslanır (iskelet modelinin girişi).
#               512x512 videolarda (AUTSL) ölçekleme yok, yalnız kopyalama. Büyük videolar VPAC MSC'de
#               (GStreamer tiovxmultiscaler) küçültülür; eğitimde bu donanımın taklidi kullanıldı.
#   Modeller    C7x_2: renk dönüşümü + iskelet modeli; C7x_1: el kırpması + renk dönüşümü + el modeli (iki el) ve
#               zaman modeli. A53 yalnızca el kırpmasının ağırlık matrislerini kurar (v2'de kırpma A53'teydi).
#               Ardışık düzen: kare t'nin iskeleti C7x_2'de hesaplanırken kare t-1'in elleri C7x_1'de işlenir.
# Kullanım:
#   python3 kart/kart_tani.py video.mp4                          tek video
#   python3 kart/kart_tani.py test-seti --sonuc cikti/sonuc.json  klasördeki videolar: doğruluk, FPS, gecikme
#   --arm              ölçeklemeyi VPAC yerine A53'te yap (numpy taklidi; karşılaştırma için)
#   --cpu              modelleri C7x yerine A53'te float çalıştır (hızlandırıcının kazancını ölçmek için)
#   --vpac-kontrol N   ilk N karede VPAC çıktısını eğitimdeki taklitle karşılaştır (varsayılan 8; 0 = kapalı)
#   --a53-kirpma       el kırpmasını v2'deki gibi A53'te yap (onnx/el_kirpik.onnx): model içi kırpmanın kazandırdığı
#                      FPS'i aynı kartta ölçmek için. Doğruluk için değil (zaman modeli model içi kırpmayla eğitildi).
# VPAC kullanılamazsa (GStreamer ya da TI eklentisi yoksa) uyarı verip A53'e geçer; sonuc.json'a yazılır.

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import argparse
import csv
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

# Proje kökü (isaret_dili_v3/; yarışma paketinde takım klasörü): modeller onnx/ + artifacts_16/ ya da model/
KOK = Path(__file__).resolve().parents[1]
import ortak    # noqa: E402
import tanima   # noqa: E402
from ortak import ICERIK, ISARET_YOK, KELIMELER  # noqa: E402

# Modeller: bu klasörde (repo düzeni: onnx/, artifacts_16/) ya da yarışma paketinde ../model/ (onnx/, artifacts/)
MODEL_ONNX = KOK / "onnx" if (KOK / "onnx").is_dir() else KOK / "model" / "onnx"
MODEL_ARTIFACTS = KOK / "artifacts_16" if (KOK / "artifacts_16").is_dir() else KOK / "model" / "artifacts"


# =====================================================================================
# Ölçekleyiciler: tam kare (Y, U, V düzlemleri) -> (Y [640,640], UV [320,320,2], ölçek)
# =====================================================================================

def tuvale(y, u, v):
    """Ölçeklenmesi gerekmeyen kare (uzun kenarı 512): yalnızca 640x640 tuvale kopyalanır (A53, ~0,5 ms)."""
    h, w = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
    Y = np.full((ortak.POZ, ortak.POZ), ortak.POZ_DOLGU_Y, np.uint8)
    UV = np.full((ortak.POZ // 2, ortak.POZ // 2, 2), ortak.POZ_DOLGU_UV, np.uint8)
    Y[:h, :w] = y[:h, :w]
    UV[:h // 2, :w // 2, 0] = u[:h // 2, :w // 2]
    UV[:h // 2, :w // 2, 1] = v[:h // 2, :w // 2]
    return Y, UV, 1.0


def olcek_gerekli(yuv):
    gh, gw = yuv[0].shape
    return ortak.poz_boyutu(gw, gh) != (gw // 2 * 2, gh // 2 * 2)


class ArmOlcekleyici:
    """A53'te numpy: eğitimde kullanılan MSC taklidi (ölçekleme gerekmiyorsa yalnız kopyalama)."""
    ad = "A53 (numpy)"

    def __call__(self, yuv):
        return tanima.kartin_girdileri(yuv) if olcek_gerekli(yuv) else tuvale(*yuv)

    def kapat(self):
        pass


class VpacOlcekleyici:
    """appsrc (NV12 tam kare) -> tiovxmultiscaler (VPAC MSC) -> appsink: tam kare -> uzun kenar 512.
    MSC 4 kattan fazla küçültemez: gerekirse ikinci bir tiovxmultiscaler ara boyuttan devam eder (TI'ın kuralı,
    ortak.msc_asamalari; eğitimdeki taklit de aynı aşamaları kullanır). MSC büyütemez: uzun kenarı 512'den küçük
    kareler A53'te ölçeklenir; tam 512 olanlar ölçeklenmez (kopyalama)."""
    ad = "VPAC (tiovxmultiscaler)"

    def __init__(self, eleman="tiovxmultiscaler"):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        Gst.init(None)
        if Gst.ElementFactory.find(eleman) is None:
            raise RuntimeError(f"GStreamer'da {eleman} yok")
        self.Gst, self.GstVideo, self.eleman = Gst, GstVideo, eleman
        self.borular = {}
        self.sayac = 0
        self.arm_kare = 0        # VPAC'ın işleyemediği (512'den küçük) karelerin sayısı
        self.vpac_kare = 0

    def _zincir(self, asamalar, cikis):
        s = ""
        for i, (w, h) in enumerate(asamalar):
            if i:
                s += f"{self.eleman} ! "
            s += f"video/x-raw,format=NV12,width={w},height={h} ! "
        return s + f"appsink name={cikis} sync=false max-buffers=8 emit-signals=false"

    def _kur(self, gw, gh):
        pw, ph = ortak.poz_boyutu(gw, gh)
        caps = f"video/x-raw,format=NV12,width={gw},height={gh},framerate=30/1"
        metin = (f'appsrc name=giris format=time is-live=false caps="{caps}" ! {self.eleman} name=msc '
                 f"msc.src_0 ! {self._zincir(ortak.msc_asamalari(gw, gh, pw, ph), 'poz')}")
        boru = self.Gst.parse_launch(metin)
        boru.set_state(self.Gst.State.PLAYING)
        return dict(boru=boru, giris=boru.get_by_name("giris"), poz=boru.get_by_name("poz"),
                    olcek=pw / gw, poz_boyut=(pw, ph))

    def _nv12(self, ornek):
        """appsink örneğinden Y [h,w] ve UV [h/2,w/2,2]; satır adımı (stride) VideoMeta'dan."""
        Gst, GstVideo = self.Gst, self.GstVideo
        tampon = ornek.get_buffer()
        try:
            bilgi = GstVideo.VideoInfo.new_from_caps(ornek.get_caps())
        except AttributeError:                      # eski GStreamer
            bilgi = GstVideo.VideoInfo()
            bilgi.from_caps(ornek.get_caps())
        w, h = bilgi.width, bilgi.height
        meta = GstVideo.buffer_get_video_meta(tampon)
        kaynak = meta if meta is not None else bilgi
        ofs, adim = list(kaynak.offset)[:2], list(kaynak.stride)[:2]
        ok, harita = tampon.map(Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("tampon okunamadı")
        try:
            veri = np.frombuffer(harita.data, np.uint8)
            y = np.lib.stride_tricks.as_strided(veri[ofs[0]:], (h, w), (adim[0], 1)).copy()
            uv = np.lib.stride_tricks.as_strided(veri[ofs[1]:], (h // 2, w // 2, 2), (adim[1], 2, 1)).copy()
        finally:
            tampon.unmap(harita)
        return y, uv

    def __call__(self, yuv):
        y, u, v = yuv
        gh, gw = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
        if not olcek_gerekli(yuv):
            return tuvale(*yuv)
        if max(gw, gh) < ICERIK:                    # MSC büyütemez: A53
            self.arm_kare += 1
            return tanima.kartin_girdileri(yuv)
        if (gw, gh) not in self.borular:
            self.borular[(gw, gh)] = self._kur(gw, gh)
        b = self.borular[(gw, gh)]
        adim = (gw + 3) // 4 * 4                     # GStreamer'ın NV12 için varsayılan satır adımı
        nv12 = np.zeros(adim * gh * 3 // 2, np.uint8)
        nv12[:adim * gh].reshape(gh, adim)[:, :gw] = y[:gh, :gw]
        uv = nv12[adim * gh:].reshape(gh // 2, adim)[:, :gw].reshape(gh // 2, gw // 2, 2)
        uv[..., 0] = u[:gh // 2, :gw // 2]
        uv[..., 1] = v[:gh // 2, :gw // 2]
        tampon = self.Gst.Buffer.new_wrapped(nv12.tobytes())
        tampon.pts = self.sayac * (self.Gst.SECOND // 30)
        tampon.duration = self.Gst.SECOND // 30
        self.sayac += 1
        if b["giris"].emit("push-buffer", tampon) != self.Gst.FlowReturn.OK:
            raise RuntimeError("VPAC'a kare gönderilemedi")
        ornek = b["poz"].emit("try-pull-sample", 10 * self.Gst.SECOND)
        if ornek is None:
            hata = b["boru"].get_bus().timed_pop_filtered(0, self.Gst.MessageType.ERROR)
            raise RuntimeError(f"VPAC çıkışı alınamadı: {hata.parse_error()[0].message if hata else 'zaman aşımı'}")
        py, puv = self._nv12(ornek)
        Y, UV = ortak.poz_tuvali(py, puv)
        self.vpac_kare += 1
        return Y, UV, b["olcek"]

    def kapat(self):
        for b in self.borular.values():
            b["giris"].emit("end-of-stream")
            b["boru"].set_state(self.Gst.State.NULL)
        self.borular = {}


# =====================================================================================
# Çözme: ayrı iş parçacığında (A53'ün bir çekirdeği), kareler kuyrukla gelir
# =====================================================================================

class Cozucu:
    """Videoları sırayla çözer; her video için kareler kuyruğa, sonunda None. Çözme süresi ölçülür."""

    def __init__(self, videolar, tampon=16):
        self.kuyruk = queue.Queue(tampon)
        self.cozme_ms = []                          # her videonun kare başına çözme süresi
        self.is_ = threading.Thread(target=self._calis, args=(videolar,), daemon=True)
        self.is_.start()

    def _calis(self, videolar):
        for _, yol in videolar:
            t0, n, bekleme = time.perf_counter(), 0, 0.0
            try:
                for yuv in ortak.yuv_akisi(yol):
                    t1 = time.perf_counter()
                    self.kuyruk.put(yuv)
                    bekleme += time.perf_counter() - t1    # kuyruk doluysa bekleme çözme sayılmaz
                    n += 1
            except Exception as e:                  # noqa: BLE001  bozuk dosya: yanlış sayılır
                print(f"{yol}: okunamadı ({e})", flush=True)
            if n:
                self.cozme_ms.append((time.perf_counter() - t0 - bekleme) * 1000 / n)
            self.kuyruk.put(None)

    def kareler(self):
        while True:
            yuv = self.kuyruk.get()
            if yuv is None:
                return
            yield yuv


# =====================================================================================
# Ölçüm
# =====================================================================================

def fark(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return float(d.mean()), int(d.max()), float((d == 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("girdi", help="video dosyası ya da klasör (<kelime>/<video> ya da goruntuler/<kelime>/<video>)")
    ap.add_argument("--sonuc", default=None, help="sonuc.json yolu (yarışmanın biçimi)")
    ap.add_argument("--onnx", default=str(MODEL_ONNX))
    ap.add_argument("--artifacts", default=str(MODEL_ARTIFACTS))
    ap.add_argument("--arm", action="store_true", help="ölçeklemeyi VPAC yerine A53'te yap")
    ap.add_argument("--cpu", action="store_true", help="modelleri C7x yerine A53'te float çalıştır")
    ap.add_argument("--vpac-kontrol", type=int, default=8)
    ap.add_argument("--el", default=None, help="el modelinin başka bir derleme klasörü (ör. artifacts_deneme/el_8bit)")
    ap.add_argument("--a53-kirpma", action="store_true", help="el kırpması A53'te (v2), hız karşılaştırması için")
    ap.add_argument("--iskelet-her", type=int, default=2, metavar="K",
                    help="iskelet modeli K karede bir (2: seyrek iskelet, varsayılan; aradaki karede iskelet bir öncekinin aynısı, avuç bulucu boş C7x_2'de). 1: eski davranış, her karede iskelet")
    ap.add_argument("--el-bulucu", default="iskelet_takip", choices=tanima.EL_BULUCULAR,
                    help="el kırpması: iskelet_takip (varsayılan: önce önceki karenin el noktaları, el kaybolunca "
                         "iskelet), iskelet (yalnız iskelet) ya da avuc (avuç bulucu + takip; zaman modeli bununla "
                         "eğitildi, ama 8 bit avuç modeli Edge AI 11.0 kartında ilk karede takılıyor: docs/SORUNLAR.md)")
    ap.add_argument("--takipsiz", action="store_true", help="yalnız avuç bulucu (takip ve iskelet yedeği yok; zaman modeli takipli yolla eğitildi)")
    ap.add_argument("--yok-kayma", type=float, default=1.0,
                    help="'işaret yok' logit'inden çıkarılır; ör. 1: kelimeler daha az kaçırılır, yanlış alarm artar")
    ap.add_argument("--orneklem", type=int, default=0,
                    help="her kelime klasöründen yalnız ilk K video (hızlı deneme; 0: hepsi)")
    ap.add_argument("--kareler", default=None,
                    help="her karenin iskeleti, el kutuları ve noktaları, kare süresi ve anlık olasılıkları bu JSON "
                         "dosyasına yazılır (ciz_video.py bununla videoların üstüne çizer)")
    a = ap.parse_args()

    girdi = Path(a.girdi)
    if not girdi.exists():
        raise SystemExit(f"{girdi} bulunamadı (klasör ya da video yolu doğru mu? ls ile bakın)")
    videolar = ortak.videolari_listele(girdi) if girdi.is_dir() else [(None, girdi)]
    if a.orneklem > 0:
        sayac = {}
        secilen = []
        for k, y in videolar:
            sayac[k] = sayac.get(k, 0) + 1
            if k is None or sayac[k] <= a.orneklem:
                secilen.append((k, y))
        videolar = secilen
    if not videolar:
        raise SystemExit(f"{girdi}: video bulunamadı")
    if ortak.av is None:
        raise SystemExit("PyAV bu Python'da yok. Kod sudo ile çalıştığı için root'a kurun: sudo pip3 install av==13.1.0")

    if a.a53_kirpma and not (Path(a.onnx) / "el_kirpik.onnx").exists():
        raise SystemExit(f"--a53-kirpma için {a.onnx}/el_kirpik.onnx gerekli (repodaki isaret_dili_v3 klasöründe var)")
    notlar = []
    t = time.perf_counter()
    if a.el:
        print(f"El modeli: {a.el}", flush=True)
    tanici = tanima.Tanici(a.onnx, None if a.cpu else a.artifacts, kirpma="a53" if a.a53_kirpma else "model",
                           el_artifacts=a.el,
                           yok_kayma=a.yok_kayma, el_bulucu=a.el_bulucu, takip=not a.takipsiz, iskelet_her=a.iskelet_her)
    kirpma_adi = "A53 (v2, numpy)" if a.a53_kirpma else "el modelinin içinde (C7x_1)"
    yukleme_s = time.perf_counter() - t
    olcekleyici = ArmOlcekleyici()
    if not a.arm:
        try:
            olcekleyici = VpacOlcekleyici()
        except Exception as e:                      # noqa: BLE001
            notlar.append(f"VPAC kullanılamadı, ölçekleme A53'te: {e}")
            print("UYARI:", notlar[-1], flush=True)
    print(f"Modeller (iskelet + el + zaman modeli): {'A53 (float)' if a.cpu else 'C7x (TIDL)'}; ölçekleme: "
          f"{olcekleyici.ad}; el kırpması: {kirpma_adi}; yükleme {yukleme_s:.1f} s; {len(videolar)} video; "
          f"{ortak.HEDEF_FPS:g} FPS işlenir", flush=True)

    kontrol, kontrol_kalan = [], a.vpac_kontrol if isinstance(olcekleyici, VpacOlcekleyici) else 0
    kayit, olcek_ms, zaman_ms, kare_ms = [], [], [], []
    islenen, t_basla = 0, time.perf_counter()
    cozucu = Cozucu(videolar)
    kare_kaydi, ek_s = [], 0.0                      # --kareler; ek_s: anlık olasılıkların süresi (FPS'e katılmaz)
    el_var = []                                     # her işlenen karede iki elin "el var" bayrağı (el bulma oranı)

    def el_topla():
        if tanici.eller and tanici.el_ozellikleri:
            o = np.stack(tanici.el_ozellikleri)
            el_var.append(o[:, [ortak.EL_OZ - 1, 2 * ortak.EL_OZ - 1]] > 0)

    for kelime, yol in videolar:
        el_topla()
        tanici.sifirla()
        n_kare = 0
        ciz_v, ms_v, p_v, boyut = [], [], {}, None
        for yuv in cozucu.kareler():
            onceki = tanici.son_iskelet
            t1 = time.perf_counter()
            try:
                g = olcekleyici(yuv)
            except Exception as e:                  # noqa: BLE001  VPAC hatası: değerlendirme yarıda kalmasın
                notlar.append(f"VPAC hatası, ölçeklemeye A53'te devam edildi: {e}")
                print("UYARI:", notlar[-1], flush=True)
                olcekleyici.kapat()
                olcekleyici, kontrol_kalan = ArmOlcekleyici(), 0
                g = olcekleyici(yuv)
            t2 = time.perf_counter()
            tanici.kare(*g)
            t3 = time.perf_counter()
            olcek_ms.append((t2 - t1) * 1000)
            kare_ms.append((t3 - t1) * 1000)
            n_kare += 1
            if a.kareler:
                boyut = (int(yuv[0].shape[1]), int(yuv[0].shape[0]))
                ms_v.append(round((t3 - t1) * 1000, 1))
                if n_kare > 1:                      # önceki karenin elleri şimdi bitti
                    ciz_v.append(tanima.cizim_verisi(onceki, tanici.son_eller))
                if n_kare % 3 == 0 and len(tanici.el_ozellikleri if tanici.eller else tanici.iskeletler):
                    pp = tanici.son_pencere()
                    p_v[len(ciz_v) - 1] = [[KELIMELER[int(i)], round(float(pp[i]), 3)] for i in np.argsort(-pp)[:3]]
                ek_s += time.perf_counter() - t3
            if kontrol_kalan > 0 and olcek_gerekli(yuv) and getattr(olcekleyici, "vpac_kare", 0):
                kontrol_kalan -= 1
                e = tanima.kartin_girdileri(yuv)
                kontrol.append([fark(x, y) for x, y in zip(g[:2], e[:2])])
        if n_kare == 0:                             # okunamayan video: tahmin yok, yanlış sayılır
            kayit.append({"video": f"{kelime}/{yol.name}" if kelime else yol.name, "gercek": kelime or "",
                          "tahmin": "okunamadi", "olasilik": 0.0, "kare": 0})
            print(f"{'✗ ' if kelime else ''}{kayit[-1]['video']}: okunamadı, atlandı", flush=True)
            continue
        t4 = time.perf_counter()
        p = tanici.olasiliklar()
        zaman_ms.append((time.perf_counter() - t4) * 1000)
        islenen += n_kare
        tahmin = int(p.argmax())
        satir = {"video": f"{kelime}/{yol.name}" if kelime else yol.name, "gercek": kelime or "",
                 "tahmin": KELIMELER[tahmin], "olasilik": round(float(p.max()), 4), "kare": n_kare}
        kayit.append(satir)
        if a.kareler:
            ciz_v.append(tanima.cizim_verisi(tanici.son_iskelet, tanici.son_eller))
            kare_kaydi.append(dict(satir, w=boyut[0], h=boyut[1], ilk3=[[KELIMELER[int(i)], round(float(p[i]), 3)]
                                                                        for i in np.argsort(-p)[:3]],
                                   kareler=[{"iskelet": isk, "eller": el, "ms": ms, "p": p_v.get(j)}
                                            for j, ((isk, el), ms) in enumerate(zip(ciz_v, ms_v))]))
        isaret = "" if kelime is None else ("✓ " if KELIMELER[tahmin] == kelime else "✗ ")
        ilk3 = np.argsort(-p)[:3]
        print(f"{isaret}{satir['video']}: {KELIMELER[tahmin]} ({p.max():.2f})   "
              + "  ".join(f"{KELIMELER[i]} {p[i]:.2f}" for i in ilk3), flush=True)
    toplam_s = time.perf_counter() - t_basla - ek_s
    if a.kareler:
        os.makedirs(os.path.dirname(os.path.abspath(a.kareler)), exist_ok=True)
        with open(a.kareler, "w") as f:
            json.dump({"islenen_fps": ortak.HEDEF_FPS, "c7x": not a.cpu, "videolar": kare_kaydi}, f,
                      ensure_ascii=False, separators=(",", ":"))
        print(f"Kare kaydı: {a.kareler} ({len(kare_kaydi)} video; anlık olasılıklar 3 karede bir, süresi FPS'e "
              "katılmadı)", flush=True)
    olcekleyici.kapat()

    if not kare_ms:
        raise SystemExit("\nHiç kare işlenmedi: videolar okunamadı (yukarıdaki satırlara bakın).")
    s = np.array(tanici.sureler) if tanici.sureler else np.zeros((1, 5))
    cozme = float(np.mean(cozucu.cozme_ms)) if cozucu.cozme_ms else 0.0
    fps = islenen / toplam_s if toplam_s > 0 else 0.0
    el_topla()
    el_orani = None
    if el_var:
        ev = np.concatenate(el_var)
        el_orani = (float(ev.any(1).mean()), float(ev.mean()))
        print(f"\nEl bulma ({a.el_bulucu}): en az bir el bulunan kare %{100 * el_orani[0]:.1f}, "
              f"el başına %{100 * el_orani[1]:.1f}")
    print(f"\n{islenen} kare işlendi, {toplam_s:.1f} s: {fps:.1f} kare/s (çözme aynı anda, dahil; videodan "
          f"{ortak.HEDEF_FPS:g} FPS'te kare seçilir)")
    if tanici.el_bulucu == "iskelet_takip_avuc" and tanici.avuc_sayac[1]:
        c, t = tanici.avuc_sayac
        print(f"Avuç bulucu (yalnız kayıpta): {c}/{t} karede çalıştı (%{100 * c / t:.1f})")
    el_ad = "A53 kırpma + C7x_1 el modeli" if a.a53_kirpma else "A53 ağırlıklar + C7x_1 kırpma ve el modeli"
    print(f"Kare başına: ölçekleme {np.mean(olcek_ms):.1f} ms, iskelet + avuç (C7x_2) {s[:, 0].mean():.1f} ms "
          f"(avuç {s[:, 4].mean():.1f} ms), "
          f"el ({el_ad}, iki el) {s[:, 1].mean():.1f} ms (bunun A53'teki kısmı {s[:, 3].mean():.1f} ms), "
          f"modeller birlikte (aynı anda) {s[:, 2].mean():.1f} ms; ölçekleme + modeller {np.mean(kare_ms):.1f} ms "
          f"(p95 {np.percentile(kare_ms, 95):.1f}); çözme {cozme:.1f} ms (ayrı iş parçacığında); "
          f"zaman modeli {np.mean(zaman_ms):.1f} ms/video")
    if kontrol:
        k = np.array(kontrol)
        for i, ad in enumerate(("iskelet y", "iskelet uv")):
            print(f"VPAC ile eğitimdeki taklit, {ad}: ortalama fark {k[:, i, 0].mean():.2f}, en büyük "
                  f"{k[:, i, 1].max():.0f}, birebir aynı piksel %{100 * k[:, i, 2].mean():.1f}")

    etiketli = [r for r in kayit if r["gercek"]]
    if etiketli:
        dogru = np.array([r["tahmin"] == r["gercek"] for r in etiketli])
        print(f"\nDoğruluk: {dogru.sum()}/{len(dogru)} = {dogru.mean():.3f}")
        kel = [r for r in etiketli if r["gercek"] != ISARET_YOK]
        yok = [r for r in etiketli if r["gercek"] == ISARET_YOK]
        if kel and yok:
            print(f"  kelime videoları {sum(r['tahmin'] == r['gercek'] for r in kel)}/{len(kel)}, "
                  f"'işaret yok' videoları {sum(r['tahmin'] == ISARET_YOK for r in yok)}/{len(yok)}")
    if a.sonuc and etiketli:
        os.makedirs(os.path.dirname(os.path.abspath(a.sonuc)), exist_ok=True)
        ek = {}
        f1 = []
        for kel in KELIMELER:
            gercek = np.array([r["gercek"] == kel for r in etiketli])
            tahmin = np.array([r["tahmin"] == kel for r in etiketli])
            if gercek.any():
                ek[f"dogruluk_{kel}"] = round(float((tahmin & gercek).sum() / gercek.sum()), 4)
            dp, yp, yn = (tahmin & gercek).sum(), (tahmin & ~gercek).sum(), (~tahmin & gercek).sum()
            if gercek.any() or tahmin.any():
                f1.append(2 * dp / (2 * dp + yp + yn))
        ek["makro_f1"] = round(float(np.mean(f1)), 4)
        ek.update({
            "kare_basina_olcekleme_ms": round(float(np.mean(olcek_ms)), 2),
            "kare_basina_iskelet_ms": round(float(s[:, 0].mean()), 2),
            "kare_basina_el_ms": round(float(s[:, 1].mean()), 2),
            "kare_basina_el_a53_ms": round(float(s[:, 3].mean()), 2),
            "kare_basina_avuc_ms": round(float(s[:, 4].mean()), 2),
            "el_bulunan_kare_orani": round(el_orani[0], 4) if el_orani else None,
            "el_basina_bulma_orani": round(el_orani[1], 4) if el_orani else None,
            "el_bulucu": a.el_bulucu + ("" if a.takipsiz or a.el_bulucu != "avuc" else "+takip"),
            "el_kirpma": kirpma_adi,
            "kare_basina_cozme_ms": round(cozme, 2),
            "zaman_modeli_ms": round(float(np.mean(zaman_ms)), 2),
            "islenen_kare": islenen,
            "islenen_fps": ortak.HEDEF_FPS,
            "olcekleme": olcekleyici.ad,
            "vpac_kare": int(getattr(olcekleyici, "vpac_kare", 0)),
            "vpac_disi_kare": int(getattr(olcekleyici, "arm_kare", 0)),
            "modeller_c7x": int(not a.cpu),
        })
        if kontrol:
            ek["vpac_taklit_ortalama_fark"] = round(float(np.array(kontrol)[:, :, 0].mean()), 3)
        # yarışmanın calistir.py'si ek_metrikler'de yalnız sayı kabul eder; metin alanları "ayarlar"a
        ayarlar = {ad: d for ad, d in ek.items() if not isinstance(d, (int, float))}
        ek = {ad: d for ad, d in ek.items() if ad not in ayarlar}
        sonuc = {
            "metrik_adi": "dogruluk",
            "metrik_degeri": round(float(dogru.mean()), 4),
            "fps": round(fps, 2),
            "gecikme_ort_ms": round(float(np.mean(kare_ms)), 2),
            "gecikme_p95_ms": round(float(np.percentile(kare_ms, 95)), 2),
            "ornek_sayisi": len(etiketli),
            "ek_metrikler": ek,
            "ayarlar": ayarlar,
        }
        with open(a.sonuc, "w", encoding="utf-8") as f:
            json.dump(sonuc, f, ensure_ascii=False, indent=2)
        klasor = os.path.dirname(os.path.abspath(a.sonuc))
        with open(os.path.join(klasor, "tahminler.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(kayit[0].keys()))
            w.writeheader()
            w.writerows(kayit)
        if notlar:
            with open(os.path.join(klasor, "notlar.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(notlar) + "\n")
        print(f"{a.sonuc} yazıldı")


if __name__ == "__main__":
    main()
