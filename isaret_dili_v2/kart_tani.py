# kart_tani.py — kartta (T3 Gemstone O1, AM67A) işaret tanıma, ölçüm ve sonuc.json.
#   Çözme       PyAV, A53 (eğitimdeki çözücüyle aynı kareler)
#   Ölçekleme   VPAC MSC (GStreamer tiovxmultiscaler): tam kare -> uzun kenar 640 NV12 (iskelet modeli);
#               zaman modeli görüntü de okuyorsa ortadan kare kırpma -> 224x224 NV12 (CNN).
#               Eğitimde bu donanımın taklidi kullanıldı.
#   El kırpması A53: iskelet modelinin girişinden, her bilek için önkol yönünde döndürülmüş 224x224 NV12
#   Modeller    C7x_2: renk dönüşümü + iskelet modeli; C7x_1: renk dönüşümü + el modeli (iki el) ve zaman modeli.
#               Ardışık düzen: kare t'nin iskeleti C7x_2'de hesaplanırken kare t-1'in elleri C7x_1'de işlenir.
#               (görüntü deneylerinde C7x_1'de CNN de çalışır)
# Kullanım:
#   python3 kart_tani.py video.mp4                          tek video
#   python3 kart_tani.py test-seti --sonuc cikti/sonuc.json  klasördeki videolar: doğruluk, FPS, gecikme
#   --arm              ölçeklemeyi VPAC yerine A53'te yap (numpy taklidi; karşılaştırma için)
#   --cpu              modelleri C7x yerine A53'te float çalıştır (hızlandırıcının kazancını ölçmek için)
#   --vpac-kontrol N   ilk N karede VPAC çıktısını eğitimdeki taklitle karşılaştır (varsayılan 8; 0 = kapalı)
# VPAC kullanılamazsa (GStreamer ya da TI eklentisi yoksa) uyarı verip A53'e geçer; sonuc.json'a yazılır.

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
sys.path.insert(0, str(KOK))
import ortak    # noqa: E402
import tanima   # noqa: E402
from ortak import GORUNTU, KELIMELER  # noqa: E402

MODEL = KOK.parent / "model"


# =====================================================================================
# Ölçekleyiciler: tam kare (Y, U, V düzlemleri) -> (y224, uv112, poz_y640, poz_uv320, ölçek)
# =====================================================================================

class ArmOlcekleyici:
    """A53'te numpy: eğitimde kullanılan MSC taklidi."""
    ad = "A53 (numpy)"

    def __init__(self, goruntu=True):
        self.goruntu = goruntu

    def __call__(self, yuv):
        return tanima.kartin_girdileri(yuv, self.goruntu)

    def kapat(self):
        pass


class VpacOlcekleyici:
    """appsrc (NV12 tam kare) -> tiovxmultiscaler (VPAC MSC) -> appsink(ler).
    İskelet: tam kare -> poz_boyutu. goruntu=True ise ayrıca ortadan kare kırpma (MSC ROI) -> 224x224.
    MSC 4 kattan fazla küçültemez: gerekirse ikinci bir tiovxmultiscaler ara boyuttan devam eder
    (TI'ın kuralı, ortak.msc_asamalari; eğitimdeki taklit de aynı aşamaları kullanır)."""
    ad = "VPAC (tiovxmultiscaler)"

    def __init__(self, goruntu=True, eleman="tiovxmultiscaler"):
        import gi
        gi.require_version("Gst", "1.0")
        gi.require_version("GstVideo", "1.0")
        from gi.repository import Gst, GstVideo
        Gst.init(None)
        if Gst.ElementFactory.find(eleman) is None:
            raise RuntimeError(f"GStreamer'da {eleman} yok")
        self.Gst, self.GstVideo, self.eleman, self.goruntu = Gst, GstVideo, eleman, goruntu
        self.borular = {}
        self.sayac = 0
        self.arm_kare = 0        # VPAC'ın işleyemediği (640'tan küçük) karelerin sayısı

    def _zincir(self, asamalar, cikis):
        """Bir çıkışın ilk aşamadan sonraki zinciri: caps ! [tiovxmultiscaler ! caps ...] ! appsink."""
        s = ""
        for i, (w, h) in enumerate(asamalar):
            if i:
                s += f"{self.eleman} ! "
            s += f"video/x-raw,format=NV12,width={w},height={h} ! "
        return s + f"appsink name={cikis} sync=false max-buffers=8 emit-signals=false"

    def _kur(self, gw, gh):
        x0, y0, k, _ = ortak.orta_kare_kutu(gw, gh)
        pw, ph = ortak.poz_boyutu(gw, gh)
        caps = f"video/x-raw,format=NV12,width={gw},height={gh},framerate=30/1"
        metin = (f'appsrc name=giris format=time is-live=false caps="{caps}" ! {self.eleman} name=msc '
                 f"msc.src_0 ! {self._zincir(ortak.msc_asamalari(gw, gh, pw, ph), 'poz')}")
        if self.goruntu:
            metin += f" msc.src_1 ! {self._zincir(ortak.msc_asamalari(k, k, GORUNTU, GORUNTU), 'cnn')}"
        boru = self.Gst.parse_launch(metin)
        if self.goruntu:
            p1 = boru.get_by_name("msc").get_static_pad("src_1")
            for ad, deger in (("roi-startx", x0), ("roi-starty", y0), ("roi-width", k), ("roi-height", k)):
                p1.set_property(ad, deger)
        boru.set_state(self.Gst.State.PLAYING)
        return dict(boru=boru, giris=boru.get_by_name("giris"), cnn=boru.get_by_name("cnn"),
                    poz=boru.get_by_name("poz"), olcek=ortak.POZ / max(gw, gh), poz_boyut=(pw, ph))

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

    def _cek(self, b, ad):
        ornek = b[ad].emit("try-pull-sample", 10 * self.Gst.SECOND)
        if ornek is None:
            hata = b["boru"].get_bus().timed_pop_filtered(0, self.Gst.MessageType.ERROR)
            neden = hata.parse_error()[0].message if hata else "zaman aşımı"
            raise RuntimeError(f"VPAC çıkışı ({ad}) alınamadı: {neden}")
        return self._nv12(ornek)

    def __call__(self, yuv):
        y, u, v = yuv
        gh, gw = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
        if (self.goruntu and min(gw, gh) < GORUNTU) or max(gw, gh) < ortak.POZ:   # MSC büyütemez: küçükse A53
            self.arm_kare += 1
            return tanima.kartin_girdileri(yuv, self.goruntu)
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
        py, puv = self._cek(b, "poz")
        cy, cuv = self._cek(b, "cnn") if self.goruntu else (None, None)
        pw, ph = b["poz_boyut"]
        Y = np.full((ortak.POZ, ortak.POZ), ortak.POZ_DOLGU_Y, np.uint8)
        UV = np.full((ortak.POZ // 2, ortak.POZ // 2, 2), ortak.POZ_DOLGU_UV, np.uint8)
        Y[:ph, :pw] = py
        UV[:ph // 2, :pw // 2] = puv
        return cy, cuv, Y, UV, b["olcek"]

    def kapat(self):
        for b in self.borular.values():
            b["giris"].emit("end-of-stream")
            b["boru"].set_state(self.Gst.State.NULL)
        self.borular = {}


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
    ap.add_argument("--onnx", default=str(MODEL / "onnx"))
    ap.add_argument("--artifacts", default=str(MODEL / "artifacts"))
    ap.add_argument("--arm", action="store_true", help="ölçeklemeyi VPAC yerine A53'te yap")
    ap.add_argument("--cpu", action="store_true", help="modelleri C7x yerine A53'te float çalıştır")
    ap.add_argument("--vpac-kontrol", type=int, default=8)
    a = ap.parse_args()

    girdi = Path(a.girdi)
    videolar = ortak.videolari_listele(girdi) if girdi.is_dir() else [(None, girdi)]
    if not videolar:
        raise SystemExit(f"{girdi}: video bulunamadı")

    notlar = []
    t = time.perf_counter()
    tanici = tanima.Tanici(a.onnx, None if a.cpu else a.artifacts)
    yukleme_s = time.perf_counter() - t
    olcekleyici = ArmOlcekleyici(tanici.goruntu)
    if not a.arm:
        try:
            olcekleyici = VpacOlcekleyici(tanici.goruntu)
        except Exception as e:                      # noqa: BLE001
            notlar.append(f"VPAC kullanılamadı, ölçekleme A53'te: {e}")
            print("UYARI:", notlar[-1], flush=True)
    modeller = (("CNN + " if tanici.goruntu else "") + ("iskelet + " if tanici.iskelet else "")
                + ("el + " if tanici.eller else "") + "zaman modeli")
    print(f"Modeller ({modeller}): {'A53 (float)' if a.cpu else 'C7x (TIDL)'}; ölçekleme: {olcekleyici.ad}; "
          f"yükleme {yukleme_s:.1f} s; {len(videolar)} video", flush=True)

    kontrol, kontrol_kalan = [], a.vpac_kontrol if isinstance(olcekleyici, VpacOlcekleyici) else 0
    kayit, olcek_ms, cozme_ms, zaman_ms, kare_ms = [], [], [], [], []
    islenen, t_basla = 0, time.perf_counter()
    for kelime, yol in videolar:
        t0 = time.perf_counter()
        try:
            kareler, _ = ortak.yuv_kareleri(yol)
        except Exception as e:                      # noqa: BLE001  bozuk dosya: yanlış sayılır
            print(f"{yol}: okunamadı ({e})", flush=True)
            kareler = []
        if kareler:
            cozme_ms.append((time.perf_counter() - t0) * 1000 / len(kareler))
        tanici.sifirla()
        for yuv in kareler:
            t1 = time.perf_counter()
            try:
                g = olcekleyici(yuv)
            except Exception as e:                  # noqa: BLE001  VPAC hatası: değerlendirme yarıda kalmasın
                notlar.append(f"VPAC hatası, ölçeklemeye A53'te devam edildi: {e}")
                print("UYARI:", notlar[-1], flush=True)
                olcekleyici.kapat()
                olcekleyici, kontrol_kalan = ArmOlcekleyici(tanici.goruntu), 0
                g = olcekleyici(yuv)
            t2 = time.perf_counter()
            tanici.kare(*g)
            t3 = time.perf_counter()
            olcek_ms.append((t2 - t1) * 1000)
            kare_ms.append((t3 - t1) * 1000)
            if kontrol_kalan > 0:
                kontrol_kalan -= 1
                e = tanima.kartin_girdileri(yuv, tanici.goruntu)
                kontrol.append([fark(x, y) if x is not None else (0.0, 0, 1.0) for x, y in zip(g[:4], e[:4])])
        t4 = time.perf_counter()
        p = tanici.olasiliklar()
        zaman_ms.append((time.perf_counter() - t4) * 1000)
        islenen += len(kareler)
        tahmin = int(p.argmax())
        satir = {"video": f"{kelime}/{yol.name}" if kelime else yol.name, "gercek": kelime or "",
                 "tahmin": KELIMELER[tahmin], "olasilik": round(float(p.max()), 4), "kare": len(kareler)}
        kayit.append(satir)
        isaret = "" if kelime is None else ("✓ " if KELIMELER[tahmin] == kelime else "✗ ")
        print(f"{isaret}{satir['video']}: {KELIMELER[tahmin]} ({p.max():.2f})   "
              + "  ".join(f"{KELIMELER[j]} {p[j]:.2f}" for j in np.argsort(-p)[:5]), flush=True)
    toplam_s = time.perf_counter() - t_basla
    olcekleyici.kapat()

    s = np.array(tanici.sureler) if tanici.sureler else np.zeros((1, 4))
    print(f"\n{islenen} kare işlendi, {toplam_s:.1f} s ({islenen / toplam_s:.1f} kare/s, çözme dahil; "
          f"kareler {ortak.HEDEF_FPS:g} FPS seçilir)")
    cnn_metni = f"CNN {s[:, 0].mean():.1f} ms, " if tanici.goruntu else ""
    el_metni = f"el (A53 kırpma + C7x_1, iki el) {s[:, 2].mean():.1f} ms, " if tanici.eller else ""
    print(f"Kare başına: ölçekleme {np.mean(olcek_ms):.1f} ms, {cnn_metni}iskelet {s[:, 1].mean():.1f} ms, {el_metni}"
          f"modeller birlikte (aynı anda) {s[:, 3].mean():.1f} ms; ölçekleme + modeller {np.mean(kare_ms):.1f} ms "
          f"(p95 {np.percentile(kare_ms, 95):.1f}); çözme {np.mean(cozme_ms):.1f} ms; zaman modeli {np.mean(zaman_ms):.1f} ms/video")
    if kontrol:
        k = np.array(kontrol)                       # [kare, 4 çıkış, (ort, en büyük, eşit oranı)]
        for i, ad in enumerate(("cnn y", "cnn uv", "iskelet y", "iskelet uv")):
            if ad.startswith("cnn") and not tanici.goruntu:
                continue
            print(f"VPAC ile eğitimdeki taklit, {ad}: ortalama fark {k[:, i, 0].mean():.2f}, en büyük {k[:, i, 1].max():.0f}, "
                  f"birebir aynı piksel %{100 * k[:, i, 2].mean():.1f}")

    etiketli = [r for r in kayit if r["gercek"]]
    if etiketli:
        dogru = np.array([r["tahmin"] == r["gercek"] for r in etiketli])
        print(f"\nDoğruluk: {dogru.sum()}/{len(dogru)} = {dogru.mean():.3f}")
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
            "kare_basina_iskelet_ms": round(float(s[:, 1].mean()), 2),
            "kare_basina_cozme_ms": round(float(np.mean(cozme_ms)), 2),
            "zaman_modeli_ms": round(float(np.mean(zaman_ms)), 2),
            "islenen_kare": islenen,
            "olcekleme_vpac": int(isinstance(olcekleyici, VpacOlcekleyici)),
            "vpac_disi_kare": int(getattr(olcekleyici, "arm_kare", 0)),
            "modeller_c7x": int(not a.cpu),
        })
        if tanici.goruntu:
            ek["kare_basina_cnn_ms"] = round(float(s[:, 0].mean()), 2)
        if tanici.eller:
            ek["kare_basina_el_ms"] = round(float(s[:, 2].mean()), 2)
        ek["islenen_fps"] = ortak.HEDEF_FPS
        if kontrol:
            cikislar = slice(0, 4) if tanici.goruntu else slice(2, 4)
            ek["vpac_taklit_ortalama_fark"] = round(float(np.array(kontrol)[:, cikislar, 0].mean()), 3)
        sonuc = {
            "metrik_adi": "dogruluk",
            "metrik_degeri": round(float(dogru.mean()), 4),
            "fps": round(islenen / toplam_s, 2),
            "gecikme_ort_ms": round(float(np.mean(kare_ms)), 2),
            "gecikme_p95_ms": round(float(np.percentile(kare_ms, 95)), 2),
            "ornek_sayisi": len(etiketli),
            "ek_metrikler": ek,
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
