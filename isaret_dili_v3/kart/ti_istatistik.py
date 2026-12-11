# ti_istatistik.py — TI'ın kart istatistiklerini (C7x / A53 / MCU yükü, VPAC yükü, DDR bant genişliği, sıcaklık)
# arka planda okur; canli_tani.py bunları tarayıcı sayfasında gösterir (/istatistik).
#
# Kaynak: kart/ti_istatistik.cpp (TI'ın perf_stats aracıyla aynı TI işlevleri; saniyede bir JSON satırı).
# İkili dosya yoksa ya da eskiyse ilk çalışmada g++ ile derlenir. Root ister (TIDL gibi); root değilse ya da
# derlenemezse yalnız Linux'tan okunabilenler gösterilir (A53 çekirdekleri, sıcaklık).
#
#   python3 kart/ti_istatistik.py           # deneme: 5 s boyunca okunanları yazar (sudo ile tam)

import json
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

KLASOR = Path(__file__).resolve().parent
KAYNAK = KLASOR / "ti_istatistik.cpp"
IKILI = KLASOR / "ti_istatistik"
DERLE = ["g++", "-std=c++17", "-O2", "-DTARGET_CPU=A53", "-DTARGET_OS=LINUX", "-DSOC_J722S",
         "-I/usr/include/processor_sdk/vision_apps", "-I/usr/include/processor_sdk/app_utils",
         "-I/usr/include/edgeai-apps-utils", str(KAYNAK), "-o", str(IKILI),
         "-ltivision_apps", "-ledgeai-apps-utils", "-lpthread"]


def derle():
    """ti_istatistik ikilisini (gerekirse) derler; başarılıysa yolunu, değilse None döndürür."""
    if IKILI.exists() and (not KAYNAK.exists() or IKILI.stat().st_mtime >= KAYNAK.stat().st_mtime):
        return IKILI
    if not KAYNAK.exists():
        return None
    try:
        p = subprocess.run(DERLE, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"UYARI: ti_istatistik derlenemedi ({e})", flush=True)
        return None
    if p.returncode != 0:
        print(f"UYARI: ti_istatistik derlenemedi:\n{p.stderr[-800:]}", flush=True)
        return None
    if os.environ.get("SUDO_UID"):     # sudo ile derlendiyse dosya kullanıcıya ait olsun
        try:
            os.chown(IKILI, int(os.environ["SUDO_UID"]), int(os.environ.get("SUDO_GID", os.environ["SUDO_UID"])))
        except OSError:
            pass
    return IKILI


class TiIstatistik:
    """Arka planda saniyede bir güncellenen istatistik sözlüğü: self.son()."""

    def __init__(self, aralik_ms=1000):
        self._son, self._kilit = {}, threading.Lock()
        self.kaynak, self.sure = "linux", None
        self._once = None
        ikili = derle() if os.geteuid() == 0 else None
        if ikili:
            try:
                self.sure = subprocess.Popen([str(ikili), str(aralik_ms)], stdout=subprocess.PIPE,
                                             stderr=subprocess.DEVNULL, text=True, bufsize=1)
                self.kaynak = "ti"
                threading.Thread(target=self._oku, daemon=True).start()
            except OSError as e:
                print(f"UYARI: ti_istatistik başlatılamadı ({e}); yalnız Linux istatistikleri", flush=True)
        if self.kaynak == "linux":
            threading.Thread(target=self._linux_dongu, args=(aralik_ms / 1000,), daemon=True).start()

    def _oku(self):
        for satir in self.sure.stdout:
            if not satir.startswith("{"):          # TI'ın "APP: Init ..." satırları
                continue
            try:
                d = json.loads(satir)
            except ValueError:
                continue
            d["a53"] = self._a53()
            d["kaynak"] = "ti"
            with self._kilit:
                self._son = d
        if self.kaynak == "ti":                     # süreç beklenmedik bittiyse Linux'a düş
            self.kaynak = "linux"
            self._linux_dongu(1.0)

    def _a53(self):
        """/proc/stat'tan çekirdek başına A53 yükü (%), son çağrıdan bu yana."""
        r = {}
        for satir in open("/proc/stat"):
            if satir.startswith("cpu") and satir[3] != " ":
                f = satir.split()
                v = list(map(int, f[1:]))
                r[f[0]] = (sum(v), v[3] + v[4])
        once, self._once = self._once, r
        if not once:
            return {}
        return {k: round(100 * (1 - (r[k][1] - once[k][1]) / max(r[k][0] - once[k][0], 1)), 1) for k in r if k in once}

    def _linux_dongu(self, aralik):
        while True:
            time.sleep(aralik)
            sic = {}
            for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
                try:
                    sic[z.name] = int((z / "temp").read_text()) / 1000
                except (OSError, ValueError):
                    pass
            with self._kilit:
                self._son = {"kaynak": "linux", "a53": self._a53(), "sicaklik": sic}

    def son(self):
        with self._kilit:
            return dict(self._son)

    def kapat(self):
        if self.sure and self.sure.poll() is None:
            self.sure.send_signal(signal.SIGINT)   # appDeInit için düzgün kapanış; kill -9 değil
            try:
                self.sure.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.sure.terminate()


if __name__ == "__main__":
    t = TiIstatistik()
    print("kaynak:", t.kaynak, flush=True)
    try:
        for _ in range(5):
            time.sleep(1.1)
            print(json.dumps(t.son(), ensure_ascii=False), flush=True)
    finally:
        t.kapat()
