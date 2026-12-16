# olcum.py — kartta kaynak kullanımı: A53 çekirdekleri, bir sürecin CPU'su ve belleği, sıcaklık (root gerekmez).
# C7x, VPAC (ISP/ölçekleyici) ve DDR bant genişliği için yanında TI'ın perf_stats aracı çalıştırılır (root ister):
#
#   bash kart/perf_stats_derle.sh                         # bir kez: ~/araclar/perf_stats/bin/perf_stats
#   sudo ~/araclar/perf_stats/bin/perf_stats         # ayrı bir terminalde, saniyede bir yenilenir
#
#   python3 kart/olcum.py                                 # canli_tani.py / kart_tani.py / canli_mp.py sürecini kendisi bulur
#   python3 kart/olcum.py --surec kart_tani --sure 60 --csv cikti/olcum.csv
#
# Not: A53'te %100 = bir çekirdek tam dolu; 4 çekirdek var, süreç en fazla %400 olabilir.

import argparse
import os
import time
from pathlib import Path

HZ = os.sysconf("SC_CLK_TCK")


def cekirdekler():
    r = {}
    for satir in open("/proc/stat"):
        if satir.startswith("cpu"):
            f = satir.split()
            v = list(map(int, f[1:]))
            r[f[0]] = (sum(v), v[3] + v[4])           # toplam, boşta (idle + iowait)
    return r


def surec_bul(adlar):
    for pid in sorted((int(p) for p in os.listdir("/proc") if p.isdigit()), reverse=True):
        try:
            komut = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if komut.startswith("python3") and any(a in komut for a in adlar):
            return pid, komut.strip()
    return None, None


def surec_zamani(pid):
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(f[11]) + int(f[12]), int(f[17])     # utime + stime, iş parçacığı sayısı
    except (OSError, IndexError):
        return None, None


def surec_bellek(pid):
    try:
        for satir in open(f"/proc/{pid}/status"):
            if satir.startswith("VmRSS"):
                return int(satir.split()[1]) // 1024
    except OSError:
        pass
    return None


def sicakliklar():
    r = []
    for z in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        try:
            r.append(int((z / "temp").read_text()) / 1000)
        except (OSError, ValueError):
            pass
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surec", default="canli_tani,kart_tani,canli_mp,canli.py",
                    help="izlenecek python3 sürecinin komut satırında geçen adlar (virgülle)")
    ap.add_argument("--aralik", type=float, default=2.0)
    ap.add_argument("--sure", type=float, default=0, help="saniye; 0 = Ctrl+C'ye kadar")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    pid, komut = surec_bul(a.surec.split(","))
    print(f"İzlenen süreç: {pid} {komut}" if pid else "İzlenen süreç yok (yalnız sistem geneli)", flush=True)
    csv = open(a.csv, "w") if a.csv else None
    if csv:
        csv.write("zaman,a53_toplam,cpu0,cpu1,cpu2,cpu3,surec_cpu,surec_rss_mb,bos_bellek_mb,sicaklik_en_yuksek\n")
    t0 = time.time()
    once, once_s = cekirdekler(), surec_zamani(pid)[0] if pid else None
    ozet = []
    try:
        while not a.sure or time.time() - t0 < a.sure:
            time.sleep(a.aralik)
            simdi, simdi_s = cekirdekler(), surec_zamani(pid)[0] if pid else None
            yuk = {}
            for k in simdi:
                d = simdi[k][0] - once[k][0]
                yuk[k] = 100 * (1 - (simdi[k][1] - once[k][1]) / d) if d else 0.0
            s_cpu = 100 * (simdi_s - once_s) / HZ / a.aralik if pid and simdi_s is not None and once_s is not None else None
            once, once_s = simdi, simdi_s
            rss = surec_bellek(pid) if pid else None
            bos = next(int(s.split()[1]) // 1024 for s in open("/proc/meminfo") if s.startswith("MemAvailable"))
            sic = sicakliklar()
            cek = " ".join(f"{yuk.get(f'cpu{i}', 0):3.0f}" for i in range(4))
            print(f"{time.strftime('%H:%M:%S')}  A53 %{yuk['cpu']:3.0f} (çekirdekler {cek})"
                  + (f" | süreç %{s_cpu:3.0f}, {rss} MB" if s_cpu is not None else " | süreç yok")
                  + f" | boş bellek {bos} MB | sıcaklık {max(sic) if sic else 0:.0f} C", flush=True)
            ozet.append((yuk["cpu"], s_cpu or 0.0))
            if csv:
                csv.write(f"{time.time() - t0:.1f},{yuk['cpu']:.1f},"
                          + ",".join(f"{yuk.get(f'cpu{i}', 0):.1f}" for i in range(4))
                          + f",{s_cpu or 0:.1f},{rss or 0},{bos},{max(sic) if sic else 0:.1f}\n")
    except KeyboardInterrupt:
        pass
    if ozet:
        y = [o[0] for o in ozet]
        s = [o[1] for o in ozet]
        print(f"\nÖZET ({len(ozet)} ölçüm): A53 ortalama %{sum(y) / len(y):.0f}, en yüksek %{max(y):.0f}"
              + (f"; süreç ortalama %{sum(s) / len(s):.0f} (4 çekirdekte en fazla %400)" if pid else ""))


if __name__ == "__main__":
    main()
