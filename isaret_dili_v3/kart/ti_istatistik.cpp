// ti_istatistik.cpp — TI'ın perf_stats aracının (/opt/edgeai-gst-apps/scripts/perf_stats) makineye okunur sürümü:
// aynı TI işlevleriyle (appPerfStats*, perfStatsDdr*, perfStatsSocTemp*) her saniye TEK SATIR JSON yazar.
// canli_tani.py bunu alt süreç olarak çalıştırıp tarayıcı sayfasında gösterir (kart/ti_istatistik.py).
//
//   {"cpu":{"mpu1_0":12.3,"c7x_1":40.1,...},"hwa":{"VPAC1_VISS":10.0,...},
//    "ddr":{"okuma":1200,"yazma":600,"tepe_okuma":3000,"tepe_yazma":1500,"toplam":12800},
//    "sicaklik":{"wkup0_thermal":45.2,...}}
//   cpu, hwa: % yük; ddr: MB/s; sicaklik: santigrat
//
// Derleme (root gerekmez; ti_istatistik.py ilk çalışmada kendisi de derler):
//   g++ -std=c++17 -O2 -DTARGET_CPU=A53 -DTARGET_OS=LINUX -DSOC_J722S \
//       -I/usr/include/processor_sdk/vision_apps -I/usr/include/processor_sdk/app_utils \
//       -I/usr/include/edgeai-apps-utils kart/ti_istatistik.cpp -o kart/ti_istatistik \
//       -ltivision_apps -ledgeai-apps-utils -lpthread
// Çalıştırmak root ister (TIDL gibi). SIGINT/SIGTERM ile düzgün kapanır (appDeInit); kill -9 kullanmayın.

#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern "C" {
#include <utils/app_init/include/app_init.h>
#include <utils/perf_stats/include/app_perf_stats.h>
#include <utils/ipc/include/app_ipc.h>
#include <edgeai_perf_stats_utils.h>
}

static volatile sig_atomic_t gDur = 0;
static void dur(int) { gDur = 1; }

static void ad_yaz(const char *s)
{
    putchar('"');
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') putchar('\\');
        if ((unsigned char)*s >= 0x20) putchar(*s);
    }
    putchar('"');
}

int main(int argc, char **argv)
{
    int aralik_ms = argc > 1 ? atoi(argv[1]) : 1000;
    if (aralik_ms < 200) aralik_ms = 200;
    signal(SIGINT, dur);
    signal(SIGTERM, dur);
    signal(SIGPIPE, dur);

    if (appInit() < 0) {
        fprintf(stderr, "appInit başarısız (root mu? C7x hazır mı?)\n");
        return 1;
    }
    perfStatsSOCTemp sic;
    perfStatsSocTempInit(&sic);
    appPerfStatsResetAll();
    perfStatsResetDdrLoadCalcAll();

    while (!gDur) {
        usleep(aralik_ms * 1000);
        if (gDur) break;

        printf("{\"cpu\":{");
        bool ilk = true;
        for (uint32_t c = 0; c < APP_IPC_CPU_MAX; c++) {
            if (!appIpcIsCpuEnabled(c)) continue;
            app_perf_stats_cpu_load_t y;
            if (appPerfStatsCpuLoadGet(c, &y) != 0) continue;
            if (!ilk) putchar(',');
            ilk = false;
            ad_yaz(appIpcGetCpuName(c));
            printf(":%.2f", y.cpu_load / 100.0);
        }

        // HWA (VPAC: VISS, MSC, LDC, NF ...) yükü: hangi çekirdekte sürülüyorsa onun istatistiğinde dolu gelir
        printf("},\"hwa\":{");
        ilk = true;
        for (uint32_t h = 0; h < APP_PERF_HWA_MAX; h++) {
            uint64_t toplam = 0, etkin = 0;
            for (uint32_t c = 0; c < APP_IPC_CPU_MAX; c++) {
                if (!appIpcIsCpuEnabled(c)) continue;
                app_perf_stats_hwa_stats_t s;
                if (appPerfStatsHwaStatsGet(c, &s) != 0) continue;
                if (s.hwa_stats[h].total_time > toplam) {
                    toplam = s.hwa_stats[h].total_time;
                    etkin = s.hwa_stats[h].active_time;
                }
            }
            if (!toplam) continue;
            if (!ilk) putchar(',');
            ilk = false;
            ad_yaz(appPerfStatsGetHwaName((app_perf_hwa_id_t)h));
            printf(":%.2f", 100.0 * etkin / toplam);
        }

        perf_stats_ddr_stats_t *d = perfStatsDdrStatsGet();
        if (d)
            printf("},\"ddr\":{\"okuma\":%u,\"yazma\":%u,\"tepe_okuma\":%u,\"tepe_yazma\":%u,\"toplam\":%u",
                   d->read_bw_avg, d->write_bw_avg, d->read_bw_peak, d->write_bw_peak, d->total_available_bw);
        else
            printf("},\"ddr\":{");

        printf("},\"sicaklik\":{");
        perfStatsSocTempGet(&sic);
        for (uint32_t i = 0; i < NUM_THERMAL_ZONE; i++) {
            if (i) putchar(',');
            ad_yaz(sic.thermal_zone_name[i]);
            printf(":%.1f", sic.thermal_zone_temp[i]);
        }
        printf("}}\n");
        fflush(stdout);

        appPerfStatsResetAll();
        perfStatsResetDdrLoadCalcAll();
    }
    appDeInit();
    return 0;
}
