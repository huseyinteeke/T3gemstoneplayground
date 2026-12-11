#!/bin/sh
# TI'ın perf_stats aracını (C7x, A53, VPAC, DDR yükü) kartta derler: ~/araclar/perf_stats/bin/perf_stats
# Kartta cmake yok; kaynak /opt/edgeai-gst-apps/scripts/perf_stats'tan kopyalanıp g++ ile derlenir (root gerekmez).
# Çalıştırmak root ister:  sudo ~/araclar/perf_stats/bin/perf_stats
set -e
HEDEF="$HOME/araclar/perf_stats"
mkdir -p "$HEDEF/bin"
cp /opt/edgeai-gst-apps/scripts/perf_stats/ti_perfstats.cpp "$HEDEF/"
g++ -std=c++17 -O2 -DTARGET_CPU=A53 -DTARGET_OS=LINUX -DSOC_J722S \
    -I/usr/include/processor_sdk/vision_apps -I/usr/include/processor_sdk/app_utils -I/usr/include/edgeai-apps-utils \
    "$HEDEF/ti_perfstats.cpp" -o "$HEDEF/bin/perf_stats" -ltivision_apps -ledgeai-apps-utils -lpthread
echo "Hazır: sudo $HEDEF/bin/perf_stats"
