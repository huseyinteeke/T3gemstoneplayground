#!/bin/bash
# kuyruk.sh — el üst sınır deneyinin eğitimleri, aynı anda en çok E tane (RAM: eğitim başına ~1 GB).
# Kullanım: deneyler/el_ust_sinir/kuyruk.sh <özellik> <sonuç klasörü> <cihaz> <E> el:fps [el:fps ...]
# Ortam: EGITIM_EK (deney.py --ek), TEST_EK (deney.py --test-ek), TOHUMLAR (varsayılan 0,1,2), EK (dosya adı eki, ör. __b: ek tohumlar ayrı dosyaya; ozet.py birleştirir)
# Örnek:    deneyler/el_ust_sinir/kuyruk.sh ozellik_mp sonuc cuda 2 mp:15 avuct:15 q90:15 mp:7.5 avuct:7.5 q90:7.5
cd "$(dirname "$0")/../.." || exit 1
OZ=$1; SON=$2; CIHAZ=$3; E=$4; shift 4
mkdir -p "$SON"
for h in "$@"; do
  el=${h%%:*}; fps=${h##*:}
  while [ "$(jobs -rp | wc -l)" -ge "$E" ]; do sleep 20; done
  [ -f "$SON/${el}_${fps}${EK}.npz" ] && continue
  OMP_NUM_THREADS=1 nice -n 10 python deneyler/el_ust_sinir/deney.py "$OZ" --el "$el" --fps "$fps" \
    --tohumlar ${TOHUMLAR:-0,1,2} --cihaz "$CIHAZ" --cikti "$SON/${el}_${fps}${EK}.npz" ${TEST_EK:+--test-ek $TEST_EK} ${EGITIM_EK:+--ek $EGITIM_EK} \
    > "$SON/${el}_${fps}${EK}.txt" 2>&1 &
  sleep 5
done
wait
echo bitti
