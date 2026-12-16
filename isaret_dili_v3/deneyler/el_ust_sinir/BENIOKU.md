# deneyler/el_ust_sinir — el modeli doğruluğun darboğazı mı? (11 Aralık 2026)

Karar deneyi. Kart kodunu ve modelleri değiştirmez. Veri (nokta dosyaları, sonuçlar) git dışında:
`~/isaret_v3_calisma/el_ust_sinir/`. Rapor: `RAPOR.md` (bu klasörde).

Soru: kart 7,5 FPS'e inerse C7x_1'de el modeline ~120 ms bütçe açılır. Daha büyük el modeli doğruluğu artırır mı?

## Betikler (isaret_dili_v3/ klasöründe çalıştırılır)

| Betik | Ortam | Ne yapar |
|---|---|---|
| `bozulma.py` | — | 15 FPS kareler (ozellik_cikar ile aynı seçim) ve bozulmalar: gurultu, bulanik, karanlik, hepsi, karma |
| `mp_cikar.py` | mediapipe 0.10.21 | MediaPipe Hands (complexity 1, video kipi, tam çözünürlük) noktaları -> `el_mp_*` (bizim biçim: q90 kırpma pikseli + fark; kutu takip kuralıyla, sol/sağ iskeletin bileğine göre) |
| `tani_cikar.py` | ozellik_env | Fark nereden: bizim el modeli MediaPipe kutusuyla (`mpq` 90°, `mpa` tam açı), kapsama maskeli `mpm`/`avm` |
| `incelt_cikar.py` | ozellik_env | İki geçişli el: birinci geçişin noktalarından yeni kutu, el modeli bir daha (`avr`, `q9r`) |
| `bozuk_cikar.py` | ozellik_gpu | `ozellik_cikar.py`'yi bozulmalı karelerle çalıştırır (test ya da `--bolum train,val --her k`) |
| `deney.py` | ozellik_env | S6b'yi verilen el türü ve FPS ile sıfırdan eğitir, testi tohum tohum kaydeder. 7,5 FPS: n=16, genişleme [1,1,2,2], kare sayılı çoğaltmalar yarıya. `--ek` eğitim havuzu, `--test-ek` bozulmalı testler |
| `kuyruk.sh` | — | `deney.py` hücrelerini aynı anda en çok E tane çalıştırır (RAM: eğitim başına ~1,3 GB) |
| `taban.py` | ozellik_env | Kayıtlı modeli (varsayılan `zaman_modeli.pt`) el türlerine göre ölçer: top-1, sınıf başına, karışıklık |
| `bozuk_olc.py` | ozellik_env | Kayıtlı hücre modellerini bozulmalı test klasörlerinde ölçer |
| `gurultu_tani.py` | ozellik_env | Gürültüde el modeli: kırpmadan önce yumuşatma işe yarar mı (kutular sabit) |
| `ozet.py` | ozellik_env | Sonuç tablosu: tohum ortalaması ± std, topluluk, kelime / işaret yok, makro F1 |
| `yol_olc.py` | ozellik_env | Karar ölçümü (RAPOR bölüm 7): kayıtlı modeli el yollarına (avuct, q90, iskt) ve kadrajlara göre ölçer: top-1, 19 kelime, işaret yok, makro F1, el bulma oranı. `iskt` (iskelet + takip, `cekirdek/el_bulucu.el_kutulari_iskelet_takip`) özellikleri `egitim/ozellik_cikar.py --turler q90,avuct,iskt` ile çıkarılır |

## Yeniden üretme

```bash
B=~/isaret_v3_calisma/el_ust_sinir
~/venvs/mp_env/bin/python deneyler/el_ust_sinir/mp_cikar.py ozellik $B/ozellik_mp --parca 0/3      # x3 süreç
~/venvs/ozellik_env/bin/python deneyler/el_ust_sinir/taban.py $B/ozellik_mp
PATH=~/venvs/ozellik_env/bin:$PATH deneyler/el_ust_sinir/kuyruk.sh $B/ozellik_mp $B/sonuc cuda 3 \
    avuct:15 q90:15 mp:15 avuct:7.5 q90:7.5 mp:7.5
~/venvs/ozellik_env/bin/python deneyler/el_ust_sinir/ozet.py $B/sonuc --sinif
# fark nereden / iki geçiş
~/venvs/ozellik_env/bin/python deneyler/el_ust_sinir/tani_cikar.py $B/ozellik_mp $B/ozellik_tani --parca 0/2
~/venvs/ozellik_env/bin/python deneyler/el_ust_sinir/incelt_cikar.py $B/ozellik_tani $B/ozellik_incelt --parca 0/2
# bozulmalı test
~/venvs/ozellik_gpu/bin/python deneyler/el_ust_sinir/bozuk_cikar.py gurultu $B/bozuk_ham_gurultu
~/venvs/mp_env/bin/python deneyler/el_ust_sinir/mp_cikar.py $B/bozuk_ham_gurultu $B/bozuk_gurultu --bozulma gurultu
~/venvs/ozellik_env/bin/python deneyler/el_ust_sinir/bozuk_olc.py $B/olc1 temiz=$B/ozellik_mp gurultu=$B/bozuk_gurultu
```

MediaPipe ortamı: `python -m venv ~/venvs/mp_env && ~/venvs/mp_env/bin/pip install mediapipe==0.10.21 "numpy<2" av`
(0.10.14 PyPI'da yok; 0.10.30 ve sonrasında `solutions` arayüzü kaldırıldı).
