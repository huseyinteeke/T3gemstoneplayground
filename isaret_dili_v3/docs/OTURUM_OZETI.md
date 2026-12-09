# Oturum özeti: el bulucu ve yeniden eğitim (dal `canli-v3-kart`)

Son güncelleme: 9 Aralık 2026, 22:00. Bir sonraki oturumda buradan devam edilir. Görev tanımı:
[KART_DEVIR_NOTU.md](KART_DEVIR_NOTU.md) (iskeletten bağımsız el bulucu, özellikleri yeniden çıkarma, yeniden eğitim,
derleme, aynı dala push). Ölçümler ve tasarım: [EL_BULUCU.md](EL_BULUCU.md). Yarışma teslimi 20 Aralık 2026 23:59.

## Kararlar (kullanıcıyla)
- **"hastane" tamamen çıkarıldı**: 19 kelime + `isaret_yok` = 20 sınıf (`ortak.KELIMELER`, `ortak.CIKARILAN`).
  Klipleri hiç kullanılmıyor (ne kelime ne "işaret yok" olarak).
- **Veri**: v2'nin şifresi açılmış AUTSL klipleri (`isaret_dili_v2/veri_autsl` ve `veri_autsl_diger`).
  `v2_veri_bagla.py` bunları `isaret_dili_v3/autsl/` düzenine sembolik bağlarla bağladı (secim.csv). 3021 kelime klibi
  (train 2336, val 376, test 306) ve 640 "işaret yok" klibi (400 / 120 / 120). v3'ün eski 1800 "işaret yok" klibi
  bu makinede yok (şifre gerekir); karşılaştırma aynı test setinde yapılacak.
- **El kırpması**: takip önce -> avuç bulucu -> (dirsek görünüyorsa) iskelet yedeği. Kartta varsayılan.
  `--el-bulucu iskelet` eski yol, `--takipsiz` yalnız avuç.
- **"El var" eşiği denemesi** isteniyor (0,5 / 0,4 / 0,3; egit.py'de S5e4, S5e3).
- Push: yeni model hazır olmadan push edilmez (yeni kod eski 21 sınıflı zaman.onnx'i açmaz; kartı kırar).

## Yapılanlar (kod, yerelde commit'li, push edilmedi)
- `avuc_hazirla.py` -> `onnx/avuc.onnx`: MediaPipe palm_detection_full + 640x640 NV12'den 192'ye küçültme (sabit
  matrisler), kanal Pad'leri 1x1 evrişime, PReLU eğimi [C,1,1], 4 ham çıkış.
- `el_bulucu.py`: çapalar, çözme, ağırlıklı NMS, ROI, sol/sağ eşleme, takip (`TAKIP_ESIK` 0,5, EL_VAR_ESIK'ten ayrı).
- `el_bulucu_olc.py`: eski/yeni yolu ölçer (`--kirp`, `--dirseksiz`, bölgeler: yüze yakın / yüz önü / baş üstü).
- `artifacts_16/avuc`: TIDL 11_00_06_00, başlık `29 04 25 20`, 1 alt grafik, 144/144 C7x, simülatör 4,7 ms.
- `tanima.py`: avuç modeli C7x_2'de iskeletten hemen sonra; `kart_tani.py`, `canli.py`, `canli_tani.py`, `test_et.py`
  bayrakları; `paketle.py` yeni dosyalar ve `avuc` modeli; `derle.py` "avuc" işi; `kalibrasyon_hazirla.py --avuc`.
- `ozellik_cikar.py`: yeni türler `avuc`, `avuct` (+ `--turler`, `--gpu`); `egit.py`: S5 (avuct, varsayılan),
  S5a (avuc), S5e4, S5e3; `--cv` artık `--tohumlar`'a uyuyor.
- `benim_testlerim/hastane` silindi; `autsl_indir.py` hastaneyi atıyor.

## Ölçüm özeti (ayrıntı EL_BULUCU.md)
Kart gibi koşul (kırpık kadraj + dirseksiz), elin kadrajda olduğu karelerde el bulma: eski 0,43 -> yeni **0,72**;
yüze yakın 0,53 -> **0,76**. Tüm el-karelerde 0,28 -> 0,52. AUTSL tam karede yüze yakın 0,69 -> 0,82.

## Durum: nerede kaldık
- **Özellik çıkarma BİTTİ** (21:55): 3658/3658 klip, `isaret_dili_v3/ozellik/` (191 MB, git'e girmez), bozuk yok.
  Türler q90 (eski iskelet kutusu), avuc, avuct. AUTSL tam karede "el var" >= 0,5 oranı: q90 0,838, avuct 0,814,
  avuc 0,797 (dirsekler kadrajdayken eski yol biraz önde: beklenen; kazanç dirsekler kadraj dışındayken).
  Yeniden çıkarmak gerekirse (ör. avuç eşiği değişirse): `rm -r ozellik` ve
  `~/venvs/ozellik_gpu/bin/python ozellik_cikar.py autsl ozellik --parca i/10 --turler q90,avuc,avuct --gpu`
  (i = 0..9; GPU işçisi ~1,2 GB; WSL 7,7 GB'ta en çok ~5 aynı anda; yönetici: `~/isaret_v3_calisma/betikler/yonetici2.py`).
- **Yapılmadı**: avuç bulucunun kart taklidi kontrolü (TIDL derlerken "PReLU ... Random bias will be generated" uyarısı
  verdi; gerçekten bozuyor mu bilinmiyor). Bellek azlığından iki kez öldürüldü; özellik çıkarma bitince tek başına:
  `source ~/ti_ortam.sh && python3 ~/isaret_v3_calisma/betikler/avuc_emu.py artifacts_16/avuc`
  (beklenen: skor logit farkı küçük, tespitler eşleşiyor, avuç noktası farkı birkaç px). Bozuksa: PReLU'yu
  Relu + Mul ile yazmak ya da o katmanları 16 bit yapmak denenir.

## Sıradaki işler
1. (Yapıldı) Özellikler 3658/3658, hatasız.
2. Kart taklidi kontrolü (yukarıda).
3. Çapraz doğrulama, 5 deney aynı anda (her biri tek çekirdek; ~50 dk):
   `for d in S4 S5 S5a S5e4 S5e3; do ~/venvs/ozellik_env/bin/python egit.py ozellik --deney $d --cv --tohumlar 0,1 --donem 60 > cv_$d.txt 2>&1 & done; wait`
   İlk çalıştırma her deney için `ozellik/_onbellek_*.pkl` kurar (aynı anda 5 süreç: bellek ~?, gerekirse 3+2).
4. En iyi deneyle son model: `python egit.py ozellik --deney <en iyi>` (3 tohum, 200 dönem, ~40 dk) ->
   `zaman_modeli.pt`; eşik 0,5 değilse `ortak.EL_VAR_ESIK`'i o değere çek (kart aynı eşiği kullanmalı).
   Eski model karşılaştırması: `python ~/isaret_v3_calisma/betikler/eski_olc.py ozellik ~/isaret_v3_calisma/eski_model/zaman_modeli.pt q90`
   (eski modelin hastane çıkışı atılır; aynı test setinde yeni modelin sonucuyla kıyasla).
5. `python disari_aktar.py` -> `onnx/zaman.onnx`, `siniflar.txt` (20 sınıf). Kalibrasyon:
   `python kalibrasyon_hazirla.py autsl ozellik --yalniz-zaman` (zaman örnekleri; `egit.veri_yukle` el türü q90'ı
   okuyor: avuct için düzeltmek gerekebilir!). Derleme: `source ~/ti_ortam.sh && python3 derle.py artifacts_16 16 zaman`,
   `xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin` -> `2904 2520`.
6. Kontrol: `python3 emule_et.py artifacts_16`; PC'de `test_et.py`.
7. README.md, docs/BENIOKU.md güncelle (19 kelime, yeni dosyalar, "Karta kopyala" listesine el_bulucu.py ve
   avuc_hazirla.py, `--el-bulucu`). Sonra commit + `git push origin canli-v3-kart`.
8. Kart tarafına not: kamerayı biraz uzaklaştırmak en büyük kazanç (eller kadraja girsin).

## Ortamlar ve dosyalar
- Eğitim/özellik: `~/venvs/ozellik_env` (CPU onnxruntime, torch). GPU özellik: `~/venvs/ozellik_gpu`
  (onnxruntime-gpu 1.23.2, `use_tf32: 0` şart: TF32 açıkken iskelet 5 px farklı). TFLite->ONNX: `~/venvs/tf_env`.
- TI: `source ~/ti_ortam.sh` (11_00_06_00). Kartın açtığı tek sürüm.
- Kalıcı çalışma klasörü (git dışı): `~/isaret_v3_calisma/` — `olcumler/` (ölçüm json/txt), `betikler/` (eski_olc.py,
  avuc_emu.py, yonetici2.py, boyut_dene.py), `eski_model/` (v3'ün eski 21 sınıflı zaman.onnx ve zaman_modeli.pt).
- Git dışı veri: `autsl/` (bağlar), `ozellik/`, `kalibrasyon/`, `onnx/ti/` (tflite ve ara onnx'ler).
- Dikkat: `pkill -f <ad>` kendi komut satırımızla da eşleşip kabuğu öldürüyor; PID ile `kill` kullan.
- WSL belleği: `.wslconfig` ile `memory=12GB` önerildi (kullanıcı sonra yapacak).
