# İşaret dili tanıma v3: kartta test

Türk İşaret Dili'nden 19 kelimeyi ve "işaret yok" durumunu videodan tanıyan final model. Eğitilmiş ağırlıklar,
ONNX dosyaları ve kart için derlenmiş modeller bu klasörde hazır: **eğitim ve derleme gerekmez.**
Model belgesi (FINAL_MODEL.md) ve bütün ölçümler sonraki güncellemede eklenecek; şimdilik özet aşağıda.

Kelimeler: selam, tesekkur, evet, hayir, tamam, yardim, ozur_dilemek, hoscakal, anne, baba, arkadas, ev, okul,
doktor, telefon, icmek, yemek, nasil, nerede ve isaret_yok ("hastane" 9 Aralık 2026'da çıkarıldı).

**El kırpması (10 Aralık 2026):** eller artık iskeletten bağımsız bir avuç bulucuyla (MediaPipe palm detection,
C7x_2'de iskeletten hemen sonra, ~4,7 ms) ve önceki karenin el noktalarıyla (takip) bulunur; iskeletin dirsekten
kurduğu kutu yalnız dirsek görünürken yedektir. Kamera yakınken (dirsekler kadraj dışında) eski yol elleri
kaybediyordu. Ayrıntı ve ölçümler: [docs/EL_BULUCU.md](docs/EL_BULUCU.md). Eski yol: `--el-bulucu iskelet`
(bu zaman modeli yeni yolla eğitildi; eski yolla doğruluk düşer).

## Kartta (T3 Gemstone O1)

### Yeni modelin kart testi (canli-v3-kart, 10 Aralık 2026)

Bu daldaki yenilikler: avuç bulucu (el kırpması, C7x_2) ve yeniden eğitilmiş zaman modeli (S6b, 19 kelime).
Kartta doğrulanacaklar: (a) 8 bit avuç bulucu eli buluyor mu (derlemede PReLU uyarısı vardı; PC'deki TIDL taklidi
bitmedi), (b) avuç bulucunun süresi ve kare hızı, (c) doğruluk (AUTSL klipleri ve gerçek kamera).

```bash
# 0) Güncelle ve kontrol et
cd ~/t3gemstoneplayground && git fetch origin && git checkout canli-v3-kart && git pull
cd isaret_dili_v3
dpkg -s t3-gem-o1-edgeai | grep Version                              # 11.0 olmalı
xxd -l 4 artifacts_16/zaman/subgraph_0_tidl_net.bin                   # 2904 2520
xxd -l 4 artifacts_16/avuc/subgraph_0_tidl_net.bin                    # 2904 2520

# 1) AUTSL etiketli klipler (8 Aralık ölçümünün kartta duran klasörü; önceki sonuç 72/80, 17,6 kare/s),
#    yeni yol (avuç bulucu + takip, varsayılan)
sudo python3 kart/kart_tani.py ~/kart_testi/etiketli --sonuc cikti/sonuc_avuc.json

# 2) Aynısı eski el kırpmasıyla (karşılaştırma; zaman modeli yeni yolla eğitildi, doğruluk biraz düşebilir)
sudo python3 kart/kart_tani.py ~/kart_testi/etiketli --el-bulucu iskelet --sonuc cikti/sonuc_iskelet.json

# 3) Kendi videoların (benim_testlerim/<kelime>/...)
sudo python3 kart/kart_tani.py benim_testlerim --sonuc cikti/sonuc_benim.json

# 4) Canlı kamera (önce kartta, sonra MacBook'ta izle.py; aşağıdaki "Canlı test" bölümü). Yüze yakın ve başın
#    üstündeki işaretleri, kameraya yakın dur (dirsekler kadraj dışında) ve normal uzaklıkta dene.
sudo python3 kart/canli.py "tcp://0.0.0.0:5000?listen=1" --kayit cikti/canli.csv
sudo python3 kart/canli.py "tcp://0.0.0.0:5000?listen=1" --el-bulucu iskelet --kayit cikti/canli_iskelet.csv
```

**Neye bakılır:** her çalıştırmanın son satırları: `El bulma (...)` (en az bir el bulunan kare ve el başına oran),
`Kare başına: ... (avuç X ms)` (beklenen ~5 ms), `... kare/s` (hedef ≥ 15) ve `Doğruluk`. 1. adımda el bulma
oranı 2. adımdakinden belirgin düşükse ya da ✗ satırlarında çok "isaret_yok" varsa 8 bit avuç bulucu bozuk demektir
(docs/EL_BULUCU.md, "Açık iş"); o zaman kartta `--el-bulucu iskelet` ile devam edilir.
PC'de aynı klipler (float, 10 Aralık): her sınıftan 1 AUTSL test klibi 19/20, el bulunan kare %95.

**Geri gönderilecekler:** 1-3. adımların son satırları ve `cikti/sonuc_*.json`; 4. adımın son satırları ve
`cikti/canli*.csv` (yüz içeren görüntü/video gönderme ya da commit etme).

Gereken: referans ortam, T3 Gemstone OS + t3-gem-o1-edgeai **11.0**. Modeller TI edgeai-tidl-tools 11_00_06_00 ile
derlendi; kartın Edge AI SDK sürümü 11.0 değilse derlenmiş dosyalar yüklenmez
(`dpkg -s t3-gem-o1-edgeai | grep Version` ile bakılır).

1. Repoyu al ve klasöre gir:

   ```bash
   git clone -b isaret-dili-final-model https://github.com/huseyinteeke/t3gemstoneplayground
   cd t3gemstoneplayground/isaret_dili_v3
   sudo pip3 install av==13.1.0
   ```

2. Test videolarını `benim_testlerim/<kelime>/` klasörlerine koy (.mp4, .mov, .avi, .mkv, .webm, .m4v). Klasör adı
   videonun doğru cevabıdır. İşaret yapılmayan videolar (bekleme, başka hareketler) `benim_testlerim/isaret_yok/`
   klasörüne. Her videoda tek işaret olsun; model videonun ortasındaki 2,1 saniyeye bakar.

   MacBook kamerasıyla: QuickTime Player → Dosya → Yeni Film Kaydı. Belden yukarısı ve iki el kadrajda olsun, kamera
   karşıdan baksın; işareti kaydın ortasında yap (kayıt 3-4 saniye). Photo Booth kaydı ayna gibi çevirebilir (sağ
   el sol görünür); QuickTime kaydı çevirmez. .mov dosyaları doğrudan okunur, karta USB ya da `scp` ile kopyala.

3. Çalıştır:

   ```bash
   sudo python3 kart/kart_tani.py benim_testlerim --sonuc cikti/sonuc.json
   ```

   Tek video için: `sudo python3 kart/kart_tani.py video.mp4`

4. **El kırpmasının hıza etkisi:** aynı komutu bir kez `--a53-kirpma` ile tekrarla. Bu, v2'deki gibi el kırpmasını
   A53'te yapar (doğruluk için değil, yalnız hız karşılaştırması için). İki çalıştırmanın "işlenen FPS" ve
   "el ... ms" satırları farkı gösterir.

5. İstersen hızlandırıcıların katkısı: `--arm` (ölçekleme VPAC yerine A53'te) ve `--cpu` (modeller C7x yerine A53'te).

6. Kelime videolarında çok sık "işaret yok" diyorsa: `--yok-kayma 1` (kelimeler daha az kaçırılır, başka hareketler
   daha sık kelime sanılır; AUTSL'deki etkisi aşağıdaki tabloda).

**Geri gönderilecekler:** ekrandaki son satırlar (doğruluk, kare başına süreler, işlenen FPS) ve `cikti/sonuc.json`;
4. adımı yaptıysan onun son satırları da.

Bilinen durumlar: VPAC kullanılamazsa uyarı verip ölçeklemeyi A53'te yapar (sonuc.json'a yazılır). AUTSL gibi
512×512 videolarda ölçekleme hiç gerekmez. İlk çalıştırmada modellerin yüklenmesi birkaç saniye sürer.

## Canlı test (MacBook kamerası → kart)

`canli.py` kameradan gelen görüntüyü kesintisiz işler: son 2,1 saniyeye saniyede 5 kez bakar. MacBook'taki
`izle.py` kamerayı açar, görüntüyü karta gönderir ve kartın sonuçlarını kendi görüntünün üzerine çizer: iskelet
noktaları (sarı), el kırpma kutuları ve el noktaları (mavi: sol, yeşil: sağ el; ince kutu: el bulunamadı), o anki
ilk 3 tahmin ve tanınan son kelime. Çizimler tam o karenin üzerindedir; görüntü gecikme kadar (ekranda yazar)
geriden gelir.

1. Kartın adresini öğren (kartta `hostname -I`, ör. `192.168.1.245`). MacBook ile kart aynı ağda olsun.
2. MacBook'ta bir kez (Terminal):

   ```bash
   brew install ffmpeg
   python3 -m venv ~/izle_env && ~/izle_env/bin/pip install opencv-python numpy
   cd ~ && curl -O https://raw.githubusercontent.com/huseyinteeke/t3gemstoneplayground/isaret-dili-final-model/isaret_dili_v3/izle.py
   ```
3. **Önce kartta** başlat, "Akış bekleniyor" yazısını bekle:

   ```bash
   sudo python3 kart/canli.py "tcp://0.0.0.0:5000?listen=1"
   ```

4. Sonra MacBook'ta (Terminal; adres kartınki):

   ```bash
   cd ~ && ~/izle_env/bin/python pc/izle.py 192.168.1.245
   ```

   macOS kamera izni sorarsa Terminal'e izin ver ve komutu tekrar çalıştır. Pencerede `q`: çıkış, `a`: ayna
   aç/kapa. `izle.py` kapanınca kartta `canli.py` yeni bağlantıyı bekler; yeniden başlatmak gerekmez.
5. Bitirince kartta Ctrl+C. Son satırlar işlenen FPS'i, yetişilemeyip atlanan kareleri ve kare başına süreleri
   yazar: **bunları geri gönder.**

Karta saniyede 15 kare, 640 piksel genişlikte gider (model görüntünün uzun kenarını zaten 512'ye küçültür); ekranda
kameranın tam çözünürlüğü görünür. Kartın durum satırındaki "akış gecikmesi" büyüyorsa görüntü ağda birikiyor demektir.
Ayarlar: kelimeler sık kaçırılıyorsa kartta `--yok-kayma 1`; yanlış kelime çok çıkıyorsa `--esik 0.7`. Çizimli kayıt
için `izle.py ... --kaydet izleme.mp4`. Karta takılı
USB kamerayla (çizim olmadan): `sudo python3 kart/canli.py /dev/video0`.

## Test videolarının üzerine çizim (kart sonuçları)

`kart_tani.py --kareler` her işlenen karenin iskeletini, el kutularını ve noktalarını, kartın o karedeki işleme
süresini ve zaman modelinin o anki ilk 3 tahminini (son 2,1 sn'lik pencere, 3 karede bir) bir JSON'a yazar.
`ciz_video.py` bunları bilgisayarda videoların üzerine çizer: kartta OpenCV gerekmez ve çizim FPS ölçümüne karışmaz.
Her videonun sonunda kartın kararı (DOGRU / YANLIS) 1,5 sn ekranda kalır.

1. Kartta, her kelimeden 1 video (21 video, yarım dakika kadar):

   ```bash
   sudo python3 kart/kart_tani.py ~/kart_testi/etiketli --orneklem 1 --kareler cikti/kareler.json
   ```

2. MacBook'ta (`izle.py` ile aynı klasöre indir; ortamı `izle.py`'ninki):

   ```bash
   cd ~ && curl -O https://raw.githubusercontent.com/huseyinteeke/t3gemstoneplayground/isaret-dili-final-model/isaret_dili_v3/ciz_video.py
   scp gemstone@192.168.1.245:~/t3gemstoneplayground/isaret_dili_v3/cikti/kareler.json ~/
   ~/izle_env/bin/python pc/ciz_video.py ~/kareler.json ~/Downloads/kart_testi/etiketli ~/kart_videolari
   ```

   İkinci yol, kartta kullanılan test klasörünün bilgisayardaki kopyası. Çıktı: her video için bir mp4 ve hepsi
   arka arkaya `hepsi.mp4` (15 FPS, gerçek hızında). Kendi videoların için de aynısı: `benim_testlerim`.

## Şimdiki sonuçlar (AUTSL test: eğitimde olmayan 6 işaretçi)

Son model (S6b, 10 Aralık 2026 akşamı): 3 modelin topluluğu, 200 dönem; el kırpması avuç bulucu + takip. Veri: v2'nin
AUTSL klipleri (19 kelime: 3021 klip; "işaret yok": 40 başka işaretten 640 klip), her klip iki kez: tam kadraj ve
kartın yakın kamerası gibi kesilmiş kadraj (`ozellik_cikar.py --kirp`: üstten ve ortadan, yüksekliğin %60-85'i;
dirsekler, bazen eller kadraj dışında). Ayrıntı: [docs/IYILESTIRME.md](docs/IYILESTIRME.md). Aynı test (306 kelime +
120 işaret olmayan klip), PC, float:

| Model | Test kadrajı | 19 kelime | Kelimeye "işaret yok" deme | İşaret olmayana "işaret yok" | Genel |
|---|---|:---:|:---:|:---:|:---:|
| **S6b (bu model)** | tam | **0,971** | %1,0 | **0,908** | **0,953** |
| **S6b (bu model)** | kesilmiş (kart gibi) | **0,977** | | **0,883** | **0,951** |
| S5 (sabahki model) | tam | 0,925 | %4,2 | 0,792 | 0,887 |
| S5 (sabahki model) | kesilmiş | 0,631 | %1,0 | 0,500 | 0,594 |
| Önceki v3 modeli (21 sınıf; hastane çıkışı atılarak) | tam | 0,882 | %10,1 | 0,775 | 0,852 |

Kesilmiş kadrajda eski modellerin 0,6'ya düşmesi kartın yakın kamerasındaki riski gösteriyor; kesilmiş kliplerle
eğitim bunu kapattı ve tam kadrajı da iyileştirdi. Model daha büyük (gizli 256, dört evrişim, genişleme 1-2-4-4) ve
veri çoğaltmalı (hız, ayna, afin, el düşürme, zaman maskesi, mixup); kartta 0,89 ms (önceki 0,22 ms).

Kart taklidinde (PC'de TIDL emülasyonu) zaman modeli float ile 50/50 aynı karar verdi (olasılık farkı en çok 0,004); TIDL 11_00_06_00, 42/43 düğüm C7x'te.

**Kartta ölçüm (önceki model ve eski el kırpması, 8 Aralık 2026).** AUTSL testinden 80 etiketli klip (kelime başına 3 + 20 işaret
olmayan; eğitimde olmayan işaretçiler):

| | Kart | PC (float) |
|---|:---:|:---:|
| Doğruluk | 72/80 = 0,900 (kelime 53/60, işaret yok 19/20) | 74/80 = 0,925 (55/60, 19/20) |
| İşlenen kare (`kart_tani.py`, dosya) | 17,6 kare/s | |
| İşlenen kare (`canli.py`, 38 s'lik video) | 17,2 FPS, atlanan kare 0 | |

Kare başına: ölçekleme (VPAC) 1,7 ms, iskelet (C7x_2) 43 ms, iki el (C7x_1; A53 payı 10 ms) 50 ms; ikisi aynı anda
çalıştığı için toplam 55 ms. Zaman modeli karar başına 4 ms. El modeli karışık hassasiyetlidir (kırpma ve çıkış
katmanları 16 bit, gövde 8 bit): tamamı 16 bitte el başına 48 ms ve kare başına 106 ms (8,8 kare/s) idi, doğruluk
aynı (72/80). Kırpma v2'deki gibi A53'te yapılsaydı kare başına 180 ms olurdu. Ayrıntı:
[artifacts_deneme/OKUBENI.md](artifacts_deneme/OKUBENI.md); ölçmek için `sudo python3 kart/hiz_olc.py`.

## PC'de (Windows ya da Ubuntu)

```bash
pip install av==13.1.0 onnxruntime numpy
python egitim/test_et.py benim_testlerim --json sonuc_float.json
```

Kartın nicemlenmiş modelleriyle tahmin (Ubuntu/WSL, TI ortamı): [docs/BENIOKU.md](docs/BENIOKU.md), "Hızlı test".

## Klasör

| Yol | İçerik |
|---|---|
| `kart_tani.py`, `canli.py`, `ortak.py`, `tanima.py`, `el_bulucu.py`, `avuc_hazirla.py` | Kartta çalışan kod (`canli.py`: kameradan canlı tanıma; `el_bulucu.py`: avuç bulucunun çözümü ve el kırpması) |
| `izle.py` | MacBook'ta: kamerayı karta gönderir, kartın sonuçlarını görüntünün üzerine çizer |
| `ciz_video.py` | Bilgisayarda: `kart_tani.py --kareler` sonuçlarını test videolarının üzerine çizer (mp4) |
| `hiz_olc.py` | Kartta modellerin süresini parça parça ölçer (kopyalama, C7x hesabı, A53 payı); video gerekmez |
| `onnx/` | zaman, el, iskelet modeli ve avuç bulucu (`avuc.onnx`) (ONNX; girişler NV12). `el_kirpik.onnx`: yalnız `--a53-kirpma` için |
| `artifacts_16/` | Kart için derlenmiş modeller (TIDL; zaman 16 bit, iskelet ve avuç 8 bit, el karışık: kırpma ve çıkış katmanları 16 bit, gövde 8 bit). Zaman modelinin son katmanı A53'te çalışır |
| `artifacts_deneme/` | Karşılaştırma için el modelinin 16 bit derlemesi (kartta 2,6 kat yavaş, aynı doğruluk) |
| `zaman_modeli.pt`, `siniflar.txt` | Eğitilmiş zaman modeli (PyTorch, 3 tohum; ONNX'te ortalamaları), sınıf sırası |
| `test_et.py`, `emule_et.py` | PC'de test ve kart taklidi |
| Diğer `.py` dosyaları | Veri, özellik çıkarma, eğitim, derleme ([docs/BENIOKU.md](docs/BENIOKU.md)) |
| `benim_testlerim/` | Test videoları buraya (git'e eklenmez, aşağıya bak) |

## Gizlilik

Repo herkese açık. Kendi test videolarınızda yüzünüz var: `benim_testlerim/` içindeki videolar `.gitignore` ile
dışarıda tutulur, karta USB ya da Drive ile kopyalayın. AUTSL'den hiçbir video, kare ya da özellik bu repoda yoktur
(lisans: [UCUNCU_TARAF.md](UCUNCU_TARAF.md)).
