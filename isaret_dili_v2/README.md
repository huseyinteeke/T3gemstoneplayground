# İşaret dili tanıma v2: kartta test

Beş ASL kelimesini (computer, drink, go, help, who) videodan tanıyan final model. Eğitilmiş ağırlıklar, ONNX
dosyaları ve kart için derlenmiş modeller bu klasörde hazır: **eğitim ve derleme gerekmez.**
Modelin özeti ve sonuçları: [FINAL_MODEL.md](FINAL_MODEL.md) (PDF: [Final_Model.pdf](Final_Model.pdf)).

## Kartta (T3 Gemstone O1)

Gereken: referans ortam, T3 Gemstone OS + t3-gem-o1-edgeai **11.0**. Modeller TI edgeai-tidl-tools 11_00_06_00 ile
derlendi; kartın Edge AI SDK sürümü 11.0 değilse derlenmiş dosyalar yüklenmez.

1. Repoyu al ve klasöre gir:

   ```bash
   git clone -b isaret-dili-final-model https://github.com/huseyinteeke/t3gemstoneplayground
   cd t3gemstoneplayground/isaret_dili_v2
   pip3 install av==13.1.0
   ```

2. Test videolarını `benim_testlerim/<kelime>/` klasörlerine koy (`computer`, `drink`, `go`, `help`, `who`;
   .mp4, .mov, .avi, .mkv, .webm, .m4v). Klasör adı videonun doğru cevabıdır.

3. Çalıştır:

   ```bash
   sudo python3 kart_tani.py benim_testlerim --onnx onnx --artifacts artifacts_16 --sonuc cikti/sonuc.json
   ```

   Tek video için: `sudo python3 kart_tani.py video.mp4 --onnx onnx --artifacts artifacts_16`

4. Hızlandırıcıların katkısını görmek için aynı komutu bir kez `--arm` (ölçekleme VPAC yerine A53'te) ve bir kez
   `--cpu` (modeller C7x yerine A53'te) ile tekrarla.

**Geri gönderilecekler:** ekrandaki son satırlar (doğruluk, kare başına süreler, işlenen FPS, VPAC'ın eğitimdeki
taklitle farkı) ve `cikti/sonuc.json`.

Bilinen durumlar: VPAC kullanılamazsa uyarı verip ölçeklemeyi A53'te yapar (sonuc.json'a yazılır). İlk çalıştırmada
modellerin yüklenmesi birkaç saniye sürer.

## PC'de (Windows ya da Ubuntu)

```bash
pip install av==13.1.0 onnxruntime numpy
python test_et.py benim_testlerim --poz-onbellek poz_float.pkl --json sonuc_float.json
```

Kartın nicemlenmiş modelleriyle tahmin (Ubuntu/WSL, TI ortamı) ve eski modelle karşılaştırma:
[docs/BENIOKU.md](docs/BENIOKU.md), "Hızlı test" bölümü.

## Klasör

| Yol | İçerik |
|---|---|
| `kart_tani.py`, `ortak.py`, `tanima.py` | Kartta çalışan kod |
| `onnx/` | zaman, el ve iskelet modeli (ONNX; girişler NV12) |
| `artifacts_16/` | Kart için derlenmiş modeller (TIDL; zaman ve el 16 bit, iskelet 8 bit) |
| `zaman_modeli.pt`, `siniflar.txt` | Eğitilmiş zaman modeli (PyTorch), sınıf sırası |
| `test_et.py`, `poz_doldur.py`, `emule_et.py` | PC'de test ve kart taklidi |
| Diğer `.py` dosyaları | Veri, özellik çıkarma, eğitim, derleme ([docs/BENIOKU.md](docs/BENIOKU.md)) |
| `benim_testlerim/` | Test videoları buraya (git'e eklenmez, aşağıya bak) |
| `docs/` | Ayrıntılı kılavuz, bütün ölçümler, belge görselleri |

**Videolar git'e eklenmez:** repo herkese açık ve test videolarında yüz var (kişisel veri).
`benim_testlerim/.gitignore` video dosyalarını yok sayar; videoları karta USB ya da Drive ile kopyalayın.
