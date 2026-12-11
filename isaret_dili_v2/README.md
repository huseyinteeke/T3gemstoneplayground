# İşaret dili tanıma v2 hattı: AUTSL (arşiv)

> **Bu dal arşivdir.** Şimdiki sürüm `canli-v3-kart` dalındaki `isaret_dili_v3/` (19 kelime + "işaret yok",
> avuç bulucu, model içi el kırpması, 15 FPS; AUTSL testinde 0,953). Bu klasör, v2'nin zincirinin (iskelet + el
> noktaları + zaman modeli, 7,5 FPS) Türk İşaret Dili'ne (AUTSL) taşındığı ara aşamadır. `live-AUTSL` (kamera
> ayarları) ve `streaming` (H.264 yayını) dalları burada birleştirildi.

## Ne var

- **Sınıflar:** 20 AUTSL kelimesi + `diger` (selam, tesekkur, evet, hayir, tamam, yardim, ozur_dilemek, hoscakal,
  anne, baba, arkadas, ev, okul, doktor, hastane, telefon, icmek, yemek, nasil, nerede).
- **Zincir:** iskelet (TI YOLOX-s-pose-ti-lite, C7x) + el noktaları (MediaPipe, C7x; el kırpması A53'te numpy) +
  zaman modeli (16 kare, 7,5 FPS ≈ 2,1 s).
- **Son zaman modeli** (5960a8a): "işaret yok" pencereleri ve el düşürmeyle; train + val, 150 dönem.
  AUTSL ayrılmış test (443 klip): orta pencere 0,833, son pencere 0,849; boşta yanlış alarm %22 → %3,0.
  Kart taklidi 16 bit 0,835 / 0,849, 8 bit 0,835 / 0,851. Derleme TIDL 11_00_06_00 (başlık `29 04 25 20`).
- **Canlı kamera:** IMX500 (ISP + MSC hattı, IMX219 DCC'sinin birim CCM'li kopyası), tarayıcıda MJPEG ya da VPU ile
  H.264 yayını.
- **Rapor:** [docs/AUTSL_Egitim_Raporu.pdf](docs/AUTSL_Egitim_Raporu.pdf) (veri, eğitim, parametre taraması,
  derleme, kart uyumluluğu); `docs/autsl_rapor/rapor_olustur.py` raporu sonuç dosyalarından üretir.

Daha eski belgeler ASL dönemine aittir (beş ASL kelimesi: computer, drink, go, help, who):
[FINAL_MODEL.md](FINAL_MODEL.md), [Final_Model.pdf](Final_Model.pdf), [docs/SONUCLAR.md](docs/SONUCLAR.md)
(v1 → v2 kararlarının etkisi; ör. 7,5 ile 15 FPS arasında anlamlı fark yok), [docs/BENIOKU.md](docs/BENIOKU.md)
(geliştirici kılavuzu; komutlar bu klasörde de geçerli).

## Kartta (T3 Gemstone O1)

Gereken: T3 Gemstone OS + `t3-gem-o1-edgeai` 11.0; modeller TIDL 11_00_06_00 ile derlendi.

```bash
cd isaret_dili_v2
sudo pip3 install av==13.1.0
sudo python3 kart_tani.py benim_testlerim --onnx onnx --artifacts artifacts_16 --sonuc cikti/sonuc.json
```

Test videoları `benim_testlerim/<kelime>/` klasörlerine (klasör adı doğru cevaptır; videolar git'e girmez).
`--arm`: ölçekleme A53'te, `--cpu`: modeller A53'te (hızlandırıcıların katkısı).

## Canlı kamera (`canli_tani.py`)

Kameradan canlı tanıma; görüntü (iskelet, kelime, olasılıklar) iki yoldan biriyle izlenir:

| `--yayin` | Nasıl | Nerede sıkıştırılır | İzleme |
|---|---|---|---|
| `mjpeg` (varsayılan) | Kartta HTTP sunucusu, JPEG kareler | A53 (OpenCV) | Tarayıcı: `http://<kart-IP>:8000` |
| `h264` | H.264, MPEG-TS (ya da RTP) üzerinden UDP ile PC'ye | **VPU** (donanım kodlayıcı, `v4l2h264enc`) | PC'de `pc_izleyici/view.cmd` ya da ffplay |

H.264 yolunda çizim doğrudan NV12 karede yapılır (RGB dönüşümü ve JPEG yok) ve sıkıştırma VPU'ya geçer; kart
üzerinde MP4 kaydı da alınabilir (demo videosu için).

### H.264 ile çalıştırma

PC ile kart Ethernet'le bağlı, PC'de Windows İnternet Bağlantısı Paylaşımı açık varsayılır (PC `192.168.137.1`).

1. **PC, bir kez (yönetici PowerShell):** güvenlik duvarı kartın UDP paketlerini geçirsin.

   ```powershell
   New-NetFirewallRule -DisplayName "O1 video" -Direction Inbound -Protocol UDP -LocalPort 5000-5001 -Action Allow -Profile Any
   ```

2. **Kart, bir kez:** kodlayıcıyı ve denetim adlarını kontrol et.

   ```bash
   sudo su
   source /opt/t3-edgeai-env
   gst-inspect-1.0 v4l2h264enc | head -5
   for e in h264parse mpegtsmux rtph264pay udpsink mp4mux; do gst-inspect-1.0 $e >/dev/null 2>&1 && echo "$e var" || echo "$e YOK"; done
   v4l2-ctl --list-devices                     # kodlayıcı: "wave5" ya da "...enc" adlı /dev/videoN
   v4l2-ctl -d /dev/videoN --list-ctrls | grep -iE 'gop|bitrate|rate_control|i_frame'
   ```

   Varsayılan ayar şu denetimleri kullanır: `frame_level_rate_control_enable`, `video_bitrate`, `video_gop_size`,
   `h264_i_frame_period`. Listede olmayan varsa 5. adıma bak. `mpegtsmux YOK` ise (gstreamer1.0-plugins-bad
   kurulu değil) `--mux rtp` kullan ve PC'de `view.cmd -Rtp` ile izle; `mp4mux YOK` ise `--kayit` çalışmaz.

3. **PC:** izleyiciyi aç: `pc_izleyici/view.cmd` (`pc-viewer` dalı; FFmpeg'i kendisi kurar, güvenlik duvarı
   kuralını da önerir). İzleyici yoksa doğrudan ffplay (`winget install Gyan.FFmpeg`):

   ```powershell
   ffplay -fflags nobuffer -flags low_delay -framedrop -an udp://@:5000
   ```

   RTP için `view.cmd -Rtp`, kayıtla izlemek için `record.cmd`, görüntü gelmiyorsa `check.cmd` (adresler, güvenlik
   duvarı, port).

4. **Kart:** önce kodlayıcıyı tek başına dene (PC'de renk çubukları görünmeli), sonra uygulamayı çalıştır.

   ```bash
   gst-launch-1.0 videotestsrc is-live=true ! video/x-raw,format=NV12,width=640,height=480,framerate=30/1 ! \
     v4l2h264enc ! h264parse config-interval=-1 ! mpegtsmux alignment=7 ! udpsink host=192.168.137.1 port=5000 sync=false

   cd isaret_dili_v2
   python3 canli_tani.py --yayin h264 --host 192.168.137.1
   python3 canli_tani.py --yayin h264 --host 192.168.137.1 --kayit /home/gemstone/demo.mp4   # + kartta kayıt
   ```

   Kayıtta Ctrl+C ile durdur (MP4 ancak öyle kapanır). `--host` verilmezse SSH oturumunun geldiği adres denenir;
   `sudo su` içinde bulunamayabilir, açıkça vermek daha güvenli.

5. **Kodlayıcı denetimleri tutmazsa:** `--kodlayici-ayar ""` kodlayıcının kendi varsayılanlarını kullanır (anahtar
   kareler seyrek olabilir: PC'nin görüntüyü yakalaması gecikir). Kendi ayarın için:
   `--kodlayici-ayar 'extra-controls="controls,video_gop_size=30"'`.

Diğer seçenekler: `--udp-port` (5000), `--mux ts|rtp`, `--bitrate` (kbit/s, 4000). Anahtar kare aralığı kaynağın
hızına göre 1 s'dir (ISP yolu 30, CPU yolu ~8, video dosyası kendi FPS'i).

**PC'de denemek (kart olmadan):** GStreamer'ın good/bad/ugly eklentileri kuruluysa yazılım kodlayıcıyla aynı kod
çalışır: `python3 canli_tani.py --kaynak video.mp4 --cpu --arm --yayin h264 --host 127.0.0.1 --kodlayici x264enc`.

**Geri gönderilecekler:** `H.264 yayını: ...` satırı, varsa `UYARI` satırları, 10 saniyelik `işlenen FPS` satırı ve
iki yolun A53 yükü:

```bash
time python3 canli_tani.py --yayin mjpeg --sure 60
time python3 canli_tani.py --yayin h264 --host 192.168.137.1 --sure 60
```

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
| `canli_tani.py`, `kamera.py`, `h264_yayin.py` | Canlı kamera: tanıma, kamera kaynakları, H.264 yayını |
| `onnx/` | zaman, el ve iskelet modeli (ONNX; girişler NV12) |
| `artifacts_16/`, `artifacts_8/` | Kart için derlenmiş modeller (TIDL 11_00_06_00; `_8`: zaman modeli INT8). `nicem_test.json`: kart taklidi doğruluğu |
| `zaman_modeli.pt`, `siniflar.txt` | Eğitilmiş zaman modeli (PyTorch), sınıf sırası |
| `test_et.py`, `poz_doldur.py`, `emule_et.py` | PC'de test ve kart taklidi |
| Diğer `.py` dosyaları | Veri, özellik çıkarma, eğitim, derleme ([docs/BENIOKU.md](docs/BENIOKU.md)) |
| `benim_testlerim/` | Test videoları buraya (git'e eklenmez, aşağıya bak) |
| `docs/` | Ayrıntılı kılavuz, ölçümler, AUTSL raporu, görseller |
| `autsl_indir.py`, `kopya_bul.py`, `kopyalar.json`, `haric.json` | AUTSL indirme; aynı videonun kopyalarını bulma (gruplu bölmede kullanılır) |
| `parametre_tara.py`, `tarama.jsonl` | Parametre taraması ve sonuçları (raporda) |
| `egitim_cikti.txt`, `egitim_sonuc.json`, `derle_cikti_*bit.txt` | Son eğitimin ve derlemenin çıktıları (raporda) |
| `nicem_test.py`, `vpac_kontrol.py`, `eski.py` | Nicemleme testi, VPAC kontrolü, v1 modeliyle karşılaştırma |

**Videolar git'e eklenmez:** repo herkese açık ve test videolarında yüz var (kişisel veri).
`benim_testlerim/.gitignore` video dosyalarını yok sayar; videoları karta USB ya da Drive ile kopyalayın.
