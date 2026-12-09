# Kartta çalıştırma talimatı (T3 Gemstone O1)

Bu dal, Türk İşaret Dili tanıma zincirini kartta **tamamen C7x hızlandırıcıda** çalıştırır ve
**her modelin süresini ölçer**. Senden istenen: aşağıdaki adımları yapıp `sonuc_kart.txt`
dosyalarını geri göndermen.

Toplam süre: ~15-20 dakika.

---

## 0) Kısaca ne çalışıyor?

```
kamera görüntüsü -> vücut bulucu -> vücut noktaları -> el düzeltici -> el noktaları -> işaret modeli -> kelime
                    (5 model de C7x'te, 8 bit)                                         (20 kelime + "işaret yok")
```
A53 işlemci sadece kırpma ve hesap yapar. Program açılışta her modelin nerede çalıştığını yazar.

---

## 1) Dalı karta çek

```bash
git clone -b isaret_dili_mediapipe https://github.com/huseyinteeke/T3gemstoneplayground.git isaret
cd isaret
```
(Repo zaten kartta varsa: `git fetch && git checkout isaret_dili_mediapipe && git pull`)

## 2) Gerekenleri kontrol et

```bash
python3 -c "import onnxruntime as o, cv2, numpy; print(o.get_available_providers())"
```
Listede **`TIDLExecutionProvider`** görünmeli. Görünmüyorsa veya hata verirse çıktıyı gönder.

Derleme dosyaları **TIDL araçları 11_00_06_00** (SDK **11.0** ailesi) ile üretildi. Kartın SDK'sı
11.0 değilse (ör. 8.x / 9.x / 10.x) dosyalar **açılmaz**. Önce sürümü kontrol et ve çıktıyı gönder:
```bash
cat /etc/os-release; ls /opt
strings /usr/lib/libvx_tidl_rt.so* 2>/dev/null | grep -m3 -E "1[01]_0|0[89]_0"
```
Sürüm 11.0 değilse dur, çıktıyı gönder: dosyalar o sürüme göre yeniden derlenecek.

## 3a) IMX500 kamerası (T3 Gemstone'un kendi kamerası) ile canlı: `canli_mp.py`

IMX500 ham RAW10 verir, OpenCV açamaz: bu kamerayla `kart_calistir.py` görüntü alamaz. Hüseyin'in donanım
ISP hattıyla (`kamera.py`) aynı zinciri çalıştıran `canli_mp.py` kullanılır; görüntü tarayıcıdan izlenir:
```bash
sudo BIND=<kart-IP> python3 canli_mp.py              # tarayıcı: http://<kart-IP>:8000 , Ctrl+C ile çık
```
Konsola her 30 karede `[bulucu] en yüksek puan ...` ve `[tani] vucut ...` yazar. **Bu satırları gönder.**
İlk 90 karenin 3'ü `canli_mp_kayit/kare0030.npy` vb. olarak kaydedilir (yüz içerir, repoya koyma):
bu dosyaları Mert'e **elden** (USB/özel mesaj) ilet; PC'de aynı karelerle sorun ayrılacak.

Duruş: kameradan ~1,5-2 m uzakta, belden yukarısı ve **iki dirsek kadrajda** (eğitim videoları böyle).

## 3) Kamerayla deneme: USB kamera (OpenCV açabiliyorsa)

```bash
ls /dev/video*                                    # kamera numarasını bul
sudo python3 kart_calistir.py /dev/video0         # Ctrl+C ile durdur
cp sonuc_kart.txt sonuc_c7x.txt
```
- Açılışta 5 satır yazar: her model için `TIDLExecutionProvider` görmelisin (= C7x).
- Ekrana saniyede ~4 kez tahmin yazar: `SELAM`, `ANNE` gibi bir kelime ya da `-` (işaret yok).
- Kameranın önünde ~1 dakika dur: biraz el sallayıp birkaç işaret dene, sonra Ctrl+C.
- Çıkarken hız raporu yazar (her modelin ms süresi, FPS).

(`sudo`: TIDL kartta genelde yönetici izni ister. `sudo`'suz çalışıyorsa sorun yok.)

## 4) Karşılaştırma: hızlandırıcı OLMADAN (sadece A53)

Aynı programı C7x'i kapatarak çalıştır. Proje için "hızlandırıcı ne kazandırdı?" sorusunun cevabı bu.
```bash
sudo KART_SAGLAYICI=cpu python3 kart_calistir.py /dev/video0     # ~30 sn yeter, Ctrl+C
cp sonuc_kart.txt sonuc_a53.txt
```
Yavaş olması normal.

## 5) Geri gönderilecekler

- `sonuc_c7x.txt`, `sonuc_a53.txt`
- Hata olan adımda ekrandaki son ~30 satır
- Varsa kısa not: kamera nasıl, tahminler mantıklı mıydı, kaç FPS gördün

**Lütfen repoya video, fotoğraf veya sonuç dosyası ekleme / commitleme.** `.gitignore` bunları zaten dışarıda tutuyor.

---

### Videolarla deneme (sadece Mert video gönderirse)

Videolar yüz içerdiği için repoda değil. Mert ayrıca gönderirse:
```bash
sudo python3 kart_calistir.py <video_klasoru>          # klasör düzeni: <klasör>/<kelime>/<video>.mp4
```
Doğruluk + hız yazar. Deneme bitince videoları sil.

---

## Sorun giderme: ekranda hep `-` (işaret yok) yazıyorsa

Tanı moduyla çalıştır. Program her saniye kameranın, kişinin ve ellerin durumunu yazar:
```bash
sudo python3 kart_calistir.py /dev/video0 --tani --kare-kaydet
```
Kameranın önünde ~20 saniye dur: önce ellerin aşağıda, sonra birkaç işaret yap. Ctrl+C ile çık.
**Gönderilecekler:** açılıştaki ilk ~10 satır (modellerin nerede çalıştığı) + `[tanı ...]` satırları
(hepsi `sonuc_kart.txt` içinde de var).

`[tanı]` satırını okumak:
| Alan | Normal | Sorun varsa |
|---|---|---|
| `görüntü (H, W, 3) uint8` | 3 kanallı renkli görüntü | 2 boyutlu ya da garip boyut: kamera biçimi yanlış |
| `ort. R/G/B` | üçü de ~60-200 arası | biri ~0 ya da hepsi ~0: renk/kamera sorunu, görüntü siyah |
| `kişi bulunan kare` | ~%100 | ~%0: vücut modeli kimseyi görmüyor |
| `bilek` | 0,5 üstü (eller kadrajdayken) | ~0: eller/dirsekler kadraj dışında, kamerayı uzaklaştır |
| `el bulunan` | eller kadrajdayken yüksek | ~%0: el modeli elleri bulamıyor |

`kamera_ornek.jpg`: 3. saniyedeki kare, kameranın ne gördüğünü kontrol etmek için. **Yüz içerir:
repoya koyma, paylaşma; bakıp sil.** (Kendinin olduğu, kadrajda belden yukarısı ve iki kolun
dirsekleriyle göründüğü bir duruş en iyisi.)

## Sorun giderme: modeller C7x'te değil CPU'da çalışıyorsa

Açılışta `!!! UYARI` satırları sebebi yazar. Ayrıca şunların çıktısını gönder:
```bash
python3 -c "import onnxruntime as o; print(o.__version__, o.__file__, o.get_available_providers())"
sudo python3 -c "import onnxruntime as o; print(o.__version__, o.__file__, o.get_available_providers())"
pip3 list 2>/dev/null | grep -i onnx
ls /usr/lib | grep -i -E "tidl|vx_"
xxd -l 4 tidl_kart/pose_detector/subgraph_0_tidl_net.bin        # 2904 2520 olmalı
```
- İki `python3` satırı farklı yol ya da sağlayıcı gösteriyorsa: `sudo` başka bir Python/onnxruntime kullanıyor.
- `pip3 list`'te `onnxruntime` görünüyorsa ve sağlayıcılarda `TIDLExecutionProvider` yoksa: pip'ten kurulmuş
  normal sürüm TI'ınkini gölgeliyor. `pip3 uninstall onnxruntime` ile kaldırınca TI'ın sürümü devreye girer
  (önce çıktıyı gönder, birlikte karar verelim).
