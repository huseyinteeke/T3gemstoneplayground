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

## 3) Kamerayla deneme: ASIL TEST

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

## 5) Deneme: iki C7x birlikte (isteğe bağlı)

Kartta 2 C7x var. Bu ayarla sağ el modeli 2. C7x'te, sol el modeli 1.'de **aynı anda** çalışır.
Bu özellik kartta henüz denenmedi: hata verirse sorun değil, hatayı gönder.
```bash
sudo KART_CEKIRDEK=2 python3 kart_calistir.py /dev/video0        # ~1 dk, Ctrl+C
cp sonuc_kart.txt sonuc_2c7x.txt
```

## 6) Geri gönderilecekler

- `sonuc_c7x.txt`, `sonuc_a53.txt`, (varsa) `sonuc_2c7x.txt`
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
