# Kart tarafı devir notu (9 Aralık 2026)

Bu not, kartta (T3 Gemstone O1) canlı kamerayla yapılan çalışmayı ve bulguları PC/WSL tarafına aktarır. Yarışma teslimi:
**20 Aralık 2026 23:59**. Dal: `canli-v3-kart` (isaret-dili-final-model'in e0531a3 commit'inden).

## Kartta çalışan şey
- `canli_tani.py` (v3): IMX500 kamerası -> donanım ISP + MSC (512x384 NV12) -> 640x640 gri tuvale sol üste yerleştirme
  -> iskelet (C7x_2) + el kırpması/el modeli (C7x_1) -> zaman modeli. 15 FPS hedef, 32 kare, `isaret_yok` sınıfı.
  Tarayıcıdan izlenir (`sudo BIND=<kart-IP> python3 canli_tani.py`, port 8000): iskelet, el kutusu + 21 el noktası,
  olasılık çubukları. Seçenekler: `--esik`, `--yok-kayma`, `--kamera-fps`, `--bilek-esik`, `--el-var-esik`, `--el-yaz`,
  `--kaydet K` (canlı karelerin iskelet girişini `canli_kayit/`a yazar; YÜZ İÇERİR, repoya girmez).
- `kamera.py`: kamera kaynakları. IMX500 için TI'ın hazır ayarı (DCC) yok, IMX219'unki ödünç alınıyor. Onun renk matrisi
  (CCM) mavi kanalı kesiyordu (karelerin %54'ünde mavi=0); `birim_ccm_dcc` 4 CCM'yi birim matrisle değiştiren bir DCC
  kopyası üretir (dcc/, repoya girmez), beyaz dengesi yazılımda (`GriDunya`). ISP->MSC çıkışı NV21 gibi okunur.
- `poz_karsilastir.py`: kaydedilen canlı kareleri float iskelet modeliyle yeniden işler, karttaki (8 bit) sonuçla kıyaslar.

## Kart ölçümleri (v3, dal e0531a3 modelleriyle)
- Tüm modeller C7x'te, net başlıkları `29 04 25 20` (11_00_06_00). Kart dosya testi 6/6.
- Canlı: ~13,5-14,5 işlenen FPS (hedef 15); kare 55-86 ms (iskelet ~45, el 0-59: iki el görününce ağır). Kamera 17-30 FPS.
- Canlı tanıma iyi koşulda çalışıyor (YARDIM 0,97, EV 0,74-0,99, YEMEK 0,84); boşta `isaret_yok` 0,84-1,00.

## Çözülmemiş sorun: eller yüze yakınken el modeli kayboluyor
Ölçüm (canlı 30 kare, float vs kart iskelet): omuzlarda fark 5-6 piksel, bilekte ikisi de %17 görüyor -> **8 bit
nicemleme sorun değil, iskelet modeli de şaşırmıyor** (bilek güveni 0,86-0,96, avuç tabanında). Asıl neden:
- Kamera alçak/yakındı: omuzlar 384 piksellik görüntünün alt %15'inde (y 290-340), dirsek güveni tüm karelerde 0,01-0,14
  (dirsekler kadraj dışı). AUTSL'de dirsekler hep kadrajda.
- `ortak.el_kutulari` kutuyu dirsek->bilek yönünden kurar; dirsek yoksa omuz->bilek yedeğine düşer, iki nokta çok yakın
  olduğu için yön ve merkez yanlış, kutu avucun altında kalır, el modeli düşük skor verir.
- Sağ bilek (nokta 10) kadrajda olmadığı halde 0,2-0,37 güvenle uydurulabiliyor.
- `--bilek-esik 0.15 --el-var-esik 0.3` denemesi bunu düzeltmedi (kutu yanlış yerde; yumrukta el modeli skoru 0,05).

## Karar / yapılacak (WSL tarafı): iskeletten bağımsız EL BULUCU
MediaPipe palm detection (192x192) -> ONNX (NV12->RGB ön işlemle) -> TIDL 11_00_06_00 ile derle -> A53'te çapa çözme +
NMS -> el ROI (merkez, ölçek ~2,6x, y kaydırma -0,5, dönüş: bilek -> orta parmak tabanı yukarı) -> `ortak.el_kutulari`
yerine/yanında `el_kutulari_dedektor` (çıktı biçimi aynı: [sol, sağ] için (cx, cy, kenar, açı) | None). Sol/sağ: iskelet
bileğine en yakın, yoksa omuza göre konum (kamera aynalı DEĞİL: kişinin solu görüntünün sağında).
Sonra eğitim özellikleri yeni kırpmayla yeniden çıkarılmalı (el özellikleri kırpma kenarına bölünüyor), zaman modeli
yeniden eğitilip derlenmeli. Eski yol bayrakla kalsın. Ölçüt: AUTSL ayrılmış test doğruluğu düşmemeli, yüze yakın
ellerde "el bulunma oranı" artmalı. Dedektör ~10-15 ms'yi aşmamalı (iskeletle aynı çekirdekte, kare bütçesi 66 ms).

## Kurallar
- Kartın C7x yazılımı yalnızca TIDL 11_00_06_00 çıktısını açıyor (11_00_08_00 açılmaz). Her derlemeden sonra
  `xxd -l 4 .../subgraph_0_tidl_net.bin` -> `29 04 25 20`.
- Yüz içeren görüntü/video ve AUTSL videoları repoya girmez. `canli_kayit/`, `dcc/`, `vpac_kontrol.npz` .gitignore'da.
- Yarışma: çıkarım yalnızca kartta, çevrimdışı, 1800 s sınırı; 18 yaş altı veri yasak.

## Teslim paketi (başlamadı, en büyük risk)
`takimlar/<takım>/` (sablon'a göre; `paketle.py` kuruyor), `degerlendir.sh` -> `sonuc.json`, `model/indir.txt` (HF + SHA256),
README, lisanslar, `olcum/calistir.py` ile çevrimdışı deneme, demo videosu (30-90 s, kesintisiz).
`kart_tani.py` dosya modunda 17,6 kare/s (80 klip) ölçüldü; 1800 s bütçe içinde.
