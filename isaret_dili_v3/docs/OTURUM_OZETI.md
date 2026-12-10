# Oturum özeti (10 Aralık 2026)

Dal: canli-v3-kart. Devir notu: docs/KART_DEVIR_NOTU.md. Tasarım ve ölçümler: docs/EL_BULUCU.md.

## Biten
- İskeletten bağımsız el bulucu (MediaPipe palm detection, `el_bulucu.py`, `avuc_hazirla.py`), takip ve iskelet
  yedeği. Kartta varsayılan; eski yol `--el-bulucu iskelet`, takipsiz `--takipsiz`.
- "hastane" çıkarıldı (19 kelime + isaret_yok). Veri: v2'nin şifresiz AUTSL klipleri (`v2_veri_bagla.py`).
- İşaretçi adı düzeltmesi (`ortak.isaretci_adi`): v2 klip adlarında ilk parça "train" çıkıyordu, gruplu CV bozuluyordu.
- Özellikler yeniden çıkarıldı, zaman modeli S5 ile yeniden eğitildi: AUTSL test 19 kelime 0,925, işaret olmayan
  0,792, genel 0,887 (önceki model 0,882 / 0,775 / 0,852). CV: S4 0,851, S5 0,855; eşik 0,5'te kaldı.
- zaman.onnx dışa aktarıldı, kalibrasyon (avuct), derleme 16 bit (29 04 25 20), taklit 50/50 aynı karar.
- avuc derlendi (8 bit, 144/144 düğüm, 29 04 25 20).

- Akşam: zaman modeli iyileştirildi (docs/IYILESTIRME.md): S6b (büyük model, veri çoğaltma) + kart kadrajıyla
  kesilmiş klipler. AUTSL test genel 0,953 (tam kadraj), 0,951 (kesilmiş); kart taklidi 50/50, 0,89 ms.

## Açık
1. Avuç bulucunun kart taklidi bitmedi (çok yavaş). PReLU uyarısının etkisi kartta denenecek (EL_BULUCU.md "Açık iş").
2. Kartta: `kart_tani.py` ile 80 kliplik ölçüm ve canlı kamerada yüze yakın el testi; kamerayı biraz uzaklaştırmak.
3. Not: bu zaman modeli yeni el kırpmasıyla eğitildi; `--el-bulucu iskelet` ile doğruluk düşer (eski model
   ~/isaret_v3_calisma/eski_model/ içinde, git geçmişinde de var).

PC'deki ara dosyalar (git dışı): ~/isaret_v3_calisma/ (ölçümler, CV çıktıları, betikler, eski model).
