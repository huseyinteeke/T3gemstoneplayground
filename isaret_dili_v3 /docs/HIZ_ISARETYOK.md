# Seyrek iskelet ve avuç bulucunun boş slota alınması

## Ne değişti
- **İskelet modeli iki karede bir** (`--iskelet-her 2`, varsayılan). Aradaki karede iskelet özelliği bir önceki
  karenin aynısı; eller her karede gerçek. Zaman modeli yine 15 FPS görür, yeniden eğitim gerekmez.
- **Avuç bulucu boş C7x_2'de** (`--el-bulucu iskelet_takip_avuc`, varsayılan). Eskiden iskeletin hemen ardından
  aynı çekirdekte çalışıyor, o kareyi ~114 ms'ye uzatıyordu (canlıda karelerin ~%6'sı). Şimdi iskeletsiz karede,
  ellerle (C7x_1) aynı anda çalışır; son iskeletli karenin bileklerine bakar.
- Eski davranış: `--iskelet-her 1 --el-bulucu iskelet_takip`.

## Neden
Hedef 15 FPS'te kare bütçesi 66,7 ms; iskelet ~48 ms ile en uzun iş. İki karede bir çalışınca C7x_2'nin yükü
yarıya iner, avuç bulucuya yer açılır ve 15 FPS'te pay oluşur.

## Ölçümler (PC, float)
AUTSL testi, S6b, avuç + takip özellikleri, iskelet ikinci karede doldurularak (benzetim):

| Dolgu | Tam kadraj | Kart kadrajı | İşaret yok reddi |
|---|---|---|---|
| Her karede iskelet | 0,971 | 0,974 | 0,650 |
| Bir öncekini tut (kodun yaptığı) | 0,967 | 0,971 | 0,643 |
| Ortalama (ara değer) | 0,974 | 0,971 | 0,652 |

Tam zincir (`egitim/test_et.py`, 10 video): `--iskelet-her 1` ve `2` aynı sonucu verdi (9/10), süre 221 s → 168 s.

## Dal iskelet-39-kelime
Bu kod `zaman-39-kelime` dalına birleştirildi; zaman modeli o dalın 40 sınıflı modeli (39 kelime + işaret yok).
Yukarıdaki tablo 20 sınıflı S6b ile ölçüldü. 40 sınıflı modelle tam zincir (`egitim/test_et.py`, PC, float,
10 AUTSL videosu): `--iskelet-her 1` ve `2` her videoda aynı sınıfı verdi (6 kelimenin 6'sı doğru), süre 125 s → 99 s.

## Açık
- **Kartta ölçülmedi.** Beklenen: ortalama ~16–18 FPS (hesap), avuçlu karelerde 114 ms'lik sıçrama yok.
  İlk denemede canlıda FPS'e, avuç bulucunun çalışma oranına ve takılma olup olmadığına bakılmalı
  ([SORUNLAR.md](SORUNLAR.md): avuç bulucu bir kez takılmıştı).
- "İşaret yok" sınıfını büyük olumsuz havuzla yeniden eğitmek yapılmadı.
