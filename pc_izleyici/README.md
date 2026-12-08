# PC izleyici (O1 görüntü akışı)

T3 Gemstone O1 kartının canlı görüntüsünü Windows'ta izler: H.264, Ethernet üzerinden, UDP 5000'de MPEG-TS ya da
RTP. Kart olmadan denemek için kart taklidi (aynı biçimde sentetik akış) de içerir.

Gereken: Windows 10 ya da 11. Önceden kurulacak bir şey yok: ilk çalıştırmada betikler FFmpeg'i yalnızca bu
kullanıcı için kurmayı önerir (winget; winget yoksa taşınabilir indirme). Yönetici izni yalnızca bir kez, güvenlik
duvarı kuralı için gerekir.

## Hızlı başlangıç

| Çift tıkla | Ne yapar |
|---|---|
| `demo.cmd` | Kart gerekmez: kart taklidi akış + izleyici. Pencereyi kapatınca ikisi de durur. |
| `view.cmd` | Kartın akışını canlı izle (`q` / `Esc` kapatır). İlk çalıştırmada güvenlik duvarı kuralını eklemeyi önerir. |
| `record.cmd` | Canlı izle + kayıpsız kayıt: `recordings\o1_<tarih>_<saat>.mp4`, pencere kapanınca kaydedilir. |
| `check.cmd` | Pencere yok: görüntü geliyor mu? FPS, çözünürlük, PC adresleri, güvenlik duvarı ve port durumu. |
| `setup_firewall.cmd` | Bir kez: gelen UDP 5000-5001'e izin ver (yönetici izni ister). |

Seçenekler terminalden eklenir, ör. `view.cmd -Rtp`, `view.cmd -Port 5001`, `demo.cmd -Pattern life`
(`colors`, `life`, `bars`, `test`).

## Kartla

1. PC ile kartı bağla (aşağıda), sonra izleyiciyi aç: `view.cmd`.
2. Kartta, root olarak ve Edge AI ortamı yüklüyken (`sudo su`, `source /opt/t3-edgeai-env`) akışı başlat:
   - Canlı tanıma, görüntü kartın donanım H.264 kodlayıcısıyla (VPU) gelir: `isaret_dili_v2` klasöründe
     `python3 canli_tani.py --yayin h264 --host <PC-IP>` (ayrıntı: `isaret_dili_v2/README.md`, "Canlı kamera";
     `streaming` dalında).
   - Yalnızca kodlayıcı ve ağ denemesi (renk çubukları, uygulama gerekmez):

     ```bash
     gst-launch-1.0 videotestsrc is-live=true ! video/x-raw,format=NV12,width=640,height=480,framerate=30/1 ! \
       v4l2h264enc ! h264parse config-interval=-1 ! mpegtsmux alignment=7 ! udpsink host=<PC-IP> port=5000 sync=false
     ```

   İnternet Bağlantısı Paylaşımı ile `<PC-IP>` = `192.168.137.1`.
3. Görüntü bir sonraki anahtar karede belirir (en geç ~1 s).

## Kartı bağlama

PC ile kartın aynı ağda IPv4 adresi olmalı. Birini seç:

- **Modem / yönlendirici:** ikisini aynı modeme tak. Kart adresi ve interneti oradan alır.
- **Doğrudan kablo + İnternet Bağlantısı Paylaşımı (dizüstü için önerilen):** PC karta adres (`192.168.137.x`) verir ve
  Wi-Fi internetini paylaşır (kartın `apt install` için internete ihtiyacı var).
  1. `Win + R` → `ncpa.cpl`.
  2. İnterneti olan bağdaştırıcı (Wi-Fi) → sağ tık → Özellikler → **Paylaşım** sekmesi.
  3. *Diğer ağ kullanıcılarının bu bilgisayarın Internet bağlantısı üzerinden bağlanmasına izin ver* kutusunu işaretle,
     *Ev ağı bağlantısı* altında **Ethernet**'i seç → Tamam.
  4. Kartı aç, bir dakika bekle; `arp -a -N 192.168.137.1` kartın adresini listeler (`ssh gemstone@192.168.137.x`).

  Adres görünmezse kart açıldıktan sonra kabloyu çıkarıp tak. Windows güncellemelerinden sonra paylaşım kutusunun
  işaretini kaldırıp yeniden işaretle.
- **Doğrudan kablo, sabit adresler (kartta internet yok):** PC'nin Ethernet bağdaştırıcısını `192.168.50.1/24` yap,
  kartta: `sudo nmcli con mod "Wired connection 1" ipv4.method manual ipv4.addresses 192.168.50.2/24 && sudo nmcli con up "Wired connection 1"`.

## Sorun giderme

| Belirti | Çözüm |
|---|---|
| Pencere siyah kalıyor | `check.cmd` çalıştır. "firewall rule MISSING" → `setup_firewall.cmd`. Kartın akışı listelenen PC adreslerinden birine gitmeli. |
| Kart gönderiyor ama `check.cmd` bir şey almıyor | Kart RTP kipinde (`--mux rtp`) → `view.cmd -Rtp`. UDP 5000'i başka bir program tutuyor (`check.cmd` gösterir). |
| Betikler hemen kapanıyor | Mesajı görmek için terminalden çalıştır, ör. `.\view.cmd`. |

## Dosyalar

`scripts\view.ps1` izleyici (ffplay, düşük gecikme ayarları) · `scripts\simulate_board.ps1` kartın biçiminde sentetik
akış (H.264 1280x720, 30 FPS, 30 karede bir anahtar kare, 1316 baytlık paketlerde MPEG-TS ya da RTP yük tipi 96) ·
`scripts\demo.ps1` taklit + izleyici · `scripts\setup_firewall.ps1` güvenlik duvarı kuralı (`-Remove` ile silinir) ·
`scripts\common.ps1` FFmpeg'i bulma / kurma.

Betiklerin ekran mesajları İngilizcedir.

FFmpeg pakete dahil değildir; resmi Windows derlemelerinden (gyan.dev) kendi lisansıyla (GPL) indirilir.
