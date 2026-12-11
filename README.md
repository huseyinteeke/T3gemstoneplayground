# T3 Gemstone playground: Türk İşaret Dili tanıma

T3 Gemstone Challenge (Edge AI) için kamerada Türk İşaret Dili kelime tanıma. Çıkarımın tamamı T3 Gemstone O1
kartında (TI AM67A: C7x hızlandırıcıları, VPAC, A53). Kod dallarda; bu dalda yalnız bu harita var.

## Dallar

| Dal | Durum | İçerik |
|---|---|---|
| **`canli-v3-kart`** | **Şimdiki** | `isaret_dili_v3/`: 19 kelime + "işaret yok". İskelet (YOLOX-pose) + el noktaları (MediaPipe, kırpma model içinde) + zaman modeli (S6b; AUTSL testinde 0,953). IMX500 ile canlı kamera (~15 FPS), video dosyasıyla değerlendirme, yarışma paketi. Başlangıç: `isaret_dili_v3/README.md` |
| `isaret-dili-final-model` | Arşiv | v3'ün kart öncesi hâli (20 kelime, S5 modeli). `canli-v3-kart` buradan ayrıldı |
| `v2-autsl` (birleşik), `live-AUTSL`, `streaming` | Arşiv | `isaret_dili_v2/`: `v2-autsl` iki dalın birleşimi; v2 zincirinin (7,5 FPS, el kırpması A53'te) AUTSL'ye taşınması (20 kelime + diğer; test 0,849), IMX500 kamera hattı, H.264 yayını (VPU) |
| `pc-viewer` | Takım arkadaşı | `pc_izleyici/`: kartın H.264 yayınını Windows'ta izleme ve kaydetme |
| `isaret_dili_mediapipe` | Takım arkadaşı | MediaPipe zinciri (vücut bulucu, avuç bulucu, el ve vücut noktaları; 5 model C7x'te, 8 bit) |

Geçmiş: v1 (pilot, CNN) → v2 (beş ASL kelimesi; iskelet + el noktaları) → v2 AUTSL → v3 (Türk İşaret Dili, model içi
el kırpması, avuç bulucu, 15 FPS).

## Kurallar

- Yüz içeren görüntü ve video, AUTSL videoları, kareleri ve özellikleri repoya girmez (repo herkese açık; AUTSL yalnız
  akademik ve araştırma amaçlı).
- Kartın Edge AI SDK'sı 11.0: modeller TIDL **11_00_06_00** ile derlenmeli (`xxd -l 4 .../subgraph_0_tidl_net.bin`
  → `2904 2520`).
- Yarışma teslimi: 20 Aralık 2026 23:59.
