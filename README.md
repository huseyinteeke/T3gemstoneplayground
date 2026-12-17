# T3 Gemstone playground: Türk İşaret Dili tanıma

T3 Gemstone Challenge (Edge AI) için kamerada Türk İşaret Dili kelime tanıma. Çıkarımın tamamı T3 Gemstone O1
kartında (TI AM67A: C7x hızlandırıcıları, VPAC, A53). Kod dallarda; bu dalda yalnız bu harita var.

## Dallar

| Dal | Durum | İçerik |
|---|---|---|
| **`canli-v3-kart-iskt`** | **Güncel, buradan çalışın** | `isaret_dili_v3/`: 19 kelime + "işaret yok". İskelet (YOLOX-pose) + el noktaları (MediaPipe) + zaman modeli (yeni S7). IMX500 ile canlı kamera, video dosyasıyla değerlendirme, yarışma paketi. Başlangıç: `isaret_dili_v3/README.md`, notlar: `isaret_dili_v3/docs/` |
| `iskelet-39-kelime` | Takım arkadaşı, deneme | Aynı S7 modeli; iskelet iki karede bir çalışır, bilgisayar kamerasıyla canlı deneme (`pc/canli_pc.py`). Kartta ölçülmedi |
| `canli-v3-kart-hiz-isaretyok` | Eski | Seyrek iskeletin ilk hâli; tamamı `iskelet-39-kelime` içinde |
| `pc-viewer` | Takım arkadaşı | `pc_izleyici/`: kartın H.264 yayınını Windows'ta izleme ve kaydetme |
| `streaming` | Eski | v2'nin H.264 yayını; tamamı `arsiv/v2-autsl` etiketinde |
| `isaret_dili_mediapipe` | Takım arkadaşı | MediaPipe zinciri (5 model C7x'te, 8 bit) |

## Arşiv (etiketler)

Biten denemeler dal değil, etikettir. Öğrenilenler güncel dalın `isaret_dili_v3/docs/` notlarında.

| Etiket | İçerik |
|---|---|
| `arsiv/canli-v3-kart` | Önceki kart dalı (S6b) |
| `arsiv/zaman-yeniden` | Eski S7'nin eğitimi |
| `arsiv/zaman-39-kelime` | 39 kelime denemesi |
| `arsiv/deneme-dosyalari` | 17 Aralık temizliğinden önceki hâl: avuç bulucu denemeleri, kesitler, 16 bit el modeli |
| `arsiv/isaret-dili-final-model` | v3'ün kart öncesi hâli |
| `arsiv/v2-autsl`, `arsiv/live-AUTSL` | Eski sürüm (v2) |

Geçmiş: v1 (pilot, CNN) → v2 (beş ASL kelimesi; iskelet + el noktaları) → v2 AUTSL → v3 (Türk İşaret Dili, model içi
el kırpması, avuç bulucu, 15 FPS).

## Kurallar

- Yüz içeren görüntü ve video, AUTSL videoları, kareleri ve özellikleri repoya girmez (repo herkese açık; AUTSL yalnız
  akademik ve araştırma amaçlı).
- Kartın Edge AI SDK'sı 11.0: modeller TIDL **11_00_06_00** ile derlenmeli (`xxd -l 4 .../subgraph_0_tidl_net.bin`
  → `2904 2520`).
- Yarışma teslimi: 20 Aralık 2026 23:59.
