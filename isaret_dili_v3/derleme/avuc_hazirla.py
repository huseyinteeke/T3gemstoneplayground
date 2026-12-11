# avuc_hazirla.py — avuç bulucuyu (MediaPipe palm detection "palm_detection_full", 192x192, Apache 2.0) kart için
# hazırlar: önüne küçültme ve renk dönüşümü eklenir, sondaki düzen dönüşümleri atılır.
# Kullanım:
#   1) python derleme/avuc_hazirla.py --indir        (TFLite dosyasını indirir)
#   2) python -m tf2onnx.convert --tflite onnx/ti/palm_detection_full.tflite \
#          --output onnx/ti/palm_detection_full.onnx --opset 13   (tensorflow + tf2onnx gerekir, bir kez)
#   3) python derleme/avuc_hazirla.py                (onnx/avuc.onnx yazar ve numpy karşılığıyla karşılaştırır)
# onnx/avuc.onnx: girişler y [1,1,640,640] uint8, uv [1,320,320,2] uint8 (iskelet modelinin girişiyle aynı tampon).
#   Sol üstteki 512x512 (görüntünün tamamı: uzun kenar 512) sabit ağırlık matrisleriyle 192x192'ye küçültülür
#   (alan ortalaması; Y = A · Y · Aᵀ), NV12 -> RGB (BT.601), 0..1 ölçeği ilk evrişime katılır.
#   Çıkışlar (NCHW, ham): skor8 [1,2,24,24], kutu8 [1,36,24,24], skor16 [1,6,12,12], kutu16 [1,108,12,12];
#   A53'te avuc_ham() ile [2016, 18] ve [2016]'ya çevrilip el_bulucu.coz() ile çözülür.
import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
try:
    import yollar  # noqa: F401,E402  kod klasörlerini (cekirdek/, kart/, ...) içe aktarma yoluna ekler
except ImportError:  # yarışma paketi: src/ düz, gerekmez
    pass
import os
import sys
import urllib.request

import numpy as np

ADRES = "https://storage.googleapis.com/mediapipe-assets/palm_detection_full.tflite"
TFL, ONX = "onnx/ti/palm_detection_full.tflite", "onnx/ti/palm_detection_full.onnx"
CIKISLAR = {"classifier_palm_8": "skor8", "regressor_palm_8": "kutu8",
            "classifier_palm_16": "skor16", "regressor_palm_16": "kutu16"}


def olcek_matrisi(n_alan, n_giris, n_cikis):
    """[n_cikis, n_giris]: girişin ilk n_alan pikselini n_cikis'e alan ortalamasıyla küçülten satır matrisi
    (her çıkış pikseli, girişte kapladığı aralığın kesirli ağırlıklı ortalaması; satır toplamı 1)."""
    A = np.zeros((n_cikis, n_giris), np.float32)
    oran = n_alan / n_cikis
    for o in range(n_cikis):
        a, b = o * oran, (o + 1) * oran
        for i in range(int(np.floor(a)), int(np.ceil(b))):
            A[o, i] = min(b, i + 1) - max(a, i)
    return A / A.sum(1, keepdims=True)


def avuc_ham(cikislar):
    """avuc.onnx'in 4 çıkışı (skor8, kutu8, skor16, kutu16; NCHW) -> kutular [2016, 18], skorlar [2016].
    Sıra MediaPipe'ın çapa sırasıyla aynı: önce 24x24 ızgara (konum başına 2), sonra 12x12 (konum başına 6)."""
    s8, k8, s16, k16 = [np.asarray(c, np.float32) for c in cikislar]
    kutu = np.concatenate([k8[0].transpose(1, 2, 0).reshape(-1, 18), k16[0].transpose(1, 2, 0).reshape(-1, 18)])
    skor = np.concatenate([s8[0].transpose(1, 2, 0).reshape(-1), s16[0].transpose(1, 2, 0).reshape(-1)])
    return kutu, skor


def mediapipe(onnx, helper):
    """MediaPipe modeli: NCHW "rgb" (0..255) girişli, 4 ham evrişim çıkışlı."""
    mp = onnx.load(ONX)
    g = mp.graph
    tr = [n for n in g.node if n.op_type == "Transpose" and n.input[0] == g.input[0].name]
    assert len(tr) == 1, "beklenen giriş Transpose'u bulunamadı"
    tr = tr[0]
    for n in g.node:
        for i, ad in enumerate(n.input):
            if ad == tr.output[0]:
                n.input[i] = "rgb"
    g.node.remove(tr)
    g.input.remove(g.input[0])
    g.input.append(helper.make_tensor_value_info("rgb", onnx.TensorProto.FLOAT, [1, 3, 192, 192]))
    ilk = [n for n in g.node if "rgb" in n.input][0]
    assert ilk.op_type == "Conv"
    w = [t for t in g.initializer if t.name == ilk.input[1]][0]
    w.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(w).astype(np.float32) / 255.0, w.name))
    # Kanal ekseninde sıfır dolgu (artık bağlantıda kanal sayısını artırır; TIDL yalnız genişlik/yükseklik dolgusunu
    # destekler, model 4 alt grafiğe bölünüyordu) -> eşdeğer 1x1 evrişim: ağırlık [I; 0]
    sekil = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
             for v in onnx.shape_inference.infer_shapes(mp).graph.value_info}
    sabit = {t.name: onnx.numpy_helper.to_array(t) for t in g.initializer}
    for i, n in enumerate(list(g.node)):
        if n.op_type != "Pad":
            continue
        p = sabit[n.input[1]].reshape(2, -1)                     # [başlar; sonlar], NCHW
        if not (p[:, [0, 2, 3]] == 0).all() or p[0, 1] != 0:
            continue
        c = sekil[n.input[0]][1]
        w = np.zeros((c + int(p[1, 1]), c, 1, 1), np.float32)
        w[np.arange(c), np.arange(c)] = 1.0
        ad = n.name + "_kanal_dolgu"
        g.initializer.append(onnx.numpy_helper.from_array(w, ad))
        conv = helper.make_node("Conv", [n.input[0], ad], list(n.output), name=ad, kernel_shape=[1, 1])
        sira = list(g.node).index(n)
        g.node.remove(n)
        g.node.insert(sira, conv)
    # PReLU eğimi [1,C,1,1] -> [C,1,1] (aynı yayılım; TIDL'in ayrıştırıcısı 4 boyutlu eğimi okuyamıyor)
    ilk_tuketici = {}
    for n in g.node:
        if n.op_type == "PRelu":
            ilk_tuketici.setdefault(n.input[1], []).append(n)
    for t in g.initializer:
        if t.name in ilk_tuketici and len(t.dims) == 4 and t.dims[0] == 1:
            a = onnx.numpy_helper.to_array(t)
            t.CopyFrom(onnx.numpy_helper.from_array(a.reshape(a.shape[1:]), t.name))
    # Sondaki Transpose/Reshape/Concat atılır: çıkışlar sınıflandırıcı ve kutu evrişimlerinin kendisi (NCHW)
    yeni = []
    for n in g.node:
        if n.op_type != "Conv":
            continue
        for anahtar, ad in CIKISLAR.items():
            if f"/{anahtar}_NO_PRUNING/" in n.output[0]:
                n.output[0] = ad
                yeni.append(ad)
    assert sorted(yeni) == sorted(CIKISLAR.values()), yeni
    boyut = {"skor8": [1, 2, 24, 24], "kutu8": [1, 36, 24, 24], "skor16": [1, 6, 12, 12], "kutu16": [1, 108, 12, 12]}
    while len(g.output):
        g.output.pop()
    for ad in CIKISLAR.values():
        g.output.append(helper.make_tensor_value_info(ad, onnx.TensorProto.FLOAT, boyut[ad]))
    gerekli = {o.name for o in g.output}
    for n in reversed(list(g.node)):
        if any(o in gerekli for o in n.output):
            gerekli.update(n.input)
        else:
            g.node.remove(n)
    for t in list(g.initializer):
        if t.name not in gerekli:
            g.initializer.remove(t)
    return mp


def main():
    if "--indir" in sys.argv:
        os.makedirs("onnx/ti", exist_ok=True)
        urllib.request.urlretrieve(ADRES, TFL + ".part")
        os.replace(TFL + ".part", TFL)
        print("indirildi:", TFL, "-> şimdi tf2onnx ile ONNX'e çevirin (dosyanın başındaki 2. adım)")
        return
    if not os.path.exists(ONX):
        sys.exit(f"{ONX} yok: önce dosyanın başındaki 1. ve 2. adımları çalıştırın")
    import onnx
    import torch
    from onnx import compose, helper

    import ortak
    from el_bulucu import AVUC, AVUC_ALAN
    from ortak import POZ

    class AvucOnKisim(torch.nn.Module):
        """640x640 NV12 -> sol üstteki 512x512'nin 192x192 RGB'si (0..255): sabit matrislerle küçültme."""

        def __init__(self):
            super().__init__()
            self.register_buffer("A", torch.from_numpy(olcek_matrisi(AVUC_ALAN, POZ, AVUC)))
            self.register_buffer("AT", torch.from_numpy(olcek_matrisi(AVUC_ALAN, POZ, AVUC).T.copy()))
            Au = olcek_matrisi(AVUC_ALAN // 2, POZ // 2, AVUC // 2)
            self.register_buffer("Au", torch.from_numpy(Au))
            self.register_buffer("AuT", torch.from_numpy(Au.T.copy()))
            self.on = ortak.ModelIciOnIsleme()

        def forward(self, y, uv):
            yk = torch.matmul(torch.matmul(self.A, y.float()), self.AT)                     # [1,1,192,192]
            uvp = uv.float().permute(0, 3, 1, 2)                                            # [1,2,320,320]
            uvk = torch.matmul(torch.matmul(self.Au, uvp), self.AuT)                        # [1,2,96,96]
            return self.on.yuv(yk, uvk)

    mp = mediapipe(onnx, helper)
    dosya = "onnx/ti/avuc_on_kisim.onnx"
    torch.onnx.export(AvucOnKisim().eval(), (torch.zeros(1, 1, POZ, POZ, dtype=torch.uint8),
                                              torch.zeros(1, POZ // 2, POZ // 2, 2, dtype=torch.uint8)),
                      dosya, input_names=["y", "uv"], output_names=["rgb_on"],
                      opset_version=mp.opset_import[0].version, dynamo=False)
    on = onnx.load(dosya)
    on.ir_version = mp.ir_version
    on = compose.add_prefix(on, prefix="on_", rename_inputs=False, rename_outputs=False)
    birlesik = compose.merge_models(on, mp, io_map=[("rgb_on", "rgb")])
    onnx.checker.check_model(birlesik)
    onnx.save(birlesik, "onnx/avuc.onnx")

    # Kontrol: birleşik model = numpy ön kısım + özgün model (NHWC, 0..1)
    import onnxruntime as ort
    from el_bulucu import avuc_girisi_numpy
    a_s = ort.InferenceSession("onnx/avuc.onnx", providers=["CPUExecutionProvider"])
    b_s = ort.InferenceSession(ONX, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    Y = rng.integers(16, 236, (1, 1, POZ, POZ), dtype=np.uint8)
    UV = rng.integers(16, 241, (1, POZ // 2, POZ // 2, 2), dtype=np.uint8)
    ka, sa = avuc_ham(a_s.run(None, {"y": Y, "uv": UV}))
    kb, sb = b_s.run(None, {"input_1": avuc_girisi_numpy(Y[0, 0], UV[0]).transpose(0, 2, 3, 1)})
    print(f"onnx/avuc.onnx hazır: {len(birlesik.graph.node)} düğüm; özgün modelle en büyük fark: "
          f"kutu {np.abs(ka - kb.reshape(-1, 18)).max():.4f}, skor {np.abs(sa - sb.ravel()).max():.4f}")


if __name__ == "__main__":
    main()
