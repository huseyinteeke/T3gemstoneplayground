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
#   5) python derleme/avuc_hazirla.py --dis-kucultme   (onnx/avuc_c.onnx -> onnx/avuc_d.onnx; 4. adımdan sonra)
#      Kartta avuc_c'nin ilk kesiti (ön kısım) bile yanlış çıktı (taklitte doğru): şüpheli, A·Y·Aᵀ MatMul küçültmesi
#      (K=640). avuc_d'de küçültme modelin dışında, A53'te (el_bulucu.avuc_girisi_192, cv2.INTER_AREA): girişler
#      y [1,1,192,192], uv [1,96,96,2] uint8; içinde yalnız ortak.ModelIciOnIsleme (NV12 -> RGB) + avuc_c'nin
#      MediaPipe kısmı (7x7 simetrik Conv, PReLU -> Relu/Mul/Add). MatMul yok.
#   4) python derleme/avuc_hazirla.py --yeniden-yaz   (onnx/avuc.onnx -> onnx/avuc_c.onnx; kartta takılmaya karşı)
#      Kart TIDL 11_00_06_00'a kilitli; TI'ın bilinen hataları: TIDL-8902/4271 (asimetrik dolgulu Conv yalnız kartta
#      takılır; 11_02_20'de düzeldi), TIDL-2990 (PReLU eğimi yanlış okunur, "Random bias"; 11_01_05'te düzeldi).
#      Matematiksel olarak eşdeğer yeniden yazım:
#        - asimetrik dolgulu 5x5 adım 2 Conv (pads [1,1,2,2]) -> 7x7 çekirdek (başa 2 sıfır satır/sütun), simetrik
#          dolgu 3: pencere ve çıkış boyu aynı (adım 2'de simetrik dolgu + dilimleme ızgarayı kaydırırdı)
#        - PRelu(x, a) -> Add(Mul(Relu(x), 1-a), Mul(x, a)), a sabit [1,C,1,1] (Sub yok: TIDL iki değişken
#          girişli Sub'ı desteklemiyor)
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


def yeniden_yaz(model, onnx):
    """Avuç modelinin TIDL 11_00_06_00 için eşdeğer yeniden yazımı (dosyanın başındaki 4. adım). Dönüş: (model,
    değiştirilen Conv sayısı, değiştirilen PRelu sayısı)."""
    from onnx import helper, numpy_helper
    g = model.graph
    sabit = {t.name: t for t in g.initializer}
    conv_say = prelu_say = 0
    for n in list(g.node):
        if n.op_type == "Conv":
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            p = list(a.get("pads", [0, 0, 0, 0]))
            if p[:2] == p[2:]:
                continue
            k, st = list(a["kernel_shape"]), list(a.get("strides", [1, 1]))
            assert k == [5, 5] and st == [2, 2] and p == [1, 1, 2, 2], (n.name, k, st, p)
            w = numpy_helper.to_array(sabit[n.input[1]])
            w7 = np.zeros(w.shape[:2] + (7, 7), w.dtype)
            w7[:, :, 2:, 2:] = w                       # pencere [2i-1, 2i+3] = 7x7'nin [2i-3, 2i+3]'ünün son 5'i
            ad = n.input[1] + "_k7"
            g.initializer.append(numpy_helper.from_array(w7, ad))
            n.input[1] = ad
            for x in n.attribute:
                if x.name == "kernel_shape":
                    x.CopyFrom(helper.make_attribute("kernel_shape", [7, 7]))
                elif x.name == "pads":
                    x.CopyFrom(helper.make_attribute("pads", [3, 3, 3, 3]))
            conv_say += 1
        elif n.op_type == "PRelu":
            a = numpy_helper.to_array(sabit[n.input[1]]).astype(np.float32).reshape(1, -1, 1, 1)
            x, y, ad = n.input[0], n.output[0], n.name or n.output[0]
            g.initializer.append(numpy_helper.from_array(a, ad + "_a"))
            g.initializer.append(numpy_helper.from_array((1 - a).astype(np.float32), ad + "_1eksi_a"))
            yeni = [helper.make_node("Relu", [x], [ad + "_relu"], name=ad + "_relu"),
                    helper.make_node("Mul", [ad + "_relu", ad + "_1eksi_a"], [ad + "_pozitif"], name=ad + "_pozitif"),
                    helper.make_node("Mul", [x, ad + "_a"], [ad + "_ax"], name=ad + "_ax"),
                    helper.make_node("Add", [ad + "_pozitif", ad + "_ax"], [y], name=ad + "_add")]
            sira = list(g.node).index(n)
            g.node.remove(n)
            for i, d in enumerate(yeni):
                g.node.insert(sira + i, d)
            prelu_say += 1
    kullanilan = {i for n in g.node for i in n.input}
    for t in list(g.initializer):
        if t.name not in kullanilan:
            g.initializer.remove(t)
    del g.value_info[:]
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    return model, conv_say, prelu_say


def dis_kucultme():
    """5. adım: onnx/avuc_c.onnx -> onnx/avuc_d.onnx (küçültme dışarıda). Dönüş: model."""
    import onnx
    import torch
    from onnx import compose, utils

    import ortak
    from el_bulucu import AVUC
    govde = "onnx/ti/avuc_c_govde.onnx"
    utils.extract_model("onnx/avuc_c.onnx", govde, ["rgb_on"], list(CIKISLAR.values()))
    on_dosya = "onnx/ti/avuc_d_on_kisim.onnx"
    torch.onnx.export(ortak.ModelIciOnIsleme().eval(), (torch.zeros(1, 1, AVUC, AVUC, dtype=torch.uint8),
                                                        torch.zeros(1, AVUC // 2, AVUC // 2, 2, dtype=torch.uint8)),
                      on_dosya, input_names=["y", "uv"], output_names=["rgb_d"], opset_version=13, dynamo=False)
    on = onnx.load(on_dosya)
    g = onnx.load(govde)
    on.ir_version = g.ir_version
    del on.opset_import[:]
    on.opset_import.extend(g.opset_import)
    on = compose.add_prefix(on, prefix="on_", rename_inputs=False, rename_outputs=False)
    m = compose.merge_models(on, g, io_map=[("rgb_d", "rgb_on")])
    assert not any(n.op_type == "MatMul" for n in m.graph.node)
    onnx.checker.check_model(m)
    onnx.save(m, "onnx/avuc_d.onnx")
    return m


def main():
    if "--dis-kucultme" in sys.argv:
        import glob

        import onnxruntime as ort

        from el_bulucu import avuc_girisi_192
        m = dis_kucultme()
        c_s = ort.InferenceSession("onnx/avuc_c.onnx", providers=["CPUExecutionProvider"])
        d_s = ort.InferenceSession("onnx/avuc_d.onnx", providers=["CPUExecutionProvider"])
        fark = goreli = 0.0
        for f in sorted(glob.glob("kalibrasyon/avuc/*.npz")):
            d = np.load(f)
            y, uv = avuc_girisi_192(d["y"], d["uv"])
            for x, z in zip(c_s.run(None, {"y": d["y"], "uv": d["uv"]}), d_s.run(None, {"y": y, "uv": uv})):
                fark = max(fark, float(np.abs(x - z).max()))
                goreli = max(goreli, float(np.abs(x - z).max() / np.abs(x).max()))
        print(f"onnx/avuc_d.onnx: {len(m.graph.node)} düğüm (MatMul yok), girişler "
              f"{[(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input]}; "
              f"kalibrasyon karelerinde avuc_c'den en büyük fark {fark:.4f} (göreli {goreli:.4f})")
        return
    if "--yeniden-yaz" in sys.argv:
        import glob

        import onnx
        import onnxruntime as ort
        c, conv_say, prelu_say = yeniden_yaz(onnx.load("onnx/avuc.onnx"), onnx)
        onnx.save(c, "onnx/avuc_c.onnx")
        a_s = ort.InferenceSession("onnx/avuc.onnx", providers=["CPUExecutionProvider"])
        c_s = ort.InferenceSession("onnx/avuc_c.onnx", providers=["CPUExecutionProvider"])
        fark = 0.0
        for f in sorted(glob.glob("kalibrasyon/avuc/*.npz")):
            d = np.load(f)
            for x, z in zip(a_s.run(None, {"y": d["y"], "uv": d["uv"]}), c_s.run(None, {"y": d["y"], "uv": d["uv"]})):
                fark = max(fark, float(np.abs(x - z).max()))
        print(f"onnx/avuc_c.onnx: {conv_say} asimetrik Conv -> 7x7 simetrik, {prelu_say} PRelu -> Relu/Mul/Add; "
              f"{len(c.graph.node)} düğüm; kalibrasyon karelerinde avuc.onnx'ten en büyük fark {fark:.2e}")
        return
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
