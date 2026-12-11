# avuc_kes.py — avuç bulucunun (onnx/avuc_c.onnx) kartta yanlış hesaplanan katmanını bulmak için modeli ara noktalarda
# keser. Her kesitin girişi aynı (y, uv), çıkışı o noktadaki tensör. Kartta katman izi (debug_level 3) C7x_2'yi
# kilitlediği için hatalı katman böyle aranır: kesitler 16 bit derlenir (derle.py artifacts_16 16 avuc_kes/<ad>), kartta
# deneyler/ara_karsilastir.py her birini float'la karşılaştırır; ilk bozulan kesit hatalı katmanı gösterir.
# Kullanım:  python derleme/avuc_kes.py            -> onnx/avuc_kes/<ad>.onnx   (avuc_c; adlar model sırasında)
#            python derleme/avuc_kes.py --d        -> onnx/avuc_kes_d/<ad>.onnx (avuc_d: küçültme dışarıda, ilk kesit 01_yuv)
import os
import sys

import onnx
from onnx import utils

MODEL = "onnx/avuc_c.onnx"
KLASOR = "onnx/avuc_kes"
# ad -> çıkış tensörleri (avuc_c.onnx'teki adlar)
KESITLER = {
    "01_on_isleme": ["rgb_on"],                                          # NV12 -> RGB, 192x192 (ilk evrişimin girişi)
    "02_ilk_evrisim": [         # 7x7 adım 2 + PReLU (Relu/Mul/Add)
                       "model_1/model/p_re_lu/add;model_1/model/p_re_lu/Relu;model_1/model/p_re_lu/Neg_1;model_1/model/p_re_lu/Relu_1;model_1/model/p_re_lu/mul1"],
    "03_dw4": ["model_1/model/depthwise_conv2d_4/depthwise2"],         # 7x7 adım 2 derinlemesine, toplamadan önce
    "04_dw9": ["model_1/model/depthwise_conv2d_9/depthwise2"],
    "05_dw14": ["model_1/model/depthwise_conv2d_14/depthwise1"],
    "06_dw19": ["model_1/model/depthwise_conv2d_19/depthwise1"],
    "07_ozellik": ["model_1/model/p_re_lu_27/add;model_1/model/p_re_lu_27/Relu;model_1/model/p_re_lu_27/Neg_1;model_1/model/p_re_lu_27/Relu_1;model_1/model/p_re_lu_27/mul1",     # 12x12 başlıklarının girişi
                   "model_1/model/p_re_lu_30/add;model_1/model/p_re_lu_30/Relu;model_1/model/p_re_lu_30/Neg_1;model_1/model/p_re_lu_30/Relu_1;model_1/model/p_re_lu_30/mul1"],  # 24x24 başlıklarının girişi
    "08_tam": ["skor8", "kutu8", "skor16", "kutu16"],
}


def main():
    global MODEL, KLASOR, KESITLER
    if "--d" in sys.argv:
        MODEL, KLASOR = "onnx/avuc_d.onnx", "onnx/avuc_kes_d"
        KESITLER = {("01_yuv" if k == "01_on_isleme" else k): (["rgb_d"] if k == "01_on_isleme" else v)
                    for k, v in KESITLER.items()}
    m = onnx.load(MODEL)
    uretici = {o: n for n in m.graph.node for o in n.output}
    for ad, cikislar in KESITLER.items():
        for c in cikislar:
            assert c in uretici, f"{ad}: {c} modelde yok"
    os.makedirs(KLASOR, exist_ok=True)
    for ad, cikislar in KESITLER.items():
        hedef = os.path.join(KLASOR, ad + ".onnx")
        utils.extract_model(MODEL, hedef, ["y", "uv"], cikislar)
        k = onnx.load(hedef)
        sekil = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim] for v in k.graph.output}
        print(f"{hedef}: {sum(n.op_type != 'Constant' for n in k.graph.node)} düğüm, çıkış {sekil}")


if __name__ == "__main__":
    main()
