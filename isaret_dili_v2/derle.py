# derle.py — ONNX modellerini (iskelet, el, zaman; deneylerde CNN) AM67A için derler (Ubuntu / WSL, TI ortamı).
# Önce:      source ~/ti_env/bin/activate; export SOC=am67a TIDL_TOOLS_PATH=...; (ti_kurulum.sh'a bak)
# Kullanım:  python3 derle.py                   -> artifacts_16/  zaman modelinin okuduğu modeller, 16 bit
#                                                  (son model iskelet + el okur: zaman, el ve poz; CNN derlenmez)
#            python3 derle.py artifacts_8 8     -> artifacts_8/   zaman modeli (ve varsa CNN) 8 bit
#            python3 derle.py artifacts_16 16 zaman,el  -> yalnız bu modeller (ör. iskelet modeli zaten derliyse;
#                                                          derlemesi PC'de ~15 dk sürer)
#            İskelet modeli her durumda 8 bittir (TI'ın kendi ayarları: baş ve gövde ilk katmanı 16 bit).
# Çıktı:     <klasör>/zaman, <klasör>/el, <klasör>/poz (ve varsa <klasör>/cnn)  -> karta bu klasörler gider
#            El modeli (MediaPipe) 16 bit: 8 bitte el noktaları float'tan ~2,8 piksel (224'te) sapıyor, 16 bitte ~0,8.
#            Her model için TI'ın başarım simülatöründen C7x süresi ve DDR trafiği yazdırılır.
# Nicemleme: asimetrik, kanal başına (quantization_scale_type 4).

import glob
import os
import shutil
import subprocess
import sys

import numpy as np
import onnx
import onnxruntime as rt

CIKIS = sys.argv[1] if len(sys.argv) > 1 else "artifacts_16"
BIT = int(sys.argv[2]) if len(sys.argv) > 2 else 16
def gerekli_modeller():
    """Varsayılan: zaman modelinin okuduğu modeller (son model iskelet + el okur: CNN derlenmez)."""
    adlar = {g.name for g in onnx.load("onnx/zaman.onnx", load_external_data=False).graph.input}
    return ((["cnn"] if "cnn" in adlar else []) + ["zaman"] + (["el"] if "el" in adlar else [])
            + (["poz"] if "iskelet" in adlar else []))


SECILEN = sys.argv[3].split(",") if len(sys.argv) > 3 else gerekli_modeller()
if BIT not in (8, 16):
    raise SystemExit("bit sayısı 8 ya da 16 olmalı")
ARAC = os.environ["TIDL_TOOLS_PATH"]

ORTAK = {
    "tidl_tools_path": ARAC,
    "accuracy_level": 1,
    "debug_level": 0,
    "advanced_options:add_data_convert_ops": 3,            # giriş/çıkış dönüşümü C7x'te
    "advanced_options:c7x_firmware_version": "11_00_00_00",
    "advanced_options:quantization_scale_type": 4,         # asimetrik, kanal başına
}
POZ_16BIT = ", ".join(["/0/backbone/backbone/stem/stem.0/act/Relu_output_0"] +
                      [f"/0/head/{k}_preds.{i}/Conv_output_0" for i in range(3) for k in ("cls", "reg", "obj", "kpts")])
ISLER = [
    ("cnn", BIT, {"advanced_options:calibration_iterations": 50}),
    ("zaman", BIT, {"advanced_options:calibration_iterations": 50}),
    ("el", BIT, {"advanced_options:calibration_iterations": 5}),      # PC'de yavaş; 50 farklı kırpma, 5 tur
    ("poz", 8, {"advanced_options:calibration_iterations": 4,     # TI: 12; PC'de çok yavaş, 4 yeterli
                "advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
                "advanced_options:bias_calibration": 1, "advanced_options:pre_batchnorm_fold": 1,
                "advanced_options:high_resolution_optimization": 0,
                "advanced_options:output_feature_16bit_names_list": POZ_16BIT,
                "object_detection:meta_arch_type": 6,
                "object_detection:meta_layers_names_list": os.path.abspath("onnx/poz.prototxt"),
                "object_detection:confidence_threshold": 0.3, "object_detection:top_k": 200}),
]


def basarim(klasor):
    """TI'ın başarım simülatörü (ti_cnnperfsim): kare başına C7x süresi (ms) ve DDR trafiği (MB)."""
    t_ms = ddr = 0.0
    for cfg in glob.glob(os.path.join(klasor, "tempDir", "*.perf_sim_config.txt")):
        cikti = os.path.abspath(os.path.join(klasor, "tempDir", "basarim"))
        shutil.rmtree(cikti, ignore_errors=True)
        os.makedirs(os.path.join(cikti, "res"))
        with open(cfg) as f:
            metin = "".join(f"OUTPUT_DIR     = {cikti}\n" if s.startswith("OUTPUT_DIR") else s for s in f)
        with open(os.path.join(cikti, "ayar.cfg"), "w") as f:
            f.write(metin)
        subprocess.run([os.path.join(ARAC, "ti_cnnperfsim.out"), os.path.join(cikti, "ayar.cfg"), "res",
                        str(0xE41 | 0x1000000), "0", "2"], cwd=cikti, capture_output=True, timeout=600)
        for csvf in glob.glob(os.path.join(cikti, "*.csv")):
            for satir in open(csvf, errors="ignore"):
                if "total Network time (us)" in satir:
                    t_ms += float(satir.split("=")[1]) / 1000
                elif "DDR BW (Mega Bytes) : Total" in satir:
                    ddr += float(satir.split("=")[1])
    return t_ms, ddr


for ad, bit, ek in [i for i in ISLER if i[0] in SECILEN]:
    model = f"onnx/{ad}.onnx"
    ornekler = sorted(glob.glob(f"kalibrasyon/{ad}/*.npz"))
    ornekler = ornekler[:12] if ad == "poz" else ornekler     # TI'ın ayarı: iskelet modeli için 12 kare
    if not ornekler:
        raise SystemExit(f"kalibrasyon/{ad} boş: önce kalibrasyon_hazirla.py çalıştır")
    klasor = f"{CIKIS}/{ad}"
    shutil.rmtree(klasor, ignore_errors=True)
    os.makedirs(klasor)
    print(f"\n=== {model} -> {klasor}, {bit} bit, {len(ornekler)} kalibrasyon örneği", flush=True)
    onnx.shape_inference.infer_shapes_path(model, model)
    ayarlar = dict(ORTAK, artifacts_folder=klasor, tensor_bits=bit, **ek)
    ayarlar["advanced_options:calibration_frames"] = len(ornekler)
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    oturum = rt.InferenceSession(model, sess_options=so,
                                 providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
                                 provider_options=[ayarlar, {}])
    girisler = [g.name for g in oturum.get_inputs()]          # yalnız iskelet okuyan zaman modeli olabilir
    for f in ornekler:
        d = np.load(f)
        oturum.run(None, {k: d[k] for k in girisler})
    del oturum                                      # artifact dosyaları burada yazılır
    alt_graf = sum(1 for d in os.listdir(klasor) if d.endswith("_tidl_net.bin"))
    with open(os.path.join(klasor, "allowedNode.txt")) as f:
        izinli = f.read().split()           # alt grafik sayısı, her alt grafik için düğüm sayısı ve düğümler
    c7x_dugum, i = 0, 1
    for _ in range(int(izinli[0]) if izinli else 0):
        c7x_dugum += int(izinli[i])
        i += 1 + int(izinli[i])
    toplam = sum(n.op_type != "Constant" for n in onnx.load(model, load_external_data=False).graph.node)  # sabitler düğüm değil
    t_ms, ddr = basarim(klasor)
    sure = (f"C7x süresi {t_ms:.2f} ms/kare, DDR {ddr:.1f} MB/kare" if t_ms > 0 else
            "başarım simülatörü süre veremedi (16 bit gruplu evrişimlerde ayrıntılı kipin sınırı; 8 bit el modeli "
            "2,5 ms); kartta kart_tani.py ölçer")
    print(f"{ad}: {alt_graf} alt grafik, C7x'te {c7x_dugum}/{toplam} düğüm (kalanı CPU'da); {sure}")
