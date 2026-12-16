# derle.py — ONNX modellerini (iskelet, el, zaman) AM67A için derler (Ubuntu / WSL, TI ortamı).
# Önce:      source ~/ti_env/bin/activate; export SOC=am67a TIDL_TOOLS_PATH=...; (ti_kurulum.sh'a bak)
#            ve kalibrasyon_hazirla.py (kalibrasyon/ klasörü)
# Kullanım:  python3 derleme/derle.py                   -> artifacts_16/  zaman, el ve poz modelleri
#            python3 derleme/derle.py artifacts_16 16 zaman,el  -> yalnız bu modeller (ör. iskelet modeli zaten derliyse;
#                                                          derlemesi PC'de ~15 dk sürer)
#            python3 derleme/derle.py artifacts_16 16 el_kirpik  -> v2'nin el modeli (kırpma A53'te); yalnız kartta iki
#                                                          kırpma yolunun hızını karşılaştırmak için (kart_tani.py --a53-kirpma)
#            python3 derleme/derle.py artifacts_16 8 avuc  -> avuç bulucu (el_bulucu.py; kalibrasyon_hazirla.py ... --avuc)
#            python3 derleme/derle.py artifacts_16 8 avuc_a,avuc_c,avuc_c16  -> avuç bulucunun kartta takılmasına karşı
#                                                          denemeler (avuc_hazirla.py --yeniden-yaz; aşağıda AVUC_DENEME)
#            python3 derleme/derle.py artifacts_16 16 avuc_kes/01_on_isleme  -> avuç bulucunun kesitleri (avuc_kes.py;
#                                                          kartta hatalı katmanı bulmak için), 16 bit
#            İskelet modeli her durumda 8 bittir (TI'ın kendi ayarları: baş ve gövde ilk katmanı 16 bit).
# Çıktı:     <klasör>/zaman, <klasör>/el, <klasör>/poz  -> karta bu klasörler gider
#            El modeli karışık hassasiyet: python3 derleme/derle.py artifacts_16 8 el (kırpma ve çıkış katmanları 16 bit,
#            gövde 8 bit). Kartta el başına 18 ms (tümü 16 bitte 48 ms: gruplu evrişimler 16 bitte yavaş); noktalar
#            float'tan ~2,6-3,1 px (224'te; 16 bitte ~0,9, tümü 8 bitte ~7), AUTSL 80 klipte doğruluk 16 bitle aynı.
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
SECILEN = sys.argv[3].split(",") if len(sys.argv) > 3 else ["zaman", "el", "poz"]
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
# El modeli 8 bit derlenirse karışık hassasiyet (EL_16BIT=kirpma, varsayılan): kırpma ve renk katmanları (ağırlık
# matrisleriyle çarpımlar) ve çıkış katmanları 16 bit, MediaPipe gövdesi 8 bit. Kartta 16 bitlik gövdenin gruplu
# evrişimleri yavaş (el başına ~36 ms). EL_16BIT=yok: tümü 8 bit.
_el_onnx = onnx.load("onnx/el.onnx", load_external_data=False) if os.path.exists("onnx/el.onnx") else None
EL_16BIT = ""
if _el_onnx is not None and os.environ.get("EL_16BIT", "kirpma") == "kirpma":
    _adlar = []
    for n in _el_onnx.graph.node:
        if n.op_type != "Constant" and n.name.startswith("on_/"):     # kırpma + renk (rgb_on'a kadar)
            _adlar += list(n.output)
    _adlar += [n.output[0] for n in _el_onnx.graph.node[-5:] if n.op_type != "Constant"]   # GAP, Gemm'ler, Sigmoid
    EL_16BIT = ", ".join(_adlar)
# Avuç bulucu: ön kısım (küçültme matrisleri, renk) ve 4 çıkış evrişimi 16 bit, gövde 8 bit. AVUC_16BIT=yok: tümü 8 bit
_avuc_onnx = onnx.load("onnx/avuc.onnx", load_external_data=False) if os.path.exists("onnx/avuc.onnx") else None
AVUC_16BIT = ""
if _avuc_onnx is not None and os.environ.get("AVUC_16BIT", "on") == "on":
    _adlar = [o for n in _avuc_onnx.graph.node if n.op_type != "Constant" and n.name.startswith("on_/")
              for o in n.output]
    AVUC_16BIT = ", ".join(_adlar + ["skor8", "kutu8", "skor16", "kutu16"])
# 8 bit el için TI'ın doğruluk ayarları (EL_IYI=1) ve otomatik karışık hassasiyet (EL_KARISIK_ORAN: 16 bite
# geçirilecek katmanları TIDL seçer; 1,2 = en çok %20 fazla hesap)
EL_8BIT_EK = {}
if os.environ.get("EL_IYI") == "1":
    EL_8BIT_EK.update({"advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
                       "advanced_options:bias_calibration": 1, "advanced_options:calibration_iterations": 10})
if os.environ.get("EL_KARISIK_ORAN"):
    EL_8BIT_EK["advanced_options:mixed_precision_factor"] = float(os.environ["EL_KARISIK_ORAN"])
ISLER = [
    # Zaman modelinin son katmanı (Gemm, 21x384) A53'te: TIDL'in 16 bitlik iç çarpımı büyük logit'leri kırpıyordu
    # (float 8,1 -> kart 6,0; karar aynı, olasılık düşük). A53'te ~8 bin çarpma: süre etkisi yok.
    ("zaman", BIT, {"advanced_options:calibration_iterations": 50, "deny_list:layer_type": "Gemm"}),
    ("el", BIT, {"advanced_options:calibration_iterations": 5,       # PC'de yavaş; 50 farklı el, 5 tur
                 **({"advanced_options:output_feature_16bit_names_list": EL_16BIT} if BIT == 8 and EL_16BIT else {}),
                 **(EL_8BIT_EK if BIT == 8 else {})}),
    ("el_kirpik", BIT, {"advanced_options:calibration_iterations": 5}),
    # Avuç bulucu (el_bulucu.py): 8 bit; küçültme + renk katmanları ve çıkış evrişimleri 16 bit (AVUC_16BIT)
    ("avuc", 8, {"advanced_options:calibration_iterations": 10,
                 **({"advanced_options:output_feature_16bit_names_list": AVUC_16BIT} if AVUC_16BIT else {})}),
    # Avuç bulucunun kartta ilk C7x çağrısında takılmasına karşı denemeler (AVUC_DENEME; kart 11_00_06_00'a kilitli):
    #   avuc_a: bugünkü model, PRelu'lar CPU'da (TIDL-2990: PReLU eğimi yanlış okunur, "Random bias")
    #   avuc_c: avuc_hazirla.py --yeniden-yaz (asimetrik dolgu -> 7x7 simetrik, TIDL-8902/4271; PRelu -> Relu/Mul/Add)
    #   avuc_c16: avuc_c, tümü 16 bit
    ("avuc_a", 8, {"advanced_options:calibration_iterations": 10, "deny_list:layer_type": "PRelu",
                   **({"advanced_options:output_feature_16bit_names_list": AVUC_16BIT} if AVUC_16BIT else {})}),
    ("avuc_c", 8, {"advanced_options:calibration_iterations": 10,
                   **({"advanced_options:output_feature_16bit_names_list": AVUC_16BIT} if AVUC_16BIT else {})}),
    ("avuc_c16", 16, {"advanced_options:calibration_iterations": 10}),
    ("poz", 8, {"advanced_options:calibration_iterations": 4,     # TI: 12; PC'de çok yavaş, 4 yeterli
                "advanced_options:activation_clipping": 1, "advanced_options:weight_clipping": 1,
                "advanced_options:bias_calibration": 1, "advanced_options:pre_batchnorm_fold": 1,
                "advanced_options:high_resolution_optimization": 0,
                "advanced_options:output_feature_16bit_names_list": POZ_16BIT,
                "object_detection:meta_arch_type": 6,
                "object_detection:meta_layers_names_list": os.path.abspath("onnx/poz.prototxt"),
                "object_detection:confidence_threshold": 0.3, "object_detection:top_k": 200}),
]


AVUC_DENEME = {"avuc_a": "avuc", "avuc_c": "avuc_c", "avuc_c16": "avuc_c"}     # derleme adı -> onnx/<ad>.onnx
# avuc_kes/<ad>: avuc_kes.py'nin kesitleri (onnx/avuc_kes/<ad>.onnx), avucun kalibrasyon kareleriyle
# avuc_d: küçültme modelin dışında (avuc_hazirla.py --dis-kucultme; giriş 192x192, el_bulucu.avuc_girisi_192), BIT
# bitle; avuc_kes_d/<ad>: onun kesitleri. 8 bitte ön kısım ve çıkışlar 16 bit.
_d_onnx = onnx.load("onnx/avuc_d.onnx", load_external_data=False) if os.path.exists("onnx/avuc_d.onnx") else None
AVUC_D_16BIT = ", ".join([o for n in _d_onnx.graph.node if n.op_type != "Constant" and n.name.startswith("on_/")
                          for o in n.output] + ["skor8", "kutu8", "skor16", "kutu16"]) if _d_onnx is not None else ""
ISLER += [("avuc_d", BIT, {"advanced_options:calibration_iterations": 10,
                           **({"advanced_options:output_feature_16bit_names_list": AVUC_D_16BIT} if BIT == 8 else {})})]
ISLER += [(s, BIT, {"advanced_options:calibration_iterations": 10}) for s in SECILEN
          if s.startswith("avuc_kes/") or s.startswith("avuc_kes_d/")]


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
    model = f"onnx/{AVUC_DENEME.get(ad, ad)}.onnx"
    ornekler = sorted(glob.glob(f"kalibrasyon/{'avuc' if ad in AVUC_DENEME or ad.startswith('avuc_kes') or ad == 'avuc_d' else ad}/*.npz"))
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
    kucult = oturum.get_inputs()[0].shape[-1] == 192            # avuc_d ve kesitleri: küçültme dışarıda
    if kucult:
        sys.path.insert(0, os.path.abspath("cekirdek"))
        from el_bulucu import avuc_girisi_192
    for f in ornekler:
        d = dict(np.load(f))
        if kucult:
            d["y"], d["uv"] = avuc_girisi_192(d["y"], d["uv"])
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
