"""Proje kökü ve kod klasörleri.

Betikler klasörlere ayrıldı (cekirdek/, kart/, egitim/, derleme/, deneyler/, pc/, teslim/). Her betik başında bu modülü
içe aktarır; o da bütün kod klasörlerini içe aktarma yoluna ekler, böylece modüller eskisi gibi düz adla
(`import ortak`, `import tanima`) bulunur. Veri ve model yolları (autsl/, ozellik/, onnx/, artifacts_16/ ...) proje
kökünden çalıştırıldığı varsayılarak görelidir: komutlar isaret_dili_v3/ içinde çalıştırılır.
"""
import sys
from pathlib import Path

PROJE = Path(__file__).resolve().parent
KLASORLER = ("cekirdek", "kart", "egitim", "derleme", "deneyler", "pc", "teslim")
for _k in reversed(KLASORLER):
    if str(PROJE / _k) not in sys.path:
        sys.path.insert(0, str(PROJE / _k))

ONNX = PROJE / "onnx"                  # ONNX modelleri
ARTIFACTS = PROJE / "artifacts_16"     # kart için derlenmiş modeller (TIDL 11_00_06_00)
