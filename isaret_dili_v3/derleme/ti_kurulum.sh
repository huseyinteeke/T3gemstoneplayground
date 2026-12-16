#!/usr/bin/env bash
# ti_kurulum.sh — TI derleme araçlarını (edgeai-tidl-tools 11_00_06_00, AM67A) kurar.
# WSL içindeki Ubuntu 22.04'te BİR KEZ çalıştırılır:  bash derleme/ti_kurulum.sh
# Videoları kartın gördüğü gibi (YUV) okumak için PyAV (av) da kurulur. Eski kurulum varsa yalnızca:
#     source ~/ti_ortam.sh && pip install av==13.1.0
# Sonra her yeni terminalde:  source ~/ti_ortam.sh
set -euo pipefail

REL=11_00_06_00
BASE=https://software-dl.ti.com/jacinto7/esd/tidl-tools/$REL

echo "== 1/4 Sistem paketleri (şifren sorulabilir)"
sudo apt-get update -q
sudo apt-get install -y -q python3-venv python3-pip libyaml-cpp-dev libglib2.0-dev graphviz curl

echo "== 2/4 Python ortamı: ~/ti_env"
python3 -m venv ~/ti_env
source ~/ti_env/bin/activate
pip install -q --upgrade pip
pip install -q numpy==1.23.0 pyyaml protobuf==3.20.3 onnx==1.14.0 \
    opencv-python-headless==4.8.1.78 flatbuffers==1.12.0 av==13.1.0
pip install -q "$BASE/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"

echo "== 3/4 AM67A derleme araçları: ~/tidl_tools_am67a"
mkdir -p ~/tidl_tools_am67a
cd ~/tidl_tools_am67a
curl -sSL -o tidl_tools.tar.gz "$BASE/TIDL_TOOLS/AM67A/tidl_tools.tar.gz"
tar -xzf tidl_tools.tar.gz
rm tidl_tools.tar.gz
cd tidl_tools
[ -e libvx_tidl_rt.so.1.0 ] || ln -s libvx_tidl_rt.so libvx_tidl_rt.so.1.0

echo "== 4/4 Ortam dosyası: ~/ti_ortam.sh"
cat > ~/ti_ortam.sh <<EOF
source ~/ti_env/bin/activate
export SOC=am67a
export TIDL_TOOLS_PATH=\$HOME/tidl_tools_am67a/tidl_tools
export LD_LIBRARY_PATH=\$TIDL_TOOLS_PATH:\${LD_LIBRARY_PATH:-}
EOF

source ~/ti_ortam.sh
python3 -c "import onnxruntime as rt; print('Sağlayıcılar:', rt.get_available_providers())"
echo "Kurulum bitti. Her yeni terminalde önce:  source ~/ti_ortam.sh"
