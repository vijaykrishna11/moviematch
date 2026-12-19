#!/usr/bin/env bash
# A Python 3.12 environment for the Triton benchmark on Colab.
#
# PyTriton's bundled Triton server runs Python models through a stub built for Python 3.12 and
# older; Colab's own Python is 3.13, which the stub cannot load ("No module named '_socket'").
# This installs the distribution's Python 3.12 next to it and a venv with what the benchmark needs.
set -euo pipefail
VENV=${1:-/content/py312}
. /etc/os-release && echo "OS: $PRETTY_NAME"
export DEBIAN_FRONTEND=noninteractive
apt-get -qq update
if ! apt-get -qq install -y python3.12 python3.12-venv python3.12-dev >/dev/null 2>&1; then
  apt-get -qq install -y software-properties-common >/dev/null
  add-apt-repository -y ppa:deadsnakes/ppa >/dev/null
  apt-get -qq update
  apt-get -qq install -y python3.12 python3.12-venv python3.12-dev >/dev/null
fi
python3.12 -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip
"$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cu130
"$VENV/bin/pip" install -q tensorrt-cu13 nvidia-pytriton "tritonclient[grpc,http]" perf-analyzer \
  pandas scipy pyyaml
"$VENV/bin/python" -c "import sys, torch, tensorrt, pytriton; print(sys.version.split()[0], torch.__version__, tensorrt.__version__)"
