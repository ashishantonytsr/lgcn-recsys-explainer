#!/usr/bin/env bash
set -e

echo "=== Checking Python ==="

if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON=python
else
    echo "Python not found. Install Python."
    exit 1
fi

$PYTHON --version
$PYTHON -m pip --version

echo
echo "=== Creating virtual environment ==="
if [ ! -d ".venv" ]; then
    $PYTHON -m venv .venv
else
    echo ".venv already exists"
fi

echo
echo "=== Activating virtual environment ==="
source .venv/bin/activate

echo
echo "=== Installing base dependencies ==="
python -m pip install --upgrade pip
pip install -r requirements.txt --upgrade --upgrade-strategy only-if-needed

echo
echo "=== Installing build tools (if missing) ==="
pip show wheel >/dev/null 2>&1 || pip install wheel
pip show ninja >/dev/null 2>&1 || pip install ninja
pip show setuptools >/dev/null 2>&1 || pip install setuptools

echo
echo "=== Detecting PyTorch ==="
TORCH=$($PYTHON -c "import torch; print(torch.__version__.split('+')[0])" 2>/dev/null || echo "")

if [ -z "$TORCH" ]; then
    echo "PyTorch not found. Installing CPU version..."
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    TORCH=$($PYTHON -c "import torch; print(torch.__version__.split('+')[0])")
fi

echo "Detected TORCH version: $TORCH"

echo
echo "=== Detecting CUDA ==="
CUDA=$($PYTHON -c "import torch; print('cpu' if not torch.cuda.is_available() or not torch.version.cuda else 'cu'+torch.version.cuda.replace('.',''))")

echo "Detected CUDA: $CUDA"

echo
echo "=== Installing pyg-lib (if missing) ==="
pip show pyg-lib >/dev/null 2>&1 || pip install pyg-lib -f https://data.pyg.org/whl/nightly/torch-${TORCH}+${CUDA}.html

echo
echo "=== Installing torch-geometric (if missing) ==="
pip show torch-geometric >/dev/null 2>&1 || pip install torch-geometric

echo
echo "=== Running Streamlit app ==="
streamlit run app.py