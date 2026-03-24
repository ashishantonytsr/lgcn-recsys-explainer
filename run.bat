@echo off
setlocal

echo === Checking Python ===
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo Python not found. Please install Python and ensure it's added to PATH.
    exit /b 1
)

echo.
echo === Current Python Version ===
python --version
python -m pip --version

@REM echo.
@REM echo === Updating Python to latest (via winget) ===
@REM where winget >nul 2>nul
@REM if %errorlevel% neq 0 (
@REM     echo winget not available. Skipping Python upgrade.
@REM ) else (
@REM     winget upgrade -e --id Python.Python.3
@REM )

echo.
echo === Creating virtual environment ===
if not exist .env (
    python -m venv .env
) else (
    echo .env already exists
)

echo.
echo === Activating virtual environment ===
call .\.env\Scripts\activate

if %errorlevel% neq 0 (
    echo Failed to activate virtual environment
    exit /b 1
)

echo.
echo === Installing base dependencies ===
python -m pip install --upgrade pip

REM Only install if requirements not already satisfied
pip install -r requirements.txt --exists-action i

if %errorlevel% neq 0 (
    echo Dependency installation failed
    exit /b 1
)

echo.
echo === Installing build tools ===

pip show wheel >nul 2>nul || pip install wheel
pip show ninja >nul 2>nul || pip install ninja
pip show setuptools >nul 2>nul || pip install setuptools

echo.
echo === Detecting PyTorch version ===
for /f "delims=" %%i in ('python -c "import torch; print(torch.__version__.split('+')[0])" 2^>nul') do set TORCH=%%i

if "%TORCH%"=="" (
    echo PyTorch not found. Installing CPU version...
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

    for /f "delims=" %%i in ('python -c "import torch; print(torch.__version__.split('+')[0])"') do set TORCH=%%i
)

echo Detected TORCH version: %TORCH%

echo.
echo === Detecting CUDA ===
for /f "delims=" %%i in ('python -c "import torch; print('cpu' if not torch.cuda.is_available() or not torch.version.cuda else 'cu'+torch.version.cuda.replace('.',''))"') do set CUDA=%%i
echo Detected CUDA: %CUDA%

echo.
echo === Installing pyg-lib (matched) ===
pip show pyg-lib >nul 2>nul || pip install pyg-lib -f https://data.pyg.org/whl/nightly/torch-%TORCH%+%CUDA%.htmlpip install pyg-lib -f https://data.pyg.org/whl/nightly/torch-%TORCH%+%CUDA%.html

echo.
echo === Installing torch-geometric ===
pip show torch-geometric >nul 2>nul || pip install torch-geometric

if %errorlevel% neq 0 (
    echo PyG installation failed
    exit /b 1
)

echo.
echo === Running Streamlit app ===
streamlit run app.py

endlocal