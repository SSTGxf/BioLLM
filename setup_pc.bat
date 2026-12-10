@echo off
REM BioLLM training setup on Seth's PC. Creates a venv and installs CPU torch.
set PY=C:\Users\seths\AppData\Local\Programs\Python\Python313\python.exe
set VENV=D:\BioLLM\.venv

if not exist "%VENV%\Scripts\python.exe" (
  echo Creating venv...
  "%PY%" -m venv "%VENV%"
  if errorlevel 1 (
    echo VENV CREATE FAILED
    exit /b 1
  )
) else (
  echo Venv already exists.
)

echo Installing torch CPU from PyTorch index...
"%VENV%\Scripts\python.exe" -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
  echo TORCH INSTALL FAILED
  exit /b 1
)

echo Installing numpy and pyyaml from PyPI...
"%VENV%\Scripts\python.exe" -m pip install --quiet numpy pyyaml
if errorlevel 1 (
  echo PIP INSTALL FAILED
  exit /b 1
)

echo Verifying...
"%VENV%\Scripts\python.exe" -c "import torch, numpy, yaml; print('torch', torch.__version__); print('numpy', numpy.__version__); print('threads', torch.get_num_threads())"
echo SETUP DONE
