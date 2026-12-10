@echo off
D:\BioLLM\.venv\Scripts\python.exe -c "import numpy, yaml; print('numpy', numpy.__version__); print('yaml ok')"
if errorlevel 1 echo DEPS NOT READY
