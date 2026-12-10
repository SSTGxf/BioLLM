@echo off
D:\BioLLM\.venv\Scripts\python.exe -c "import torch; print('torch', torch.__version__)"
if errorlevel 1 echo TORCH NOT INSTALLED YET
