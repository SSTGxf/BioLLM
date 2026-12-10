@echo off
REM BioLLM Sinclair v0.1 training on Seth's PC. Resumes from checkpoint.
cd /d D:\BioLLM
D:\BioLLM\.venv\Scripts\python.exe -u src\train.py --config configs\sinclair.yaml --resume > model\sinclair-v0.1\train_pc.log 2>&1
