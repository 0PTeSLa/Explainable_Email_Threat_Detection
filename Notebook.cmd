@echo off
cd /d "%~dp0"
set JUPYTER_RUNTIME_DIR=%CD%\.cache\runtime
.venv\Scripts\python -m jupyterlab Mail_Spam_Detection.ipynb

