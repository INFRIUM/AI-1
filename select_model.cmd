@echo off
REM AI1 model viewer (public-data results). Usage: select_model.cmd [A1..E1]
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
chcp 65001 >nul
IOTISO\Scripts\python.exe src\ai1_models.py %*
