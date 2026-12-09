@echo off
REM AI1 live runner (B2). Settings: .env.ai1 (AI2_B2_URL, AI2_B2_TOKEN, AI1_BRIDGES). Put HW impact folders in data\hw_inbox. Stop: Ctrl+C
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
chcp 65001 >nul
IOTISO\Scripts\python.exe -u src\ai1_b2_live.py --watch data\hw_inbox %*
