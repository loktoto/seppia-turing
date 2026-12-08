@echo off
cd /d "%~dp0"
python "%~dp0local.py" start --profile "%~dp0profile-dflash2.json" --open
if errorlevel 1 pause
