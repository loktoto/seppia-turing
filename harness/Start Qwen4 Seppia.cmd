@echo off
cd /d "%~dp0"
python "%~dp0local.py" start --profile "%~dp0profile-seppia.json" --open
if errorlevel 1 pause
