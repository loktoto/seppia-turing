@echo off
cd /d "%~dp0"
python "%~dp0local.py" stop
if errorlevel 1 pause
