@echo off
cd /d "%~dp0"
".venv\clean\Scripts\python.exe" -B -m src.app
if errorlevel 1 pause
