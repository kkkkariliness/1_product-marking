@echo off
cd /d "%~dp0"
".venv\clean\Scripts\python.exe" -B -X utf8 scripts\round3_labels.py review
if errorlevel 1 pause
