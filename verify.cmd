@echo off
cd /d "%~dp0"
".venv\clean\Scripts\python.exe" -B scripts\round1_review.py
if errorlevel 1 pause
