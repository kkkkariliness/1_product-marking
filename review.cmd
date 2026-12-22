@echo off
cd /d "%~dp0"
".venv\clean\Scripts\python.exe" -B scripts\readability_tool.py --tz1 --per-format 999
if errorlevel 1 pause
