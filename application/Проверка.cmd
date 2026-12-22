@echo off
chcp 65001 >nul
setlocal
call "%~dp0run.cmd" --check
set "rc=%errorlevel%"
if /i not "%~1"=="--no-pause" pause
exit /b %rc%
