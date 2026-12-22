@echo off
chcp 65001 >nul
setlocal
call "%~dp0run.cmd"
set "rc=%errorlevel%"
if errorlevel 1 pause
exit /b %rc%
