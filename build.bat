@echo off
wsl --cd "%~dp0." -- bash ./_build.sh
exit /b %errorlevel%