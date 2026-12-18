@echo off
setlocal
python.exe -X utf8 "%~dp0encode.py" %*
exit /b %errorlevel%
