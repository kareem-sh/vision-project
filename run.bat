@echo off
rem Usage:  run            (camera)
rem         run path       (image, folder or video)
cd /d "%~dp0"

set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

set "SOURCE=%~1"
if "%SOURCE%"=="" set "SOURCE=0"

"%PY%" -m ar_wordsearch --source "%SOURCE%"
if errorlevel 1 pause
