@echo off
rem  run                      camera
rem  run picture-or-video      a file or a folder of images
rem  run --wasla               camera, with options (--wasla --mirror --debug)
rem  run file --debug          file with options
cd /d "%~dp0"

set "PY=%USERPROFILE%\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

set "FIRST=%~1"
if "%FIRST%"=="" goto camera
if "%FIRST:~0,2%"=="--" goto camera
"%PY%" -m ar_wordsearch --source "%~1" %2 %3 %4 %5
goto done

:camera
"%PY%" -m ar_wordsearch %*

:done
if errorlevel 1 pause
