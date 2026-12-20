@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto install
echo Creating a local Python 3.12 environment...
py -3.12 -m venv .venv
if errorlevel 1 (
    echo Install Python 3.12 with the Python install manager, then retry.
    pause
    exit /b 1
)
:install
if exist ".venv\addresslab-v1.ready" goto launch
echo Installing Address Lab packages. Internet is needed on the first run.
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Installed > ".venv\addresslab-v1.ready"
:launch
".venv\Scripts\python.exe" run.py --open %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Address Lab could not start. See the message above and the README.
pause
exit /b 1
