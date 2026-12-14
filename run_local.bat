@echo off
REM Double-click this file to run Seq-Sight on Windows.
REM First run: creates .venv and installs everything (5-10 minutes). Later runs start in about 20 seconds.
setlocal
cd /d "%~dp0"

set "VPY=%~dp0.venv\Scripts\python.exe"

if exist "%VPY%" goto :installed
echo Creating a Python environment in .venv ...
where py >nul 2>nul
if %errorlevel%==0 (
    py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
) else (
    python -m venv .venv
)
if not exist "%VPY%" goto :nopython

:installed
if exist ".venv\seqsight-installed.txt" goto :run
echo Installing packages (first run only, this takes a while) ...
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r requirements-dev.txt
if errorlevel 1 goto :failed
echo installed> ".venv\seqsight-installed.txt"

:run
"%VPY%" run_local.py
pause
exit /b 0

:nopython
echo.
echo Python was not found. Install Python 3.12 from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH" on the first screen of the installer. Then run this file again.
pause
exit /b 1

:failed
echo.
echo Package installation failed. Scroll up for the first red error line and send it to Claude.
pause
exit /b 1
