@echo off
rem Double-click to play "Count your change". The first run sets up a private
rem Python environment in .venv (about a minute); later runs start at once.
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY goto nopython

if not exist ".venv\Scripts\pythonw.exe" (
    echo Setting up the game for the first time, please wait...
    %PY% -m venv .venv || goto nopython
    ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt || goto failed
)
start "" ".venv\Scripts\pythonw.exe" change_game_gui.py
exit /b 0

:nopython
echo Python 3 was not found. Install it from https://www.python.org/downloads/
echo (tick "Add python.exe to PATH" in the installer), then double-click this file again.
pause
exit /b 1

:failed
echo Installing the game's packages failed. Check the internet connection and try again.
if exist ".venv" rmdir /s /q ".venv"
pause
exit /b 1
