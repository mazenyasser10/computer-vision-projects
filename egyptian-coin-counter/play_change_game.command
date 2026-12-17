#!/bin/sh
# Double-click (macOS) or run ./play_change_game.command (Linux) to play "Count your change".
# The first run sets up a private Python environment in .venv; later runs start at once.
cd "$(dirname "$0")" || exit 1
PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
    echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and run this again."
    exit 1
fi
if ! "$PY" -c "import tkinter" 2>/dev/null; then
    echo "This Python has no Tk. On Ubuntu/Debian: sudo apt install python3-tk. On macOS use the python.org installer."
    exit 1
fi
if [ ! -x .venv/bin/python ]; then
    echo "Setting up the game for the first time, please wait..."
    "$PY" -m venv .venv && .venv/bin/python -m pip install --disable-pip-version-check -q -r requirements.txt \
        || { echo "Setup failed. Check the internet connection and try again."; rm -rf .venv; exit 1; }
fi
exec .venv/bin/python change_game_gui.py
