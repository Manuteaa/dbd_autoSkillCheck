@echo off
cd /d "%~dp0"
echo WARNING: Sends spacebar inputs when a matching window is in focus.
echo Press F8 to pause and F9 to stop.
python -m dbd.predictive_macro --live --monitor 1 --window-contains "Dead by Daylight" --debug-dir debug_shots
pause
