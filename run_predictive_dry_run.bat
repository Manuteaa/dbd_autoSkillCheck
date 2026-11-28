@echo off
cd /d "%~dp0"
python -m dbd.predictive_macro --dry-run --monitor 1 --any-window --debug-dir debug_shots
pause
