@echo off
"%~dp0..\venv\Scripts\python.exe" -I "%~dp0dlss5cam.py" --fps 60 %*
if errorlevel 1 pause
