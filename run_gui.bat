@echo off
rem Start the GUI with a console window (use this when something looks broken:
rem the console shows the log that the console-free shortcut hides).
setlocal
cd /d "%~dp0"

where conda >nul 2>&1
if %ERRORLEVEL%==0 (
    conda run --no-capture-output -n tomo python app\workbench.py 8765 --open-browser
    goto :eof
)

if exist "%USERPROFILE%\miniconda3\envs\tomo\python.exe" (
    "%USERPROFILE%\miniconda3\envs\tomo\python.exe" app\workbench.py 8765 --open-browser
    goto :eof
)
if exist "%USERPROFILE%\anaconda3\envs\tomo\python.exe" (
    "%USERPROFILE%\anaconda3\envs\tomo\python.exe" app\workbench.py 8765 --open-browser
    goto :eof
)

echo No conda env "tomo" found. Run install.ps1 first, or edit this file.
pause
