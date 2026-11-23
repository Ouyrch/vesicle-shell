@echo off
chcp 65001 >nul
title 囊泡分割工具
cd /d "%~dp0"
echo.
echo   囊泡分割工具 — 启动中
echo   浏览器会自动打开 http://127.0.0.1:8765
echo   关闭这个黑窗口即退出工具
echo.
start "" http://127.0.0.1:8765
"C:\Users\oy763\.conda\envs\pytorch-learning\python.exe" app\server.py 8765
pause
