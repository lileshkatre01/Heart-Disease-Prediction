@echo off
cd /d "%~dp0"
if exist "C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe" (
    "C:\Users\ASUS\AppData\Local\Programs\Python\Python313\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
) else (
    python -m uvicorn app:app --host 127.0.0.1 --port 8000
)
pause
