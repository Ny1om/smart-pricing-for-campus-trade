@echo off
title Campus-Trade Frontend

cd /d "%~dp0campus-trade-frontend"

if not exist "node_modules\" (
    echo Installing frontend dependencies...
    call npm install
)

echo Starting frontend...
npm run dev
pause
