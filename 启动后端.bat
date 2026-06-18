@echo off
title Campus-Trade Backend

set "JAVA_HOME=C:\Program Files\Microsoft\jdk-17.0.11.9-hotspot"
set "PATH=C:\Windows\System32;%JAVA_HOME%\bin;%PATH%"

cd /d "%~dp0campus-trade-backend"
echo Starting backend... (wait for "Started" message)
echo Using JAVA_HOME: %JAVA_HOME%
java -version
echo.
call mvnw.cmd spring-boot:run
pause
