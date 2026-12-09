@echo off
rem Teach the GNR check from your G / X decisions (review.csv) and re-order the candidate list.
rem Double-click: uses ..\result\compare.  Or drop one or more results folders onto this file.
cd /d "%~dp0"
set PY=%LOCALAPPDATA%\Python\bin\python.exe
if not exist "%PY%" set PY=python
if "%~1"=="" (
  "%PY%" -W ignore gnr_ml.py train "%~dp0..\result\compare"
) else (
  "%PY%" -W ignore gnr_ml.py train %*
)
echo.
echo Re-open the results folder in GNR Finder to see the new order (likely GNRs first).
pause
