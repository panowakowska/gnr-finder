@echo off
rem Back to the previous brightness setup of a map (undo "Even brightness - try.bat").
rem Drop the PICTURE FOLDER of the map (or its _gnr_finder_map folder) onto this file.
cd /d "%~dp0"
set "PY=%~dp0python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Python\bin\python.exe"
if not exist "%PY%" set "PY=python"
for %%D in (%*) do "%PY%" -W ignore even_brightness.py restore "%%~D"
echo.
echo Re-render the map(s) in GNR Finder to see the previous look again.
pause
