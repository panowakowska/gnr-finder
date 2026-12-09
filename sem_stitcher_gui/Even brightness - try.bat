@echo off
rem TEST: even brightness + contrast over a whole map (see even_brightness.py / README.txt).
rem Drop the PICTURE FOLDER of a stitched map (or its _gnr_finder_map folder) onto this file.
rem The previous setup is kept in _gnr_finder_map\_previous_brightness\ ("Even brightness - undo.bat").
cd /d "%~dp0"
set "PY=%~dp0python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Python\bin\python.exe"
if not exist "%PY%" set "PY=python"
if "%~1"=="" (
  echo Drop the picture folder of a stitched map onto this file.
  pause
  exit /b 1
)
for %%D in (%*) do (
  echo.
  echo === %%~D
  "%PY%" -W ignore even_brightness.py check "%%~D"
  "%PY%" -W ignore even_brightness.py apply "%%~D"
)
echo.
echo Now in GNR Finder: re-render the map(s) ("Re-render" / change the map quality) and search again,
echo best into a NEW results folder, so you can compare with the previous search.
pause
