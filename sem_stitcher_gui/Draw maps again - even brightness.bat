@echo off
rem Draw stitched maps again with EVEN BRIGHTNESS AND CONTRAST (v2): full-resolution shading, neighbours matched
rem in their overlaps. Positions are kept (no new stitching). Afterwards the aligned before map of the results
rem folders that use these maps is drawn again too. Close GNR Finder first.
rem Double-click: the before + after maps set in GNR Finder.  Or drop picture folders onto this file.
cd /d "%~dp0"
set "PY=%~dp0python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Python\bin\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -W ignore -u even_brightness.py redraw %*
echo.
echo Finished. Start GNR Finder again.
echo DONE> "%~dp0redraw_done.txt"
pause
