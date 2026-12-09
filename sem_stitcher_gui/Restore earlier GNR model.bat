@echo off
rem Use an earlier GNR model again (every trained model is kept in model_history\).
cd /d "%~dp0"
set "PY=%~dp0python\python.exe"
if not exist "%PY%" set "PY=%LOCALAPPDATA%\Python\bin\python.exe"
if not exist "%PY%" set "PY=python"
echo Models kept on this computer (1 = newest):
echo.
"%PY%" -W ignore gnr_ml.py restore --list
echo.
echo Type the NUMBER of the model to use again, or  original  for the model the program came with.
echo Just press Enter to cancel.
set "W="
set /p "W=Model: "
if "%W%"=="" goto end
set "RES="
if exist "%~dp0..\result\compare\candidates.csv" set "RES=%~dp0..\result\compare"
if exist "%USERPROFILE%\Documents\GNR Finder results\compare\candidates.csv" set "RES=%USERPROFILE%\Documents\GNR Finder results\compare"
if defined RES goto withres
"%PY%" -W ignore gnr_ml.py restore %W%
goto done
:withres
echo.
echo Restoring and re-sorting the candidate list in %RES% (takes a few minutes) ...
"%PY%" -W ignore gnr_ml.py restore %W% --results "%RES%"
:done
echo.
echo Close GNR Finder and open it again to see the list in the order of the restored model.
:end
pause
