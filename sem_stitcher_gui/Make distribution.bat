@echo off
rem Makes a GNR Finder copy for colleagues (program + scripts + model + its own Python), zipped:
rem   ..\GNR Finder distribution\GNR_Finder_<date>.zip
rem Close GNR Finder first. The first run downloads Python and its packages (~5 min), later runs take ~1 min.
cd /d "%~dp0"
echo Making the GNR Finder distribution ... (log: dist_log.txt)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0make_distribution.ps1"
type "%~dp0dist_done.txt"
timeout /t 10
