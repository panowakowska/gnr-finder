@echo off
rem Puts the new GNR Finder (sem_stitch_gui_update.exe) in place. Close GNR Finder first.
cd /d "%~dp0sem_gui\target\release"
if not exist sem_stitch_gui_update.exe (echo No update waiting. & pause & exit /b 0)
copy /y sem_stitch_gui_update.exe sem_stitch_gui.exe >nul || (echo GNR Finder is still open - close it and run this again. & pause & exit /b 1)
del sem_stitch_gui_update.exe
start "" sem_stitch_gui.exe
