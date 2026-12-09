@echo off
rem Builds the GNR Finder program (sem_gui\target\release\sem_stitch_gui.exe) and puts a
rem "GNR Finder" shortcut on the desktop. Needs Rust + MinGW (already installed on this PC).
cd /d "%~dp0sem_gui"
echo Building GNR Finder ... (first time ~2-5 min)
cargo build --release > "%~dp0build_log.txt" 2>&1
if errorlevel 1 (
  echo.
  echo BUILD FAILED - see build_log.txt
  type "%~dp0build_log.txt" | findstr /i "error"
  pause
  exit /b 1
)
set EXE=%~dp0sem_gui\target\release\sem_stitch_gui.exe
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\GNR Finder.lnk'); $s.TargetPath='%EXE%'; $s.WorkingDirectory='%~dp0sem_gui\target\release'; $s.IconLocation='%EXE%,0'; $s.Save()"
echo Done. Start "GNR Finder" from the desktop.
echo DONE> "%~dp0build_done.txt"
timeout /t 5 >nul
