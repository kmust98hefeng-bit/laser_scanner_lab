@echo off
setlocal
if /i "%~1"=="workflow" goto workflow
set "LUMA_RELEASES=%~dp0releases"
set "LUMA_APP="
for /f "delims=" %%P in ('powershell.exe -NoProfile -Command "(ConvertFrom-Json -InputObject (Get-Content -LiteralPath (Join-Path $env:LUMA_RELEASES 'current.json') -Raw)).application_relative_path"') do set "LUMA_APP=%LUMA_RELEASES%\%%P"
if not defined LUMA_APP goto missing
if not exist "%LUMA_APP%" goto missing
start "" "%LUMA_APP%" --data-dir "%~dp0." --page stereo %*
exit /b %errorlevel%

:workflow
set "LUMA_PYTHON=D:\annaconda\python.exe"
if not exist "%LUMA_PYTHON%" set "LUMA_PYTHON=%~dp0.build\venv\Scripts\python.exe"
if not exist "%LUMA_PYTHON%" set "LUMA_PYTHON=python"
"%LUMA_PYTHON%" -X utf8 "%~dp0scripts\scanner_workbench.py" --data-dir "%~dp0." --page calibration --calibration-tab workflow %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:missing
echo Cannot open the current release. Check releases\current.json and its LumaScanner.exe.
pause
exit /b 1
