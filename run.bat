@echo off
rem The Python environment lives in a short path: Windows can't load some parts from long ones.
cd /d "%~dp0"
set "VENV=%USERPROFILE%\.letterquest-overlay\venv"
if not exist "%VENV%\installed.txt" (
  echo Setting up, this happens once...
  if not exist "%VENV%\Scripts\python.exe" python -m venv "%VENV%" || goto fail
  "%VENV%\Scripts\python" -m pip install --disable-pip-version-check -r requirements.txt || goto fail
  echo ok> "%VENV%\installed.txt"
)
"%VENV%\Scripts\python" -m overlay
if errorlevel 1 goto fail
exit /b
:fail
echo.
echo Something went wrong, see above.
pause
