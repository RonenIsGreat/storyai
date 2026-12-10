@echo off
setlocal
cd /d "%~dp0"

set "PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo StoryAI virtual environment was not found at:
    echo   %PYTHON%
    echo.
    echo Follow the Setup section of README.md to create the virtual environment and install dependencies.
    pause
    exit /b 1
)

"%PYTHON%" -m storyai.main --config config.yaml run --full
set "RUN_EXIT_CODE=%ERRORLEVEL%"

if not "%RUN_EXIT_CODE%"=="0" echo StoryAI exited with code %RUN_EXIT_CODE%.
pause
exit /b %RUN_EXIT_CODE%
