@echo off
REM Lanza la aplicacion completa en local cargando antes el entorno MySQL.
REM Delega el arranque coordinado en launch_app.py.
setlocal
pushd "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No encuentro .venv\Scripts\python.exe
    echo Ejecuta preparar_app.bat o crea el entorno virtual antes de abrir la app.
    echo.
    pause
    exit /b 1
)

if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    set "PATH=%LOCALAPPDATA%\Programs\Ollama;%PATH%"
)

if not exist "config\mysql_env.bat" (
    echo [ERROR] No encuentro config\mysql_env.bat
    echo Crea ese archivo con las variables MYSQL_* antes de abrir la app.
    echo Puedes copiar config\mysql_env.example.bat como plantilla.
    echo.
    pause
    exit /b 1
)

call "config\mysql_env.bat"

".venv\Scripts\python.exe" launch_app.py
set EXIT_CODE=%ERRORLEVEL%

if not "%EXIT_CODE%"=="0" (
    echo.
    echo La aplicacion no pudo iniciarse. Revisa el mensaje anterior.
    echo.
    pause
)

popd
exit /b %EXIT_CODE%
