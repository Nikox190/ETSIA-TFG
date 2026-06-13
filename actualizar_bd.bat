@echo off
REM Ejecuta el controlador de actualizaciones con la configuracion local.
REM Carga variables MySQL y escribe el estado/logs definidos en config/update.toml.
setlocal
pushd "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No encuentro .venv\Scripts\python.exe
    echo Ejecuta preparar_app.bat o crea el entorno virtual antes de actualizar la base de datos.
    echo.
    pause
    exit /b 1
)

echo == Actualizacion de base de datos ==
echo Ejecutando actualizacion manual...
echo.

if not exist "config\mysql_env.bat" (
    echo [ERROR] No encuentro config\mysql_env.bat
    echo Crea ese archivo con las variables MYSQL_* antes de actualizar la base de datos.
    echo Puedes copiar config\mysql_env.example.bat como plantilla.
    echo.
    pause
    exit /b 1
)

call "config\mysql_env.bat"

".venv\Scripts\python.exe" -m automation.update_controller --force
set EXIT_CODE=%ERRORLEVEL%

echo.
echo Logs:
echo   logs\update_controller.log
echo   data\update_runs\
echo.

if not "%EXIT_CODE%"=="0" (
    echo [ERROR] La actualizacion termino con errores. Revisa los logs anteriores.
    echo.
    pause
) else (
    echo Actualizacion terminada.
    echo.
    pause
)

popd
exit /b %EXIT_CODE%
