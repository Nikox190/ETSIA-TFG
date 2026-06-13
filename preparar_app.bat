@echo off
REM Prepara dependencias Python y frontend para ejecutar ETSIA Chat en local.
REM No arranca la aplicacion; solo deja listo el entorno.
setlocal
pushd "%~dp0"

echo == Preparacion de ETSIA Chat ==
echo.

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] No encuentro .venv\Scripts\python.exe
    echo Crea el entorno virtual primero, por ejemplo:
    echo   py -m venv .venv
    echo.
    pause
    exit /b 1
)

echo Instalando dependencias Python...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [ERROR] Fallo instalando dependencias Python.
    echo.
    pause
    exit /b 1
)

set "NPM_CMD=npm.cmd"
where npm.cmd >nul 2>nul
if errorlevel 1 set "NPM_CMD=npm"
where %NPM_CMD% >nul 2>nul
if errorlevel 1 (
    echo.
    echo [AVISO] No encuentro npm. Instala Node.js si quieres usar la interfaz web React.
    echo Puedes seguir usando el backend con launch_app.py --backend-only.
    echo.
    pause
    exit /b 0
)

echo.
echo Instalando dependencias del frontend...
pushd web
call %NPM_CMD% install
if errorlevel 1 (
    popd
    echo.
    echo [ERROR] Fallo instalando dependencias del frontend.
    echo.
    pause
    exit /b 1
)
popd

echo.
echo Preparacion terminada.
echo Ya puedes abrir la aplicacion con abrir_app.bat
echo.
pause

popd
exit /b 0
