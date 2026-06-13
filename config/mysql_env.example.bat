@echo off
REM Plantilla de variables MySQL consumida por los lanzadores .bat.
REM Copiar como mysql_env.bat y ajustar credenciales locales.
rem Copia este archivo como config\mysql_env.bat y ajusta la password local.
set "MYSQL_HOST=127.0.0.1"
set "MYSQL_PORT=3306"
set "MYSQL_USER=etsia_app"
set "MYSQL_PASSWORD=<password>"
set "MYSQL_DATABASE=etsia_tabular"
set "MYSQL_CHARSET=utf8mb4"
