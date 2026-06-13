# ETSIA Chat

Asistente academico local para consultar informacion de la Escuela Tecnica Superior de Ingenieria de la Universidad de Huelva.

Combina datos estructurados en MySQL con guias docentes indexadas en ChromaDB y usa Ollama para generar respuestas en lenguaje natural.

## Funcionalidades

- Consultas sobre horarios, aulas, examenes y calendario academico.
- Consultas sobre asignaturas, titulaciones, cursos y profesorado.
- Busqueda en guias docentes: evaluacion, temario, competencias, practicas y bibliografia.
- Interfaz web local con React y backend FastAPI.
- Actualizacion local de datos tabulares y corpus semantico.

## Requisitos

- Python 3.11 o superior.
- Node.js LTS y npm.
- MySQL 8.0 o superior.
- Ollama instalado y accesible desde el sistema.

## Instalacion

Crear un entorno virtual:

```powershell
py -m venv .venv
```

Activarlo:

```powershell
.venv\Scripts\Activate.ps1
```

Instalar dependencias Python:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Instalar dependencias del frontend:

```powershell
cd web
npm.cmd install
cd ..
```

Tambien puedes usar el preparador local:

```powershell
.\preparar_app.bat
```

## Configuracion MySQL

Copia la plantilla:

```powershell
Copy-Item config\mysql_env.example.bat config\mysql_env.bat
```

Edita `config\mysql_env.bat` con tus credenciales locales.

Crea la base de datos y usuario en MySQL:

```sql
CREATE DATABASE etsia_tabular
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

CREATE USER 'etsia_app'@'localhost'
  IDENTIFIED BY '<password>';

GRANT SELECT, INSERT, UPDATE, DELETE, CREATE, DROP, INDEX, ALTER,
  REFERENCES, LOCK TABLES, CREATE VIEW, SHOW VIEW
  ON etsia_tabular.* TO 'etsia_app'@'localhost';

FLUSH PRIVILEGES;
```

Crear el esquema:

```powershell
.venv\Scripts\python.exe -m database.mysql_admin create-schema --drop-existing
```

## Actualizar Datos

Ejecuta:

```powershell
.\actualizar_bd.bat
```

Este proceso genera datos locales, logs, backups e indices que no se suben al repositorio.

## Ejecutar La Aplicacion

```powershell
.\abrir_app.bat
```

URLs habituales:

- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8000`

## CLI

Consulta desde terminal:

```powershell
.venv\Scripts\python.exe -m rag_app.cli "que asignaturas de primero tiene el grado en ingenieria mecanica"
```

Con respuesta generativa mediante Ollama:

```powershell
.venv\Scripts\python.exe -m rag_app.cli "como se evalua bases de datos" --use-llm
```

## Tests

Instalar dependencias de desarrollo:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Ejecutar tests:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

## Estructura

```text
rag_app/                  motor RAG, API, CLI, retrieval y LLM
database/                 conexion y administracion MySQL
tabular/                  consultas sobre datos estructurados
scrapper/                 descarga y normalizacion de fuentes academicas
automation/               controlador de actualizaciones
web/                      frontend React + Vite
tests/                    pruebas automatizadas
config/                   plantillas y configuracion versionable
```

## Archivos Locales No Versionados

El proyecto genera archivos locales que no deben subirse a GitHub:

```text
.venv/
config/mysql_env.bat
logs/
backups/
u/
data/
web/node_modules/
web/dist/
*.sqlite
*.db
```
