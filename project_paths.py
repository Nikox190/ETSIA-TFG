# Expone la raiz del proyecto para que lanzadores y automatizacion
# resuelvan rutas sin depender del directorio desde el que se ejecuten.
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
