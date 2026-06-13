from __future__ import annotations

# Permite ejecutar el controlador con `python -m automation.update_controller`.
# Mantiene el punto de entrada fino: toda la logica real vive en cli.py/runner.py
# para que sea reutilizable desde tests o llamadas programaticas.

import sys

from .cli import main


if __name__ == "__main__":
    # Propaga el codigo de salida calculado por la CLI al proceso del sistema.
    sys.exit(main())
