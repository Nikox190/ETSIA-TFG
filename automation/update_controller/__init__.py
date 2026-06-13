from __future__ import annotations

# Controlador de actualizaciones tabulares/semanticas con calendario, locks,
# estado persistente, backups y limpieza de temporales.
# Este paquete expone la API minima para lanzar el controlador desde CLI,
# tests o integraciones externas sin depender de los modulos internos.

# Reexporta las piezas estables del paquete; el resto de modulos son detalles
# de implementacion de cada rama o fase de la ejecucion.
from .cli import CliArgs, parse_args
from .config import UpdateControllerConfig, load_config
from .runner import RunResult, run

__all__ = [
    "CliArgs",
    "RunResult",
    "UpdateControllerConfig",
    "load_config",
    "parse_args",
    "run",
]
