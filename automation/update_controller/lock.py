from __future__ import annotations

# Lock de fichero para impedir ejecuciones simultaneas del controlador.
# Usa creacion atomica del archivo: si ya existe, el proceso actual se marca
# como skipped_locked y no intenta tocar backups, temporales ni datos finales.

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass
class ExecutionLock:
    # Guarda el descriptor abierto para poder liberar el lock aunque el path ya exista.
    path: Path
    fd: int | None = None

    def acquire(self) -> bool:
        # O_CREAT | O_EXCL hace que la adquisicion sea atomica entre procesos.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            self.fd = os.open(str(self.path), flags)
        except FileExistsError:
            return False
        # El contenido del lock ayuda a diagnosticar que proceso lo creo.
        payload = f"pid={os.getpid()}\nstarted_at={datetime.now(timezone.utc).isoformat()}\n"
        os.write(self.fd, payload.encode("utf-8"))
        return True

    def release(self) -> None:
        # Cierra el descriptor antes de borrar el fichero para liberar recursos
        # en Windows, donde los archivos abiertos tienen semantica mas estricta.
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        try:
            # Si alguien lo borro manualmente, liberar el lock sigue siendo idempotente.
            self.path.unlink()
        except FileNotFoundError:
            pass

    def __enter__(self) -> "ExecutionLock":
        # El context manager no lanza si no adquiere; el caller debe consultar acquire()
        # cuando necesita distinguir ejecucion permitida de lock activo.
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
