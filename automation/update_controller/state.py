from __future__ import annotations

# Estado persistente de la ultima ejecucion del controlador de actualizaciones.
# Este fichero es la memoria minima del scheduler: guarda ultima ejecucion,
# estado por rama, reglas anuales ya consumidas y huella de configuracion.

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


STATE_VERSION = 1


@dataclass(frozen=True)
class UpdateState:
    # Estado durable en data/update_state.json. Se mantiene pequeno para que pueda
    # repararse manualmente si una ejecucion queda interrumpida.
    version: int = STATE_VERSION
    last_run_id: str | None = None
    last_started_at: datetime | None = None
    last_finished_at: datetime | None = None
    last_status: str | None = None
    branch_status: dict[str, str] = field(default_factory=dict)
    annual_occurrences_fired: tuple[str, ...] = ()
    last_config_path: str | None = None
    last_config_fingerprint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        # Serializacion explicita para conservar datetimes en ISO y tuplas como listas JSON.
        payload = asdict(self)
        for key in ("last_started_at", "last_finished_at"):
            if payload[key] is not None:
                payload[key] = payload[key].isoformat()
        payload["annual_occurrences_fired"] = list(self.annual_occurrences_fired)
        return payload


def load_state(path: Path) -> UpdateState:
    # Si no hay estado, esta corrupto o pertenece a otra version, se arranca limpio.
    if not path.exists():
        return UpdateState()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return UpdateState()
    if int(raw.get("version") or 0) != STATE_VERSION:
        return UpdateState()
    return state_from_dict(raw)


def state_from_dict(raw: dict[str, Any]) -> UpdateState:
    # Reconstruye el dataclass con datetimes aware en UTC para que schedule.py
    # pueda comparar instantes sin depender de zona local del sistema.
    return UpdateState(
        version=STATE_VERSION,
        last_run_id=raw.get("last_run_id"),
        last_started_at=_parse_dt(raw.get("last_started_at")),
        last_finished_at=_parse_dt(raw.get("last_finished_at")),
        last_status=raw.get("last_status"),
        branch_status=dict(raw.get("branch_status") or {}),
        annual_occurrences_fired=tuple(raw.get("annual_occurrences_fired") or ()),
        last_config_path=raw.get("last_config_path"),
        last_config_fingerprint=raw.get("last_config_fingerprint"),
    )


def write_state(path: Path, state: UpdateState) -> None:
    # Escritura simple del snapshot; runner.py decide cuando es seguro persistirlo.
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def build_finished_state(
    previous: UpdateState,
    *,
    run_id: str,
    started_at: datetime,
    finished_at: datetime,
    status: str,
    branch_status: dict[str, str],
    consumed_occurrences: tuple[str, ...],
    config_path: Path,
    config_fingerprint: str,
) -> UpdateState:
    # Construye el siguiente snapshot tras una ejecucion finalizada y marca como
    # consumidas las ocurrencias anuales que dispararon este run.
    fired = tuple(sorted(set(previous.annual_occurrences_fired).union(consumed_occurrences)))
    return UpdateState(
        last_run_id=run_id,
        last_started_at=started_at.astimezone(timezone.utc),
        last_finished_at=finished_at.astimezone(timezone.utc),
        last_status=status,
        branch_status=branch_status,
        annual_occurrences_fired=fired,
        last_config_path=str(config_path),
        last_config_fingerprint=config_fingerprint,
    )


def _parse_dt(value: str | None) -> datetime | None:
    # Normaliza cualquier fecha recuperada del JSON a UTC aware.
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)
