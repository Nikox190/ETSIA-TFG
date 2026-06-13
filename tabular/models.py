from __future__ import annotations

# Modelos ligeros compartidos por la carga, salud y opciones de perfil tabular.
# No contienen logica de negocio: solo fijan el contrato entre loader,
# repositories, health, queries y consumidores externos como rag_app.

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LoadLoteResult:
    # Resumen que devuelve tabular.loader tras insertar un lote completo.
    # Lo usan CLI, automatizacion y pruebas para validar volumen cargado.
    lote_id: int
    lote_name: str
    year_cal: int
    year_exam: int
    stats: dict[str, int]
    exam_changes: dict[str, int]


@dataclass(frozen=True)
class HealthCheck:
    # Resultado estructurado de readiness: `ok` resume el estado general y
    # `checks` conserva el detalle para /api/ready o diagnostico operativo.
    ok: bool
    checks: dict[str, Any]


@dataclass(frozen=True)
class DegreeOption:
    # Opcion de titulacion para el selector de perfil del frontend.
    name: str
    years: list[str]


@dataclass(frozen=True)
class ProfileOptions:
    # Conjunto completo de titulaciones y cursos disponibles en la base tabular.
    degrees: list[DegreeOption]
    years: list[str]
    academic_courses: list[str]
    default_academic_course: str | None = None
