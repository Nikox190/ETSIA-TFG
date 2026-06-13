from __future__ import annotations

# Fachada usada por la API para exponer titulaciones y cursos del perfil.
# Lee las opciones desde la base tabular MySQL.
# web_app.py la usa en /api/profile-options; el perfil elegido viaja despues
# dentro de ChatRequest y se transforma en filtros fuertes en chat_service.py.

from dataclasses import replace
from pathlib import Path

from rag_app.config import DEFAULT_SEMANTIC_MANIFEST_PATH
from rag_app.course_filters import available_academic_courses, latest_course_from_manifest
from tabular.models import DegreeOption, ProfileOptions
from tabular.queries import load_profile_options as load_tabular_profile_options


def load_profile_options(*, manifest_path: Path = DEFAULT_SEMANTIC_MANIFEST_PATH) -> ProfileOptions:
    # Completa las opciones MySQL con cursos academicos presentes en el corpus
    # semantico para que el selector no oculte guias cargadas.
    options = load_tabular_profile_options()
    manifest_courses = list(available_academic_courses(manifest_path))
    academic_courses = sorted(
        set(options.academic_courses) | set(manifest_courses),
        key=_academic_course_sort_key,
    )
    latest = latest_course_from_manifest(manifest_path)
    default_academic_course = latest or (academic_courses[-1] if academic_courses else options.default_academic_course)
    return replace(
        options,
        academic_courses=academic_courses,
        default_academic_course=default_academic_course,
    )


def _academic_course_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(str(value).split("-", 1)[0]), str(value)
    except ValueError:
        return 9999, str(value)


# Reexporta los modelos del paquete tabular para no acoplar la API publica
# del RAG a la ubicacion interna de las queries MySQL.
__all__ = ["DegreeOption", "ProfileOptions", "load_profile_options"]
