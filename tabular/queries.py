from __future__ import annotations

# Fachada de lectura tabular usada por el RAG y la API de perfil.
# Oculta los repositorios concretos y abre conexiones de vida corta.
# Este modulo existe para que rag_app no tenga que conocer clases internas
# ni gestionar transacciones: cada funcion abre, consulta y cierra.

from database.connection import connect_tabular_db
from tabular.models import ProfileOptions
from tabular.repositories import CatalogRepository, ProfileRepository


def load_titulacion_names() -> list[str]:
    # Lista canonica de titulaciones para detectar menciones en preguntas.
    with connect_tabular_db() as connection:
        return CatalogRepository(connection).titulacion_names()


def load_subject_candidates(*, academic_course: str | None = None, titulacion_nombre: str | None = None):
    # Candidatos de asignatura usados por entity_filters para resolver nombres
    # ambiguos; los filtros reducen el espacio de busqueda cuando hay perfil/curso.
    with connect_tabular_db() as connection:
        return CatalogRepository(connection).subject_candidates(
            academic_course=academic_course,
            titulacion_nombre=titulacion_nombre,
        )


def load_profile_options() -> ProfileOptions:
    # Datos del selector academico de la UI: titulacion y cursos asociados.
    with connect_tabular_db() as connection:
        return ProfileRepository(connection).load_options()
