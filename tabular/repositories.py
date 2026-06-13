from __future__ import annotations

# Repositorios MySQL por dominio tabular: lotes, catalogo, fuentes y perfil.
# Tambien contiene helpers para comparar lotes por huellas de contenido.
# A diferencia de tabular.loader, aqui no se interpreta el JSON de entrada:
# estas clases encapsulan consultas ya normalizadas para que automation y
# rag_app puedan leer la base sin acoplarse al SQL exacto.

import json
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from database.connection import ConnectionAdapter
from tabular.models import DegreeOption, ProfileOptions


class LoteRepository:
    # Gestiona la unidad operacional "lote": una captura completa de un curso
    # academico con sus fuentes, titulaciones, asignaturas y calendario.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection

    def latest_for_year(self, year: int):
        # El curso se identifica por year_cal/year_exam; para 2025 se busca
        # el lote 2025-2026 y se toma el scrape mas reciente.
        return self.connection.execute(
            """
            SELECT id, nombre, scraped_at, year_cal, year_exam, id_cal_param
            FROM lotes
            WHERE year_cal = %s AND year_exam = %s
            ORDER BY scraped_at DESC, id DESC
            LIMIT 1
            """,
            (year, year + 1),
        ).fetchone()

    def delete_course_lotes(self, year: int) -> int:
        # Se borra por curso academico completo. Las FK con ON DELETE CASCADE
        # eliminan el detalle asociado sin recorrer tabla por tabla.
        rows = self.connection.execute(
            "SELECT id FROM lotes WHERE year_cal = %s AND year_exam = %s",
            (year, year + 1),
        ).fetchall()
        self.connection.execute(
            "DELETE FROM lotes WHERE year_cal = %s AND year_exam = %s",
            (year, year + 1),
        )
        return len(rows)

    def collect_lote_stats(self, lote_id: int) -> dict[str, int]:
        # Recuento de tablas derivadas de un lote. Sirve para validar cargas,
        # generar informes y comparar si una actualizacion produjo datos.
        queries = {
            "fuentes_scrapeo": "SELECT COUNT(*) AS total FROM fuentes_scrapeo WHERE lote_id = %s",
            "titulaciones_lote": "SELECT COUNT(*) AS total FROM titulaciones_lote WHERE lote_id = %s",
            "itinerarios_lote": "SELECT COUNT(*) AS total FROM itinerarios_lote WHERE lote_id = %s",
            "asignaturas_lote": "SELECT COUNT(*) AS total FROM asignaturas_lote WHERE lote_id = %s",
            "asignatura_itinerarios_lote": """
                SELECT COUNT(*) AS total
                FROM asignatura_itinerarios_lote ail
                JOIN asignaturas_lote al ON al.id = ail.asignatura_lote_id
                WHERE al.lote_id = %s
            """,
            "horarios": """
                SELECT COUNT(*) AS total
                FROM horarios h
                JOIN asignaturas_lote al ON al.id = h.asignatura_lote_id
                WHERE al.lote_id = %s
            """,
            "aulas_curso_turno": """
                SELECT COUNT(*) AS total
                FROM aulas_curso_turno act
                JOIN titulaciones_lote tl ON tl.id = act.titulacion_lote_id
                WHERE tl.lote_id = %s
            """,
            "aulas_itinerario": """
                SELECT COUNT(*) AS total
                FROM aulas_itinerario ai
                JOIN titulaciones_lote tl ON tl.id = ai.titulacion_lote_id
                WHERE tl.lote_id = %s
            """,
            "examenes": """
                SELECT COUNT(*) AS total
                FROM examenes e
                JOIN asignaturas_lote al ON al.id = e.asignatura_lote_id
                WHERE al.lote_id = %s
            """,
            "calendarios": "SELECT COUNT(*) AS total FROM calendarios WHERE lote_id = %s",
            "calendario_cierre_actas": """
                SELECT COUNT(*) AS total
                FROM calendario_cierre_actas cca
                JOIN calendarios c ON c.id = cca.calendario_id
                WHERE c.lote_id = %s
            """,
            "calendario_tfe_plazos": """
                SELECT COUNT(*) AS total
                FROM calendario_tfe_plazos ctp
                JOIN calendarios c ON c.id = ctp.calendario_id
                WHERE c.lote_id = %s
            """,
            "calendario_dias_titulacion": """
                SELECT COUNT(*) AS total
                FROM calendario_dias_titulacion cdt
                JOIN calendarios c ON c.id = cdt.calendario_id
                WHERE c.lote_id = %s
            """,
            "calendario_dias": """
                SELECT COUNT(*) AS total
                FROM calendario_dias cd
                JOIN calendarios c ON c.id = cd.calendario_id
                WHERE c.lote_id = %s
            """,
            "calendario_num_dias": """
                SELECT COUNT(*) AS total
                FROM calendario_num_dias cnd
                JOIN calendarios c ON c.id = cnd.calendario_id
                WHERE c.lote_id = %s
            """,
        }
        stats = {}
        for key, query in queries.items():
            row = self.connection.execute(query, (lote_id,)).fetchone()
            stats[key] = int(row["total"])
        return stats


class CatalogRepository:
    # Lecturas del catalogo academico normalizado: titulaciones y asignaturas.
    # Es la fuente que usa el RAG para inferir entidades desde lenguaje natural.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection

    def titulacion_names(self) -> list[str]:
        # Devuelve nombres canonicos, no alias. Los alias se construyen en rag_app.
        rows = self.connection.execute(
            "SELECT nombre_referencia FROM titulaciones ORDER BY nombre_referencia"
        ).fetchall()
        return [str(row["nombre_referencia"] or "").strip() for row in rows]

    def subject_candidates(self, *, academic_course: str | None = None, titulacion_nombre: str | None = None):
        # Devuelve pares asignatura/titulacion por lote. El curso se normaliza
        # con guion porque la BD guarda `curso_lote` con barra historicamente.
        clauses: list[str] = []
        params: list[object] = []
        if academic_course:
            clauses.append("REPLACE(l.curso_lote, '/', '-') = %s")
            params.append(academic_course.replace("/", "-"))
        if titulacion_nombre:
            clauses.append("t.nombre_referencia = %s")
            params.append(titulacion_nombre)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self.connection.execute(
            f"""
            SELECT DISTINCT a.codigo, al.nombre, t.nombre_referencia, REPLACE(l.curso_lote, '/', '-') AS curso
            FROM asignaturas_lote al
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {where}
            ORDER BY al.nombre, a.codigo
            """,
            tuple(params),
        ).fetchall()


class SourceRepository:
    # Acceso a fuentes originales guardadas en la BD. Automation lo usa para
    # comparar un lote recien scrapeado contra el ultimo lote persistido.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection

    def fingerprint_counter_from_db(self, lote_id: int) -> Counter[tuple[str, str]]:
        # Se recupera payload_json completo y se calcula la misma huella que
        # sobre archivos del nuevo lote para detectar altas/bajas/cambios.
        rows = self.connection.execute(
            "SELECT tipo_fuente, payload_json FROM fuentes_scrapeo WHERE lote_id = %s",
            (lote_id,),
        ).fetchall()
        return fingerprint_counter([(row["tipo_fuente"], json.loads(row["payload_json"])) for row in rows])


class ProfileRepository:
    # Construye las opciones del perfil academico que consume el frontend.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection

    def load_options(self) -> ProfileOptions:
        # LEFT JOIN permite mostrar titulaciones aunque alguna no tenga cursos
        # cargados todavia; despues se aplican cursos fallback.
        rows = self.connection.execute(
            """
            SELECT DISTINCT t.nombre_referencia, al.curso
            FROM titulaciones t
            LEFT JOIN asignaturas a ON a.titulacion_id = t.id
            LEFT JOIN asignaturas_lote al ON al.asignatura_id = a.id
            WHERE t.nombre_referencia IS NOT NULL
            ORDER BY t.nombre_referencia, CAST(COALESCE(al.curso, '999') AS UNSIGNED)
            """
        ).fetchall()
        academic_course_rows = self.connection.execute(
            """
            SELECT DISTINCT REPLACE(curso_lote, '/', '-') AS curso_academico
            FROM lotes
            WHERE curso_lote IS NOT NULL
            ORDER BY curso_academico
            """
        ).fetchall()
        academic_courses = [str(_row_value(row, "curso_academico", 0) or "").strip() for row in academic_course_rows]
        return _build_profile_options([(row[0], row[1]) for row in rows], academic_courses=academic_courses)


class ScheduleRepository:
    # Marcador para futuras consultas especificas de horarios.
    # Actualmente rag_app.tabular ejecuta sus SQL directamente.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection


class ExamRepository:
    # Marcador para futuras consultas especificas de examenes.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection


class CalendarRepository:
    # Marcador para futuras consultas especificas de calendario academico.
    def __init__(self, connection: ConnectionAdapter) -> None:
        self.connection = connection


def source_documents_from_lote(lote_path: Path) -> list[tuple[str, dict[str, Any]]]:
    # Recorre la estructura generada por scrapper.tabular: un calendario global
    # y, por cada titulacion, archivos de horarios y examenes.
    documents: list[tuple[str, dict[str, Any]]] = []
    for path in sorted((lote_path / "calendario").glob("*.json")):
        documents.append(("calendario", json.loads(path.read_text(encoding="utf-8"))))
    for tit_path in sorted((lote_path / "titulaciones").glob("*")):
        if not tit_path.is_dir():
            continue
        for subdir, kind in (("horarios", "horarios"), ("examenes", "examenes")):
            for path in sorted((tit_path / subdir).glob("*.json")):
                documents.append((kind, json.loads(path.read_text(encoding="utf-8"))))
    return documents


def fingerprint_counter(documents: list[tuple[str, dict[str, Any]]]) -> Counter[tuple[str, str]]:
    # Counter conserva multiplicidad: si dos fuentes distintas tienen el mismo
    # payload, la comparacion de lotes no las colapsa accidentalmente.
    return Counter((kind, payload_hash(payload)) for kind, payload in documents)


def payload_hash(payload: dict[str, Any]) -> str:
    # La metadata de scrapeo no participa en la huella para evitar falsos
    # positivos cuando solo cambia la fecha o informacion operacional.
    cleaned = json.loads(json.dumps(payload, ensure_ascii=False))
    cleaned.pop("meta", None)
    raw = json.dumps(cleaned, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_profile_options(rows, *, academic_courses: list[str] | None = None) -> ProfileOptions:
    # Agrupa cursos por titulacion y calcula el conjunto global de cursos para
    # que el frontend tenga fallback si una titulacion aparece sin asignaturas.
    by_degree: dict[str, set[str]] = {}
    all_years: set[str] = set()
    for degree, year in rows:
        name = str(degree or "").strip()
        if not name:
            continue
        year_text = str(year or "").strip()
        by_degree.setdefault(name, set())
        if year_text:
            by_degree[name].add(year_text)
            all_years.add(year_text)

    fallback_years = [str(value) for value in range(1, 6)]
    years = sorted(all_years or set(fallback_years), key=_year_sort_key)
    degrees = [
        DegreeOption(name=name, years=sorted(values or set(years), key=_year_sort_key))
        for name, values in sorted(by_degree.items())
    ]
    normalized_academic_courses = sorted(
        {course for course in (academic_courses or []) if course},
        key=_academic_course_sort_key,
    )
    default_academic_course = normalized_academic_courses[-1] if normalized_academic_courses else None
    return ProfileOptions(
        degrees=degrees,
        years=years,
        academic_courses=normalized_academic_courses,
        default_academic_course=default_academic_course,
    )


def _year_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(value), value
    except ValueError:
        return 999, value


def _row_value(row, key: str, index: int):
    try:
        return row[key]
    except (KeyError, TypeError):
        return row[index]


def _academic_course_sort_key(value: str) -> tuple[int, str]:
    try:
        return int(str(value).split("-", 1)[0]), str(value)
    except ValueError:
        return 9999, str(value)
