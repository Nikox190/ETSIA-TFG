from __future__ import annotations

# Recuperador tabular heuristico sobre MySQL para horarios, examenes,
# calendario, asignaturas, titulaciones y conteos.
# RetrievalLayer lo invoca solo cuando router.py decide ruta tabular/hibrida.
# Aqui se transforma lenguaje natural en un TabularQueryPlan y ese plan en SQL.

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

from database.connection import connect_tabular_db
from rag_app.course_filters import extract_academic_course, extract_academic_course_offset, shift_academic_course
from rag_app.entity_filters import extract_subject_code, infer_titulacion_nombre
from rag_app.text_utils import normalize_text, tokenize


QueryIntent = Literal[
    "latest_course",
    "list_titulaciones",
    "count_titulaciones",
    "list_subjects",
    "count_subjects",
    "subject_schedule",
    "subject_exams",
    "calendar_closure",
    "calendar_tfe",
    "calendar_special_days",
    "calendar_day_count",
    "calendar_overview",
    "dataset_counts",
    "subject_search",
]


# Vocabularios de intencion. Se mantienen en este modulo porque afectan a SQL,
# no solo al routing general de router.py.
COUNT_TOKENS = {"cuantas", "cuantos", "numero", "total"}
TITULACION_TOKENS = {"titulacion", "titulaciones", "grado", "grados"}
SUBJECT_TOKENS = {"asignatura", "asignaturas"}
SCHEDULE_TOKENS = {"horario", "horarios", "clase", "clases", "aula", "aulas", "dia", "dias", "hora", "horas", "turno", "turnos"}
EXAM_TOKENS = {"examen", "examenes"}
TFE_TOKENS = {"tfe", "tfg", "tfm"}
CALENDAR_SPECIAL_TOKENS = {"festivo", "festivos", "fiesta", "fiestas", "especial", "especiales"}
CALENDAR_HOLIDAY_CODES = (3, 13)
CALENDAR_NON_TEACHING_CODES = (1, 2, 3, 6, 13, 14)
CALENDAR_TEACHING_OR_EXAM_CODES = (18, 19, 20, 21, 23, 24, 27, 28, 29, 30)
LIST_TOKENS = {
    "hay",
    "cuales",
    "cual",
    "dime",
    "lista",
    "listar",
    "listame",
    "muestra",
    "muestrame",
    "tiene",
    "tienen",
}
LIST_TOKENS |= {"tener", "tendre", "tendria", "cursar", "curso", "voy", "ves", "aparecen"}

ROMAN_VALUES = {
    "i": "1",
    "ii": "2",
    "iii": "3",
    "iv": "4",
    "v": "5",
}
NUMBER_TO_ROMAN = {value: key for key, value in ROMAN_VALUES.items()}
DAY_ALIASES = {
    "lunes": "L",
    "martes": "M",
    "miercoles": "X",
    "jueves": "J",
    "viernes": "V",
    "sabado": "S",
    "domingo": "D",
}

MONTH_ALIASES = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}

COURSE_LEVEL_MAP = {
    "primero": "1",
    "primer": "1",
    "segundo": "2",
    "tercero": "3",
    "tercer": "3",
    "cuarto": "4",
    "quinto": "5",
}

CALENDAR_CONVOCATORIA_ALIASES = {
    "febrero": "feb",
    "feb": "feb",
    "junio": "jun",
    "jun": "jun",
    "noviembre": "nov",
    "nov": "nov",
    "septiembre": "sept",
    "sept": "sept",
    "diciembre": "dic",
    "dic": "dic",
}

EXAM_CONVOCATORIA_ALIASES = {
    "febrero": "Febrero",
    "feb": "Febrero",
    "junio": "Junio",
    "jun": "Junio",
    "julio": "Julio",
    "jul": "Julio",
    "noviembre": "Noviembre",
    "nov": "Noviembre",
    "septiembre": "Septiembre",
    "setiembre": "Septiembre",
    "sept": "Septiembre",
    "diciembre": "Diciembre",
    "dic": "Diciembre",
}

EXAM_CONVOCATORIA_HINTS = {
    "primera convocatoria": "Primera convocatoria",
    "segunda convocatoria": "Segunda convocatoria",
    "tercera convocatoria": "convocatoria extraordinaria",
    "convocatoria extraordinaria": "convocatoria extraordinaria",
    "extraordinaria": "convocatoria extraordinaria",
    "incidencia": "Incidencias",
    "incidencias": "Incidencias",
}

SUBJECT_LEADING_PATTERNS = (
    r"^cuando\s+se\s+realizo\s+(?:el\s+)?examen\s+de\s+",
    r"^cuando\s+se\s+hizo\s+(?:el\s+)?examen\s+de\s+",
    r"^cuando\s+fue\s+(?:el\s+)?examen\s+de\s+",
    r"^cuando\s+es\s+(?:el\s+)?examen\s+de\s+",
    r"^que horarios hay de\s+",
    r"^que horario tiene\s+",
    r"^que turnos hay para\s+",
    r"^horario de\s+",
    r"^examen de\s+",
    r"^en que dias se imparte\s+",
    r"^a que hora empieza\s+",
    r"^a que hora es el examen de\s+",
    r"^que examenes hay de\s+",
    r"^(?:lista|listame|muestra|muestrame|dime)\s+(?:las\s+|los\s+)?fechas\s+de\s+examenes\s+de\s+",
    r"^(?:lista|listame|muestra|muestrame|dime)\s+(?:las\s+|los\s+)?fechas\s+de\s+examenes\s+(?:del|de la|de)\s+",
    r"^(?:lista|listame|muestra|muestrame|dime)\s+(?:las\s+|los\s+)?fechas\s+de\s+examenes\s*",
    r"^(?:lista|listame|muestra|muestrame|dime)\s+(?:los\s+|las\s+)?examenes\s+de\s+",
    r"^(?:lista|listame|muestra|muestrame|dime)\s+(?:los\s+|las\s+)?horarios\s+de\s+",
    r"^en que aula es el examen de\s+",
    r"^en que aula se da\s+",
    r"^en que aula se imparte\s+",
    r"^donde se da\s+",
    r"^donde se imparte\s+",
    r"^aula de\s+",
    r"^cuando es la primera convocatoria de\s+",
    r"^cuando es la segunda convocatoria de\s+",
    r"^como se evalua\s+",
    r"^que peso tienen las practicas en\s+",
    r"^que nota minima hace falta en el examen de teoria de\s+",
    r"^que competencias especificas aparecen en\s+",
    r"^resume el temario de\s+",
    r"^que bibliografia recomienda\s+",
    r"^que recomienda la guia de\s+",
)


@dataclass(frozen=True)
class TabularResult:
    # Bloque de filas que RetrievalLayer convierte luego en RetrievedContext.
    title: str
    rows: list[Any]


@dataclass(frozen=True)
class TabularQueryPlan:
    # Representacion intermedia entre pregunta y SQL. Mantener el plan explicito
    # hace posible aplicar fallbacks, perfil de curso y resolucion de entidades.
    intent: QueryIntent
    title: str
    titulacion_nombre: str | None = None
    subject_phrase: str | None = None
    subject_code: str | None = None
    course_level: str | None = None
    academic_course: str | None = None
    academic_course_offset: int | None = None
    convocatoria_hint: str | None = None
    calendar_convocatoria: str | None = None
    calendar_day_code: str | None = None
    calendar_cuatrimestre: int | None = None
    calendar_month: int | None = None
    calendar_special_kind: Literal["festivos", "no_lectivos", "especiales"] | None = None
    subject_name: str | None = None
    titulacion_phrase: str | None = None
    titulacion_kind: Literal["doble"] | None = None
    weekday_name: str | None = None


@dataclass(frozen=True)
class SubjectCandidate:
    # Candidato de asignatura usado para resolver nombres antes de filtrar por codigo/nombre exacto.
    codigo: str
    nombre: str
    titulacion: str
    curso: str | None
    curso_lote: str


class TabularRetriever:
    def __init__(self) -> None:
        pass

    def _connect(self):
        # Punto unico de conexion para facilitar tests o sustitucion futura.
        return connect_tabular_db()

    def retrieve(
        self,
        question: str,
        *,
        limit: int = 8,
        titulacion_nombre: str | None = None,
        preferred_course_level: str | None = None,
        academic_course: str | None = None,
    ) -> list[TabularResult]:
        # Flujo tabular completo:
        # 1) planificar intencion y filtros,
        # 2) aplicar preferencia de curso del perfil si procede,
        # 3) ejecutar SQL en curso objetivo,
        # 4) buscar en cursos previos si el usuario no fijo curso,
        # 5) caer a busqueda difusa de asignaturas.
        plan = self._plan_query(question, titulacion_nombre=titulacion_nombre)
        plan = _apply_academic_course_filter(plan, academic_course)
        plan = _apply_preferred_course_filter(plan, preferred_course_level)
        explicit_academic_course = plan.academic_course is not None or plan.academic_course_offset is not None
        with self._connect() as conn:
            # Se prueba primero el plan especifico y luego caidas controladas
            # para cursos anteriores o busqueda general de asignaturas.
            result = self._execute_plan(conn, plan, limit=limit)
            if result is not None and result.rows:
                return [_prioritize_course_rows(result, preferred_course_level)]
            if plan.intent == "list_subjects" and plan.calendar_cuatrimestre:
                cuatrimestre_fallback = self._execute_plan(
                    conn,
                    replace(plan, calendar_cuatrimestre=None),
                    limit=limit,
                )
                if cuatrimestre_fallback is not None and cuatrimestre_fallback.rows:
                    rows = [
                        {
                            **dict(row),
                            "aviso": (
                                "No hay datos fiables de cuatrimestre en horarios para este filtro; "
                                "se listan las asignaturas del curso solicitado."
                            ),
                        }
                        for row in cuatrimestre_fallback.rows
                    ]
                    return [_prioritize_course_rows(replace(cuatrimestre_fallback, rows=rows), preferred_course_level)]
            previous_course_result = self._fallback_previous_academic_courses(
                conn,
                plan,
                limit=limit,
                explicit_academic_course=explicit_academic_course,
            )
            if previous_course_result is not None and previous_course_result.rows:
                return [_prioritize_course_rows(previous_course_result, preferred_course_level)]
            fallback = self._fallback_subject_search(conn, question, limit=limit)
            if fallback:
                return [_prioritize_course_rows(fallback, preferred_course_level)]
        return []

    def _plan_query(self, question: str, *, titulacion_nombre: str | None = None) -> TabularQueryPlan:
        # El plan condensa las senales linguisticas antes de elegir una SQL concreta.
        normalized = normalize_text(question)
        tokens = set(tokenize(question))
        titulacion_nombre = titulacion_nombre or infer_titulacion_nombre(question)
        subject_code = extract_subject_code(question)
        course_level = self._extract_course_level(tokens, normalized)
        academic_course = _db_course_label(extract_academic_course(question))
        academic_course_offset = extract_academic_course_offset(question)
        subject_phrase = self._extract_subject_phrase(question, titulacion_nombre=titulacion_nombre)
        calendar_convocatoria = self._extract_calendar_convocatoria(normalized, tokens)
        exam_convocatoria = self._extract_exam_convocatoria(normalized)
        calendar_day_code = self._extract_calendar_day_code(tokens)
        weekday_name = self._extract_weekday_name(tokens)
        calendar_cuatrimestre = self._extract_cuatrimestre(normalized, tokens)
        calendar_month = self._extract_calendar_month(tokens)
        subject_listing_phrase = self._extract_subject_listing_phrase(normalized)

        if self._is_latest_course_query(normalized, tokens):
            return TabularQueryPlan("latest_course", "Curso academico mas reciente")
        if self._is_calendar_tfe_query(tokens):
            return TabularQueryPlan(
                "calendar_tfe",
                "Plazos TFE",
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_convocatoria=calendar_convocatoria,
            )
        if self._is_calendar_closure_query(normalized, tokens):
            return TabularQueryPlan(
                "calendar_closure",
                "Cierre de actas",
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_convocatoria=calendar_convocatoria,
            )
        if self._is_calendar_special_days_query(normalized, tokens):
            kind = self._extract_calendar_special_kind(normalized, tokens)
            title = {
                "festivos": "Dias festivos",
                "no_lectivos": "Dias no lectivos",
                "especiales": "Dias especiales",
            }[kind]
            return TabularQueryPlan(
                "calendar_special_days",
                title,
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_day_code=calendar_day_code,
                calendar_month=calendar_month,
                calendar_cuatrimestre=calendar_cuatrimestre,
                calendar_special_kind=kind,
            )
        if self._is_calendar_day_count_query(tokens):
            return TabularQueryPlan(
                "calendar_day_count",
                "Dias lectivos",
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_day_code=calendar_day_code,
                calendar_cuatrimestre=calendar_cuatrimestre,
            )
        if self._is_calendar_overview_query(normalized, tokens):
            return TabularQueryPlan(
                "calendar_overview",
                "Resumen de calendario academico",
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_month=calendar_month,
            )
        if self._is_subject_count_query(tokens):
            return TabularQueryPlan(
                "count_subjects",
                "Conteo de asignaturas",
                titulacion_nombre=titulacion_nombre,
                course_level=course_level,
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_cuatrimestre=calendar_cuatrimestre,
            )
        if self._is_subject_list_query(normalized, tokens):
            return TabularQueryPlan(
                "list_subjects",
                "Asignaturas encontradas",
                titulacion_nombre=titulacion_nombre,
                subject_phrase=subject_listing_phrase,
                course_level=course_level,
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_cuatrimestre=calendar_cuatrimestre,
            )
        if self._is_exam_query(tokens):
            # Examenes son eventos tabulares: fecha, hora, aula y convocatoria.
            return TabularQueryPlan(
                "subject_exams",
                "Examenes encontrados",
                titulacion_nombre=titulacion_nombre,
                subject_phrase=_event_subject_phrase(subject_phrase),
                subject_code=subject_code,
                course_level=course_level,
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                convocatoria_hint=exam_convocatoria,
                calendar_cuatrimestre=calendar_cuatrimestre,
            )
        if self._is_schedule_query(tokens):
            # Horarios de clase usan tablas de horarios y aulas agregadas.
            return TabularQueryPlan(
                "subject_schedule",
                "Horarios encontrados",
                titulacion_nombre=titulacion_nombre,
                subject_phrase=_event_subject_phrase(subject_phrase),
                subject_code=subject_code,
                course_level=course_level,
                academic_course=academic_course,
                academic_course_offset=academic_course_offset,
                calendar_cuatrimestre=calendar_cuatrimestre,
                weekday_name=weekday_name,
            )
        if self._is_titulacion_query(normalized, tokens):
            titulacion_phrase = self._extract_titulacion_phrase(normalized, tokens)
            titulacion_kind = self._extract_titulacion_kind(normalized, tokens)
            if COUNT_TOKENS & tokens:
                return TabularQueryPlan(
                    "count_titulaciones",
                    "Conteo de titulaciones",
                    titulacion_phrase=titulacion_phrase,
                    titulacion_kind=titulacion_kind,
                )
            return TabularQueryPlan(
                "list_titulaciones",
                "Titulaciones encontradas",
                titulacion_phrase=titulacion_phrase,
                titulacion_kind=titulacion_kind,
            )
        if COUNT_TOKENS & tokens:
            return TabularQueryPlan("dataset_counts", "Resumen de la base tabular")
        return TabularQueryPlan(
            "subject_search",
            "Asignaturas relacionadas",
            titulacion_nombre=titulacion_nombre,
            subject_phrase=subject_phrase,
            subject_code=subject_code,
            course_level=course_level,
            academic_course=academic_course,
            academic_course_offset=academic_course_offset,
        )

    def _execute_plan(self, conn, plan: TabularQueryPlan, *, limit: int) -> TabularResult | None:
        # Dispatcher de intenciones a consultas concretas. Antes resuelve curso
        # academico y asignatura para que los filtros SQL sean lo mas precisos posible.
        plan = self._resolve_plan_entities(conn, plan)
        if plan.intent == "latest_course":
            rows = self._latest_course(conn)
        elif plan.intent == "list_titulaciones":
            rows = self._list_titulaciones(conn, plan, limit=limit)
        elif plan.intent == "count_titulaciones":
            rows = self._count_titulaciones(conn, plan)
        elif plan.intent == "list_subjects":
            rows = self._list_subjects(conn, plan, limit=limit)
        elif plan.intent == "count_subjects":
            rows = self._count_subjects(conn, plan)
        elif plan.intent == "subject_schedule":
            rows = self._search_schedules(conn, plan, limit=limit)
        elif plan.intent == "subject_exams":
            rows = self._search_exams(conn, plan, limit=limit)
        elif plan.intent == "calendar_closure":
            rows = self._search_calendar_closure(conn, plan, limit=limit)
        elif plan.intent == "calendar_tfe":
            rows = self._search_calendar_tfe(conn, plan, limit=limit)
        elif plan.intent == "calendar_special_days":
            rows = self._search_calendar_special_days(conn, plan, limit=max(limit, 60))
        elif plan.intent == "calendar_day_count":
            rows = self._search_calendar_day_count(conn, plan, limit=limit)
        elif plan.intent == "calendar_overview":
            rows = self._calendar_overview(conn, plan, limit=limit)
        elif plan.intent == "dataset_counts":
            return self._counts(conn)
        else:
            rows = self._search_subjects(conn, plan, limit=limit)
        if not rows:
            return None
        return TabularResult(plan.title, rows)

    def _resolve_plan_entities(self, conn, plan: TabularQueryPlan) -> TabularQueryPlan:
        # Completa el plan con curso academico por defecto y, si hay frase de
        # asignatura, intenta resolverla a nombre/codigo antes de consultar eventos.
        academic_course = plan.academic_course
        if plan.intent not in {"latest_course", "list_titulaciones", "count_titulaciones", "dataset_counts"}:
            latest_course = self._latest_course_label(conn)
            if academic_course is None and plan.academic_course_offset is not None:
                academic_course = _db_course_label(shift_academic_course(latest_course, plan.academic_course_offset))
            academic_course = academic_course or latest_course

        subject_name = plan.subject_name
        subject_code = plan.subject_code
        if (
            not subject_code
            and not subject_name
            and plan.subject_phrase
            and plan.intent in {"subject_schedule", "subject_exams", "subject_search"}
        ):
            resolved = self._resolve_subject_candidate(conn, plan, academic_course=academic_course)
            if resolved:
                subject_name = resolved.nombre
                if plan.titulacion_nombre:
                    subject_code = resolved.codigo

        return replace(
            plan,
            academic_course=academic_course,
            subject_name=subject_name,
            subject_code=subject_code,
        )

    def _counts(self, conn) -> TabularResult:
        # Conteo diagnostico de tablas principales de la base tabular.
        rows = []
        for table in ("lotes", "titulaciones", "asignaturas", "horarios", "examenes", "fuentes_scrapeo"):
            count = conn.execute(f"SELECT COUNT(*) AS total FROM {table}").fetchone()["total"]
            rows.append({"tabla": table, "total": count})
        return TabularResult("Resumen de la base tabular", rows)  # type: ignore[arg-type]

    def _latest_course(self, conn) -> list[Any]:
        return conn.execute(
            """
            SELECT curso_lote AS curso_academico, year_cal, year_exam, scraped_at
            FROM lotes
            ORDER BY year_cal DESC, year_exam DESC, scraped_at DESC, id DESC
            LIMIT 1
            """
        ).fetchall()

    def _list_titulaciones(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        where, params = self._titulacion_filters(plan)
        return conn.execute(
            f"""
            SELECT nombre_referencia AS titulacion
            FROM titulaciones
            {where}
            ORDER BY nombre_referencia
            LIMIT ?
            """,
            (*params, limit),
        ).fetchall()

    def _count_titulaciones(self, conn: Any, plan: TabularQueryPlan) -> list[Any]:
        where, params = self._titulacion_filters(plan)
        return conn.execute(f"SELECT COUNT(*) AS total_titulaciones FROM titulaciones {where}", params).fetchall()

    def _list_subjects(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Listado de asignaturas por titulacion/curso/cuatrimestre; no usa texto
        # semantico de guias, solo MySQL tabular.
        where, params = self._subject_filters(plan, use_subject_text=bool(plan.subject_phrase))
        query = f"""
            SELECT DISTINCT a.codigo, al.nombre, al.curso, al.creditos, t.nombre_referencia AS titulacion,
                   l.curso_lote AS curso_academico
            FROM asignaturas_lote al
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {where}
            ORDER BY t.nombre_referencia, CAST(COALESCE(al.curso, '999') AS UNSIGNED), al.nombre
            LIMIT ?
        """
        return conn.execute(query, (*params, limit)).fetchall()

    def _count_subjects(self, conn: Any, plan: TabularQueryPlan) -> list[Any]:
        where, params = self._subject_filters(plan, use_subject_text=False)
        query = f"""
            SELECT COUNT(DISTINCT a.codigo) AS total_asignaturas
            FROM asignaturas_lote al
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {where}
        """
        return conn.execute(query, params).fetchall()

    def _search_subjects(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Primero intenta filtros SQL directos. Si no hay filas, hace ranking
        # lexical en memoria sobre candidatos ya filtrados por curso/titulacion.
        where, params = self._subject_filters(plan, use_subject_text=True)
        query = f"""
            SELECT DISTINCT a.codigo, al.nombre, al.curso, al.creditos, t.nombre_referencia AS titulacion,
                   l.curso_lote AS curso_academico
            FROM asignaturas_lote al
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {where}
            ORDER BY t.nombre_referencia, al.nombre
            LIMIT ?
        """
        rows = conn.execute(query, (*params, limit)).fetchall()
        if rows:
            return rows
        phrase = plan.subject_phrase or ""
        tokens = [token for token in tokenize(phrase) if len(token) > 3][:4]
        if not tokens:
            return []
        candidates = conn.execute(
            """
            SELECT DISTINCT a.codigo, al.nombre, al.curso, al.creditos, t.nombre_referencia AS titulacion,
                   l.curso_lote AS curso_academico
            FROM asignaturas_lote al
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            ORDER BY t.nombre_referencia, al.nombre
            """
        ).fetchall()
        filtered = self._apply_row_filters(
            candidates,
            plan,
            titulacion_field="titulacion",
            course_field="curso",
            academic_course_field="curso_academico",
        )
        return self._rank_rows(filtered, tokens, ("codigo", "nombre", "titulacion"))[:limit]

    def _search_exams(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Recupera examenes oficiales desde MySQL. El filtro de convocatoria se
        # construye aparte porque cuatrimestre y convocatoria interactuan.
        where, params = self._exam_filters(plan)
        query = f"""
            SELECT DISTINCT a.codigo, al.nombre AS asignatura, al.curso, t.nombre_referencia AS titulacion,
                   e.convocatoria, e.tipo_examen, e.dia, e.mes, e.hora, e.aula,
                   l.curso_lote AS curso_academico
            FROM examenes e
            JOIN asignaturas_lote al ON al.id = e.asignatura_lote_id
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {where}
            ORDER BY e.mes, e.dia, e.hora
            LIMIT ?
        """
        rows = conn.execute(query, (*params, limit)).fetchall()
        if rows:
            return rows
        phrase = plan.subject_phrase or ""
        tokens = [token for token in tokenize(phrase) if len(token) > 3][:5]
        if not tokens:
            return []
        candidates = conn.execute(
            """
            SELECT DISTINCT a.codigo, al.nombre AS asignatura, al.curso, t.nombre_referencia AS titulacion,
                   e.convocatoria, e.tipo_examen, e.dia, e.mes, e.hora, e.aula,
                   l.curso_lote AS curso_academico
            FROM examenes e
            JOIN asignaturas_lote al ON al.id = e.asignatura_lote_id
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            ORDER BY e.mes, e.dia, e.hora
            """
        ).fetchall()
        filtered = self._apply_row_filters(
            candidates,
            plan,
            titulacion_field="titulacion",
            course_field="curso",
            academic_course_field="curso_academico",
        )
        return self._rank_subject_rows(filtered, phrase, "asignatura")[:limit]

    def _search_schedules(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Recupera horarios de clase. Las aulas pueden venir en el slot horario
        # o heredarse de tablas agregadas por itinerario/curso/turno.
        where, params = self._schedule_filters(plan)
        joins = self._schedule_aula_joins()
        aula_expr = self._schedule_aula_expr()
        query = f"""
            SELECT DISTINCT a.codigo, al.nombre AS asignatura, al.curso, t.nombre_referencia AS titulacion,
                   h.cuatrimestre, h.dia_semana, h.hora_inicio, h.hora_fin, h.turno,
                   h.dia_num,
                   {aula_expr} AS aula,
                   l.curso_lote AS curso_academico
            FROM horarios h
            JOIN asignaturas_lote al ON al.id = h.asignatura_lote_id
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {joins}
            {where}
            ORDER BY h.cuatrimestre, h.dia_num, h.hora_inicio
            LIMIT ?
        """
        rows = conn.execute(query, (*params, limit)).fetchall()
        if rows:
            return rows
        phrase = plan.subject_phrase or ""
        tokens = [token for token in tokenize(phrase) if len(token) > 3][:5]
        if not tokens:
            return []
        candidates = conn.execute(
            f"""
            SELECT DISTINCT a.codigo, al.nombre AS asignatura, al.curso, t.nombre_referencia AS titulacion,
                   h.cuatrimestre, h.dia_semana, h.hora_inicio, h.hora_fin, h.turno,
                   h.dia_num,
                   {aula_expr} AS aula,
                   l.curso_lote AS curso_academico
            FROM horarios h
            JOIN asignaturas_lote al ON al.id = h.asignatura_lote_id
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {joins}
            ORDER BY h.cuatrimestre, h.dia_num, h.hora_inicio
            """
        ).fetchall()
        filtered = self._apply_row_filters(
            candidates,
            plan,
            titulacion_field="titulacion",
            course_field="curso",
            academic_course_field="curso_academico",
        )
        return self._rank_subject_rows(filtered, phrase, "asignatura")[:limit]

    def _schedule_aula_joins(self) -> str:
        # Joins auxiliares para completar aula cuando el XML no la traia en cada horario.
        return """
            LEFT JOIN titulaciones_lote tl
                ON tl.lote_id = l.id
               AND tl.titulacion_id = t.id
            LEFT JOIN aulas_itinerario ai
                ON ai.titulacion_lote_id = tl.id
               AND ai.itinerario_id = h.itinerario_id
               AND ai.curso = al.curso
               AND ai.cuatrimestre = h.cuatrimestre
            LEFT JOIN aulas_curso_turno act
                ON act.titulacion_lote_id = tl.id
               AND act.curso = al.curso
               AND act.cuatrimestre = h.cuatrimestre
               AND act.turno = h.turno
        """

    def _schedule_aula_expr(self) -> str:
        # Prioridad de aula: slot concreto, aula por itinerario, aula por curso/turno.
        return "COALESCE(NULLIF(h.aula, ''), NULLIF(ai.aula, ''), NULLIF(act.aula, ''))"

    def _search_calendar_closure(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Cierre de actas: fechas oficiales por convocatoria del calendario cargado.
        course_clause = "AND l.curso_lote = ?" if plan.academic_course else ""
        course_params: tuple[object, ...] = (_db_course_label(plan.academic_course),) if plan.academic_course else ()
        if plan.calendar_convocatoria:
            return conn.execute(
                f"""
                SELECT cca.convocatoria, cca.fecha_cierre, l.curso_lote AS curso_academico
                FROM calendario_cierre_actas cca
                JOIN calendarios c ON c.id = cca.calendario_id
                JOIN lotes l ON l.id = c.lote_id
                WHERE cca.convocatoria = ?
                {course_clause}
                ORDER BY fecha_cierre
                LIMIT ?
                """,
                (plan.calendar_convocatoria, *course_params, limit),
            ).fetchall()
        return conn.execute(
            f"""
            SELECT cca.convocatoria, cca.fecha_cierre, l.curso_lote AS curso_academico
            FROM calendario_cierre_actas cca
            JOIN calendarios c ON c.id = cca.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE 1 = 1
            {course_clause}
            ORDER BY fecha_cierre
            LIMIT ?
            """,
            (*course_params, limit),
        ).fetchall()

    def _search_calendar_tfe(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Plazos TFE estructurados del calendario tabular, no del corpus de plazos web.
        course_clause = "AND l.curso_lote = ?" if plan.academic_course else ""
        course_params: tuple[object, ...] = (_db_course_label(plan.academic_course),) if plan.academic_course else ()
        return conn.execute(
            f"""
            SELECT tfe.convocatoria, tfe.orden, tfe.fecha_ini, tfe.fecha_fin, l.curso_lote AS curso_academico
            FROM calendario_tfe_plazos tfe
            JOIN calendarios c ON c.id = tfe.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE 1 = 1
            {course_clause}
            ORDER BY fecha_ini, orden
            LIMIT ?
            """,
            (*course_params, limit),
        ).fetchall()

    def _search_calendar_special_days(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Dias festivos/no lectivos/especiales se distinguen por codigos de estado
        # procedentes del XML institucional.
        clauses = ["l.curso_lote = ?"]
        params: list[object] = [_db_course_label(plan.academic_course or self._latest_course_label(conn))]
        if plan.calendar_special_kind == "festivos":
            clauses.append(f"cd.estado_codigo IN ({_sql_int_list(CALENDAR_HOLIDAY_CODES)})")
        elif plan.calendar_special_kind == "no_lectivos":
            clauses.append(f"cd.estado_codigo IN ({_sql_int_list(CALENDAR_NON_TEACHING_CODES)})")
        else:
            clauses.append(f"cd.estado_codigo NOT IN ({_sql_int_list(CALENDAR_TEACHING_OR_EXAM_CODES)})")
        if plan.calendar_month:
            clauses.append(f"{_calendar_month_case('cd.mes_texto')} = ?")
            params.append(plan.calendar_month)
        if plan.calendar_day_code:
            clauses.append("cd.dia_semana_codigo = ?")
            params.append(plan.calendar_day_code)
        if plan.calendar_cuatrimestre == 1:
            clauses.append(f"({_calendar_month_case('cd.mes_texto')} >= 9 OR {_calendar_month_case('cd.mes_texto')} = 1)")
        elif plan.calendar_cuatrimestre == 2:
            clauses.append(f"{_calendar_month_case('cd.mes_texto')} BETWEEN 2 AND 6")
        query = f"""
            SELECT DISTINCT l.curso_lote AS curso_academico,
                   cd.mes_texto, cd.dia_num, cd.dia_semana_codigo,
                   cd.estado_codigo, cd.como_codigo,
                   {_calendar_state_label_case('cd.estado_codigo')} AS tipo_dia
            FROM calendario_dias cd
            JOIN calendarios c ON c.id = cd.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE {' AND '.join(clauses)}
            ORDER BY CAST(SUBSTRING(cd.mes_texto, -4) AS UNSIGNED), {_calendar_month_case('cd.mes_texto')}, cd.dia_num
            LIMIT ?
        """
        return conn.execute(query, (*params, limit)).fetchall()

    def _search_calendar_day_count(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        clauses = ["l.curso_lote = ?"]
        params: list[object] = [_db_course_label(plan.academic_course or self._latest_course_label(conn))]
        if plan.calendar_cuatrimestre:
            clauses.append("cnd.cuatrimestre = ?")
            params.append(plan.calendar_cuatrimestre)
        if plan.calendar_day_code:
            clauses.append("cnd.tipo_dia = ?")
            params.append(plan.calendar_day_code)
        query = f"""
            SELECT l.curso_lote AS curso_academico, cnd.cuatrimestre, cnd.tipo_dia, cnd.num
            FROM calendario_num_dias cnd
            JOIN calendarios c ON c.id = cnd.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE {' AND '.join(clauses)}
            ORDER BY cnd.cuatrimestre, cnd.tipo_dia
            LIMIT ?
        """
        return conn.execute(query, (*params, limit)).fetchall()

    def _calendar_overview(self, conn: Any, plan: TabularQueryPlan, *, limit: int) -> list[Any]:
        # Resumen mixto del calendario: actas, TFE y primeros dias no lectivos.
        course = _db_course_label(plan.academic_course or self._latest_course_label(conn))
        rows: list[dict[str, object]] = []
        closure_month_clause = "AND MONTH(cca.fecha_cierre) = ?" if plan.calendar_month else ""
        closure_params: tuple[object, ...] = (course, plan.calendar_month) if plan.calendar_month else (course,)
        closures = conn.execute(
            f"""
            SELECT cca.convocatoria, cca.fecha_cierre, l.curso_lote AS curso_academico
            FROM calendario_cierre_actas cca
            JOIN calendarios c ON c.id = cca.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE l.curso_lote = ?
            {closure_month_clause}
            ORDER BY cca.fecha_cierre
            LIMIT 8
            """,
            closure_params,
        ).fetchall()
        for row in closures:
            rows.append(
                {
                    "bloque": "cierre_actas",
                    "detalle": row["convocatoria"],
                    "fecha": row["fecha_cierre"],
                    "curso_academico": row["curso_academico"],
                }
            )

        tfe_month_clause = "AND (MONTH(tfe.fecha_ini) = ? OR MONTH(tfe.fecha_fin) = ?)" if plan.calendar_month else ""
        tfe_params: tuple[object, ...] = (course, plan.calendar_month, plan.calendar_month) if plan.calendar_month else (course,)
        tfe_rows = conn.execute(
            f"""
            SELECT tfe.convocatoria, tfe.orden, tfe.fecha_ini, tfe.fecha_fin, l.curso_lote AS curso_academico
            FROM calendario_tfe_plazos tfe
            JOIN calendarios c ON c.id = tfe.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE l.curso_lote = ?
            {tfe_month_clause}
            ORDER BY tfe.fecha_ini, tfe.orden
            LIMIT 8
            """,
            tfe_params,
        ).fetchall()
        for row in tfe_rows:
            rows.append(
                {
                    "bloque": "tfe",
                    "detalle": f"convocatoria {row['convocatoria']} orden {row['orden']}",
                    "fecha_inicio": row["fecha_ini"],
                    "fecha_fin": row["fecha_fin"],
                    "curso_academico": row["curso_academico"],
                }
            )

        special_month_clause = f"AND {_calendar_month_case('cd.mes_texto')} = ?" if plan.calendar_month else ""
        special_params: tuple[object, ...] = (course, plan.calendar_month) if plan.calendar_month else (course,)
        special_rows = conn.execute(
            f"""
            SELECT cd.mes_texto, cd.dia_num, cd.dia_semana_codigo,
                   {_calendar_state_label_case('cd.estado_codigo')} AS tipo_dia,
                   l.curso_lote AS curso_academico
            FROM calendario_dias cd
            JOIN calendarios c ON c.id = cd.calendario_id
            JOIN lotes l ON l.id = c.lote_id
            WHERE l.curso_lote = ?
              AND cd.estado_codigo IN ({_sql_int_list(CALENDAR_NON_TEACHING_CODES)})
              {special_month_clause}
            ORDER BY CAST(SUBSTRING(cd.mes_texto, -4) AS UNSIGNED), {_calendar_month_case('cd.mes_texto')}, cd.dia_num
            LIMIT 12
            """,
            special_params,
        ).fetchall()
        for row in special_rows:
            rows.append(
                {
                    "bloque": "dia_no_lectivo",
                    "detalle": row["tipo_dia"],
                    "fecha": f"{row['dia_num']} {row['mes_texto']}",
                    "dia_semana_codigo": row["dia_semana_codigo"],
                    "curso_academico": row["curso_academico"],
                }
            )
        return rows[:limit]  # type: ignore[return-value]

    def _latest_course_label(self, conn: Any) -> str:
        # Curso mas reciente segun lotes cargados, usado como default tabular.
        row = conn.execute(
            """
            SELECT curso_lote
            FROM lotes
            ORDER BY year_cal DESC, year_exam DESC, scraped_at DESC, id DESC
            LIMIT 1
            """
        ).fetchone()
        if not row:
            return ""
        return str(row["curso_lote"] if isinstance(row, dict) else row[0])

    def _previous_course_labels(self, conn: Any, latest_course: str) -> list[str]:
        rows = conn.execute(
            """
            SELECT DISTINCT curso_lote, year_cal, year_exam, scraped_at, id
            FROM lotes
            WHERE curso_lote <> ?
            ORDER BY year_cal DESC, year_exam DESC, scraped_at DESC, id DESC
            """,
            (_db_course_label(latest_course),),
        ).fetchall()
        labels: list[str] = []
        seen: set[str] = set()
        for row in rows:
            label = str(row["curso_lote"])
            if label in seen:
                continue
            seen.add(label)
            labels.append(label)
        return labels

    def _fallback_previous_academic_courses(
        self,
        conn: Any,
        plan: TabularQueryPlan,
        *,
        limit: int,
        explicit_academic_course: bool,
    ) -> TabularResult | None:
        # Si el usuario no fijo curso y no hay datos en el actual, se prueban
        # cursos anteriores para asignaturas/eventos que pueden no existir este ano.
        if not _should_try_previous_academic_courses(plan, explicit_academic_course=explicit_academic_course):
            return None
        latest_course = self._latest_course_label(conn)
        for course in self._previous_course_labels(conn, latest_course):
            previous_plan = replace(plan, academic_course=course, academic_course_offset=None)
            result = self._execute_plan(conn, previous_plan, limit=limit)
            if result is not None and result.rows:
                return replace(result, title=f"{result.title} (curso {course})")
        return None

    def _resolve_subject_candidate(
        self,
        conn: Any,
        plan: TabularQueryPlan,
        *,
        academic_course: str | None,
    ) -> SubjectCandidate | None:
        # Convierte una frase libre ("mates", "robotica") en una asignatura concreta.
        # Si varias titulaciones empatan, no fuerza una opcion para evitar mezclar datos.
        phrase = plan.subject_phrase or ""
        query_norm = _normalize_subject_alias(phrase)
        if not query_norm:
            return None
        clauses = []
        params: list[object] = []
        if academic_course:
            clauses.append("l.curso_lote = ?")
            params.append(_db_course_label(academic_course))
        if plan.titulacion_nombre:
            clauses.append("t.nombre_referencia = ?")
            params.append(plan.titulacion_nombre)
        if plan.course_level:
            clauses.append("al.curso = ?")
            params.append(plan.course_level)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT DISTINCT a.codigo, al.nombre, t.nombre_referencia AS titulacion,
                   al.curso, l.curso_lote
            FROM asignaturas_lote al
            JOIN asignaturas a ON a.id = al.asignatura_id
            JOIN titulaciones t ON t.id = a.titulacion_id
            JOIN lotes l ON l.id = al.lote_id
            {where}
            """,
            params,
        ).fetchall()
        scored: list[tuple[int, SubjectCandidate]] = []
        for row in rows:
            candidate = SubjectCandidate(
                codigo=str(row["codigo"]),
                nombre=str(row["nombre"]),
                titulacion=str(row["titulacion"]),
                curso=str(row["curso"] or "") or None,
                curso_lote=str(row["curso_lote"]),
            )
            score = _score_subject_match(query_norm, candidate.nombre)
            if score > 0:
                scored.append((score, candidate))
        if not scored:
            return None
        scored.sort(key=lambda item: (item[0], len(item[1].nombre)), reverse=True)
        best_score = scored[0][0]
        best = [candidate for score, candidate in scored if score == best_score]
        unique_names = sorted({candidate.nombre for candidate in best})
        if len(unique_names) == 1:
            by_name = [candidate for _, candidate in scored if candidate.nombre == unique_names[0]]
            if plan.titulacion_nombre and len({candidate.codigo for candidate in by_name}) == 1:
                return by_name[0]
            return by_name[0]
        return None

    def _titulacion_filters(self, plan: TabularQueryPlan) -> tuple[str, tuple[object, ...]]:
        clauses: list[str] = []
        params: list[object] = []
        if plan.titulacion_kind == "doble":
            clauses.append("nombre_normalizado LIKE ?")
            params.append("%doble grado%")
        phrase_patterns = _titulacion_phrase_patterns(plan.titulacion_phrase)
        if phrase_patterns:
            clauses.append("(" + " OR ".join("nombre_normalizado LIKE ?" for _ in phrase_patterns) + ")")
            params.extend(phrase_patterns)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, tuple(params)

    def _subject_filters(self, plan: TabularQueryPlan, *, use_subject_text: bool) -> tuple[str, tuple[object, ...]]:
        # Filtros comunes de asignaturas; son reutilizados por listados, conteos y busquedas.
        clauses: list[str] = []
        params: list[object] = []
        if plan.academic_course:
            clauses.append("l.curso_lote = ?")
            params.append(_db_course_label(plan.academic_course))
        if plan.titulacion_nombre:
            clauses.append("t.nombre_referencia = ?")
            params.append(plan.titulacion_nombre)
        if plan.course_level:
            clauses.append("al.curso = ?")
            params.append(plan.course_level)
        if plan.calendar_cuatrimestre:
            clauses.append(
                """
                EXISTS (
                    SELECT 1
                    FROM horarios hq
                    WHERE hq.asignatura_lote_id = al.id
                      AND hq.cuatrimestre = ?
                )
                """
            )
            params.append(plan.calendar_cuatrimestre)
        if plan.subject_code:
            clauses.append("a.codigo = ?")
            params.append(plan.subject_code)
        elif plan.subject_name:
            clauses.append("al.nombre = ?")
            params.append(plan.subject_name)
        elif use_subject_text and plan.subject_phrase:
            clauses.append("(al.nombre LIKE ? OR t.nombre_referencia LIKE ?)")
            pattern = f"%{plan.subject_phrase}%"
            params.extend((pattern, pattern))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, tuple(params)

    def _exam_filters(self, plan: TabularQueryPlan) -> tuple[str, tuple[object, ...]]:
        # Filtros de examenes. Convocatoria/cuatri se expresan como LIKE porque
        # el XML almacena etiquetas humanas, no codigos normalizados.
        clauses: list[str] = []
        params: list[object] = []
        if plan.academic_course:
            clauses.append("l.curso_lote = ?")
            params.append(_db_course_label(plan.academic_course))
        if plan.titulacion_nombre:
            clauses.append("t.nombre_referencia = ?")
            params.append(plan.titulacion_nombre)
        if plan.course_level:
            clauses.append("al.curso = ?")
            params.append(plan.course_level)
        if plan.calendar_cuatrimestre:
            pattern = _exam_cuatrimestre_convocatoria_pattern(
                plan.calendar_cuatrimestre,
                convocatoria_hint=plan.convocatoria_hint,
            )
            if isinstance(pattern, tuple):
                clauses.append("(" + " OR ".join("e.convocatoria LIKE ?" for _ in pattern) + ")")
                params.extend(pattern)
            elif pattern:
                clauses.append("e.convocatoria LIKE ?")
                params.append(pattern)
        if plan.subject_code:
            clauses.append("a.codigo = ?")
            params.append(plan.subject_code)
        elif plan.subject_name:
            clauses.append("al.nombre = ?")
            params.append(plan.subject_name)
        elif plan.subject_phrase and not _is_general_exam_listing_phrase(plan.subject_phrase):
            clauses.append("al.nombre LIKE ?")
            params.append(f"%{plan.subject_phrase}%")
        if plan.convocatoria_hint and not plan.calendar_cuatrimestre:
            month = _exam_month_from_hint(plan.convocatoria_hint)
            if month:
                clauses.append("(e.convocatoria LIKE ? OR e.mes = ?)")
                params.extend((f"%{plan.convocatoria_hint}%", month))
            else:
                clauses.append("e.convocatoria LIKE ?")
                params.append(f"%{plan.convocatoria_hint}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, tuple(params)

    def _schedule_filters(self, plan: TabularQueryPlan) -> tuple[str, tuple[object, ...]]:
        # Filtros de horarios: curso academico, titulacion, curso del grado,
        # asignatura y dia/cuatrimestre cuando aparecen en la pregunta.
        clauses: list[str] = []
        params: list[object] = []
        if plan.academic_course:
            clauses.append("l.curso_lote = ?")
            params.append(_db_course_label(plan.academic_course))
        if plan.titulacion_nombre:
            clauses.append("t.nombre_referencia = ?")
            params.append(plan.titulacion_nombre)
        if plan.course_level:
            clauses.append("al.curso = ?")
            params.append(plan.course_level)
        if plan.subject_code:
            clauses.append("a.codigo = ?")
            params.append(plan.subject_code)
        elif plan.subject_name:
            clauses.append("al.nombre = ?")
            params.append(plan.subject_name)
        elif plan.subject_phrase:
            clauses.append("al.nombre LIKE ?")
            params.append(f"%{plan.subject_phrase}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where, tuple(params)

    def _fallback_subject_search(self, conn: Any, question: str, *, limit: int) -> TabularResult | None:
        # Fallback generico cuando una consulta especifica no encaja; mantiene
        # filtros de titulacion/curso si se pudieron inferir.
        normalized = normalize_text(question)
        tokens = set(tokenize(question))
        titulacion_nombre = infer_titulacion_nombre(question)
        explicit_course = _db_course_label(extract_academic_course(question))
        course_offset = extract_academic_course_offset(question)
        latest_course = self._latest_course_label(conn)
        academic_course = explicit_course
        if academic_course is None and course_offset is not None:
            academic_course = _db_course_label(shift_academic_course(latest_course, course_offset))
        plan = TabularQueryPlan(
            "subject_search",
            "Asignaturas relacionadas",
            titulacion_nombre=titulacion_nombre,
            subject_phrase=self._extract_subject_phrase(question, titulacion_nombre=titulacion_nombre),
            subject_code=extract_subject_code(question),
            course_level=self._extract_course_level(tokens, normalized),
            academic_course=academic_course or latest_course,
            academic_course_offset=course_offset,
        )
        rows = self._search_subjects(conn, plan, limit=limit)
        if not rows:
            return None
        return TabularResult("Asignaturas relacionadas", rows)

    def _extract_subject_phrase(self, question: str, *, titulacion_nombre: str | None) -> str:
        # Extrae el posible nombre de asignatura retirando prefijos de intencion,
        # titulacion y marcadores de curso academico.
        phrase = normalize_text(question)
        listing_phrase = self._extract_subject_listing_phrase(phrase)
        if listing_phrase:
            return listing_phrase
        for pattern in SUBJECT_LEADING_PATTERNS:
            phrase = re.sub(pattern, "", phrase).strip()
        phrase = _strip_mixed_semantic_tail(phrase)
        phrase = _strip_academic_course_markers(phrase)
        if titulacion_nombre:
            titulacion_norm = normalize_text(titulacion_nombre)
            phrase = phrase.replace(titulacion_norm, " ").strip()
            for prefix in ("grado en ", "grado de ", "doble grado en "):
                if titulacion_norm.startswith(prefix):
                    stripped = titulacion_norm[len(prefix):].strip()
                    phrase = phrase.replace(stripped, " ").strip()
                    phrase = phrase.replace(stripped.replace("ingenieria", "ing"), " ").strip()
        phrase = re.sub(r"\b(en|del|de la|de|sobre)\s+(grado|doble grado).*$", "", phrase).strip()
        phrase = re.sub(
            r"\b(en|sobre)\s+(ing\.?\s+|ingenieria\s+)?"
            r"(informatica|mecanica|minas|minera|electrica|quimica|agricola|forestal)\b.*$",
            "",
            phrase,
        ).strip()
        phrase = re.sub(
            r"\b(de|del)\s+(ing\.?\s+|ingenieria\s+)?"
            r"(mecanica|minas|minera|electrica|quimica|agricola|forestal)\b.*$",
            "",
            phrase,
        ).strip()
        phrase = re.sub(r"\b(de|del)\s+(ing\.?\s+|ingenieria\s+)informatica\b.*$", "", phrase).strip()
        phrase = re.sub(r"\b(este curso|curso actual|curso academico|base actual)\b", " ", phrase).strip()
        phrase = re.sub(r"\b(en|de|del|sobre)\b\s*$", "", phrase).strip()
        phrase = re.sub(r"\s+", " ", phrase).strip(" ?.!")
        return phrase or normalize_text(question).strip(" ?.!") or question.strip(" ?.!") 

    def _extract_course_level(self, tokens: set[str], normalized: str = "") -> str | None:
        # Curso del grado (1-5), distinto del curso academico 2025-2026.
        word_pattern = "primer|primero|segundo|tercer|tercero|cuarto|quinto"
        patterns = (
            rf"\bcurso\s+({word_pattern}|[1-5])\b",
            rf"\basignaturas?\s+de\s+({word_pattern}|[1-5])\s+tiene\b",
            rf"\b(?:tiene|tienen|hay)\s+({word_pattern}|[1-5])\s+(?:en|del|de\s+la|de)\b",
            rf"\b({word_pattern}|[1-5])\s+de\s+(?:ing\.?|ingenieria|grado)\b",
            rf"\b({word_pattern}|[1-5])\s*(?:o|Âº|er)?\s+curso\b",
            rf"\b(?:de|del|en|para)\s+({word_pattern}|[1-5])\s+(?!cuatrimestre\b)(?:curso\b|ano\b|aÃ±o\b)?",
        )
        for pattern in patterns:
            course_match = re.search(pattern, normalized)
            if course_match:
                return _course_level_value(course_match.group(1))
        if not normalized:
            for token, level in COURSE_LEVEL_MAP.items():
                if token in tokens:
                    return level
        match = re.search(r"\bcurso\s*([1-5])\b|\b([1-5])\s*(?:o|Âº|er)?\s*curso\b", normalized)
        if match:
            return next(value for value in match.groups() if value)
        return None

    def _extract_calendar_convocatoria(self, normalized: str, tokens: set[str]) -> str | None:
        for token, canonical in CALENDAR_CONVOCATORIA_ALIASES.items():
            if token in tokens or token in normalized:
                return canonical
        return None

    def _extract_exam_convocatoria(self, normalized: str) -> str | None:
        # Convocatoria humana para filtrar etiquetas de examenes.
        for snippet, canonical in EXAM_CONVOCATORIA_HINTS.items():
            if snippet in normalized:
                return canonical
        tokens = set(tokenize(normalized))
        for token, canonical in EXAM_CONVOCATORIA_ALIASES.items():
            if token in tokens:
                return canonical
        return None

    def _extract_calendar_day_code(self, tokens: set[str]) -> str | None:
        for token, code in DAY_ALIASES.items():
            if token in tokens:
                return code
        return None

    def _extract_weekday_name(self, tokens: set[str]) -> str | None:
        names = {
            "lunes": "Lunes",
            "martes": "Martes",
            "miercoles": "MiÃ©rcoles",
            "jueves": "Jueves",
            "viernes": "Viernes",
            "sabado": "SÃ¡bado",
            "domingo": "Domingo",
        }
        for token, name in names.items():
            if token in tokens:
                return name
        return None

    def _extract_calendar_month(self, tokens: set[str]) -> int | None:
        for token, month in MONTH_ALIASES.items():
            if token in tokens:
                return month
        return None

    def _extract_cuatrimestre(self, normalized: str, tokens: set[str]) -> int | None:
        if re.search(r"\b(?:primer|primero|1(?:er|o)?)\s+cuatrimestre\b", normalized):
            return 1
        if re.search(r"\b(?:segundo|2(?:o)?)\s+cuatrimestre\b", normalized):
            return 2
        match = re.search(r"\bcuatrimestre\s*([12])\b", normalized)
        if match:
            return int(match.group(1))
        return None

    def _is_latest_course_query(self, normalized: str, tokens: set[str]) -> bool:
        return (
            "curso academico" in normalized
            and any(term in tokens for term in {"reciente", "ultimo", "ultima", "cargado", "cargada"})
        )

    def _is_titulacion_query(self, normalized: str, tokens: set[str]) -> bool:
        if SUBJECT_TOKENS & tokens:
            return False
        if "titulacion" in tokens or "titulaciones" in tokens:
            return True
        if "dobles grados" in normalized or "doble grado" in normalized:
            return True
        if "que grados hay" in normalized or "que titulaciones hay" in normalized:
            return True
        if "grados" in tokens and (LIST_TOKENS & tokens or "grados hay" in normalized or "hay grados" in normalized):
            return True
        return False

    def _is_subject_count_query(self, tokens: set[str]) -> bool:
        return bool((COUNT_TOKENS & tokens) and (SUBJECT_TOKENS & tokens))

    def _is_subject_list_query(self, normalized: str, tokens: set[str]) -> bool:
        if not (SUBJECT_TOKENS & tokens):
            return False
        if re.search(r"\basignaturas?\s+(?:con|relacionad[ao]s?\s+con|sobre)\b", normalized):
            return True
        if LIST_TOKENS & tokens or self._extract_course_level(tokens):
            return True
        return "asignaturas hay" in normalized or "hay asignaturas" in normalized

    def _is_schedule_query(self, tokens: set[str]) -> bool:
        return bool(SCHEDULE_TOKENS & tokens)

    def _is_exam_query(self, tokens: set[str]) -> bool:
        return bool(EXAM_TOKENS & tokens or "convocatoria" in tokens or "convocatorias" in tokens)

    def _is_calendar_closure_query(self, normalized: str, tokens: set[str]) -> bool:
        return "actas" in tokens or ("cierre" in tokens and "calendario" in tokens) or "cierre de actas" in normalized

    def _is_calendar_tfe_query(self, tokens: set[str]) -> bool:
        return bool(TFE_TOKENS & tokens)

    def _is_calendar_special_days_query(self, normalized: str, tokens: set[str]) -> bool:
        if CALENDAR_SPECIAL_TOKENS & tokens:
            return True
        if not ("dia" in tokens or "dias" in tokens or "calendario" in tokens):
            return False
        if COUNT_TOKENS & tokens:
            return False
        if "no lectivo" in normalized or "no lectivos" in normalized:
            return True
        return False

    def _extract_calendar_special_kind(self, normalized: str, tokens: set[str]) -> Literal["festivos", "no_lectivos", "especiales"]:
        if "no lectivo" in normalized or "no lectivos" in normalized:
            return "no_lectivos"
        if {"festivo", "festivos", "fiesta", "fiestas"} & tokens:
            return "festivos"
        return "especiales"

    def _is_calendar_day_count_query(self, tokens: set[str]) -> bool:
        return bool((COUNT_TOKENS & tokens) and "dias" in tokens and ("lectivos" in tokens or "cuatrimestre" in tokens))

    def _is_calendar_overview_query(self, normalized: str, tokens: set[str]) -> bool:
        if "calendario" not in tokens:
            return False
        if {"dato", "datos", "resumen", "general", "informacion", "información"} & tokens:
            return True
        return "que hay" in normalized and "calendario" in normalized

    def _extract_subject_listing_phrase(self, normalized: str) -> str | None:
        match = re.search(
            r"\basignaturas?\s+(?:con|relacionad[ao]s?\s+con|sobre)\s+(.+?)(?:\s+hay)?"
            r"(?:\s+en\s+la\s+base(?:\s+tabular)?)?(?:\s+y\s+en\s+que\s+titulaciones)?$",
            normalized,
        )
        if not match:
            return None
        return _clean_query_phrase(match.group(1))

    def _extract_titulacion_kind(self, normalized: str, tokens: set[str]) -> Literal["doble"] | None:
        if "dobles grados" in normalized or "doble grado" in normalized or "dobles" in tokens:
            return "doble"
        return None

    def _extract_titulacion_phrase(self, normalized: str, tokens: set[str]) -> str | None:
        if self._extract_titulacion_kind(normalized, tokens):
            return None
        patterns = (
            r"\btitulaciones?\s+(?:relacionad[ao]s?\s+con|con|sobre|de)\s+(.+?)(?:\s+hay)?$",
            r"\bgrados?\s+(?:relacionad[ao]s?\s+con|con|sobre|de)\s+(.+?)(?:\s+hay)?$",
        )
        for pattern in patterns:
            match = re.search(pattern, normalized)
            if match:
                phrase = _clean_query_phrase(match.group(1))
                if phrase and phrase not in {"etsi", "base", "base actual", "base tabular"}:
                    return phrase
        return None

    def _apply_row_filters(
        self,
        rows: list[Any],
        plan: TabularQueryPlan,
        *,
        titulacion_field: str,
        course_field: str | None = None,
        academic_course_field: str | None = None,
    ) -> list[Any]:
        # Filtros en memoria aplicados antes del ranking lexical de fallback.
        filtered = []
        tit_norm = normalize_text(plan.titulacion_nombre) if plan.titulacion_nombre else None
        course_label = _db_course_label(plan.academic_course) if plan.academic_course else None
        for row in rows:
            if tit_norm and not _degree_filter_matches(str(row[titulacion_field] or ""), plan.titulacion_nombre or ""):
                continue
            if course_field and plan.course_level and str(row[course_field] or "") != plan.course_level:
                continue
            if academic_course_field and course_label and str(row[academic_course_field] or "") != course_label:
                continue
            filtered.append(row)
        return filtered

    def _rank_rows(self, rows: list[Any], tokens: list[str], fields: tuple[str, ...]) -> list[Any]:
        # Ranking simple por cobertura de tokens en campos relevantes.
        scored = []
        for row in rows:
            haystack = normalize_text(" ".join(str(row[field] or "") for field in fields))
            score = sum(1 for token in tokens if token in haystack)
            if score:
                scored.append((score, row))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [row for _, row in scored]

    def _rank_subject_rows(self, rows: list[Any], query: str, subject_field: str) -> list[Any]:
        # Ranking estricto para no devolver horarios de otra asignatura por
        # tokens genericos de titulacion como "ingenieria".
        scored = []
        for row in rows:
            score = _score_subject_match(query, str(row[subject_field] or ""))
            if score >= 80:
                scored.append((score, row))
        scored.sort(key=lambda item: (item[0], str(item[1][subject_field] or "")), reverse=True)
        return [row for _, row in scored]


def _db_course_label(value: str | None) -> str | None:
    # MySQL tabular usa 2025/2026, mientras el corpus semantico suele usar 2025-2026.
    if not value:
        return None
    normalized = value.strip().replace("-", "/")
    match = re.match(r"^(20\d{2})/(20\d{2})$", normalized)
    if not match:
        return normalized
    start, end = int(match.group(1)), int(match.group(2))
    if end != start + 1:
        return normalized
    return f"{start}/{end}"


def _degree_filter_matches(candidate: str, expected: str) -> bool:
    cand = normalize_text(candidate)
    exp = normalize_text(expected)
    cand = re.sub(r"\([^)]*\)", " ", cand)
    exp = re.sub(r"\([^)]*\)", " ", exp)
    cand = re.sub(r"\s+", " ", cand).strip()
    exp = re.sub(r"\s+", " ", exp).strip()
    return bool(cand and exp and (cand == exp or cand in exp or exp in cand))


def _course_level_value(value: str) -> str:
    cleaned = normalize_text(value).strip()
    if cleaned.isdigit():
        return cleaned
    return COURSE_LEVEL_MAP.get(cleaned, cleaned)


def _event_subject_phrase(value: str | None) -> str | None:
    # Limpia una frase de evento para quedarse con el nombre de asignatura.
    if not value:
        return None
    value = _strip_mixed_semantic_tail(value)
    value = _strip_academic_course_markers(value)
    cleaned = re.sub(
        r"\b(?:primer|primero|segundo|tercer|tercero|cuarto|quinto)\s+curso\b",
        " ",
        value,
    )
    cleaned = re.sub(r"\bcurso\s*[1-5]\b|\b[1-5]\s*(?:o|Âº|er)?\s*curso\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:primer|primero|segundo|tercer|tercero|cuarto|quinto)\b(?=\s+(?:del|de|grado|curso|cuatrimestre)|$)", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:lista|listame|muestra|muestrame|dime|que|hay|fecha|fechas|examen|examenes|horario|horarios|convocatoria|convocatorias|cuatrimestre|primera|segunda|tercera|extraordinaria)\b",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\b(?:febrero|feb|junio|jun|julio|jul|noviembre|nov|septiembre|setiembre|sept|diciembre|dic)\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:en|de|del|la|las|el|los|base|tabular|actual)\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.!,:;")
    return cleaned or None


def _strip_mixed_semantic_tail(value: str) -> str:
    # En preguntas hibridas retira la cola semantica para que la parte tabular
    # busque solo horario/examen de la asignatura.
    cleaned = normalize_text(value)
    cleaned = re.sub(
        r"\s+y\s+(?:como\s+se\s+evalua|como\s+evalua|"
        r"que\s+(?:evaluacion|criterios|sistema\s+de\s+evaluacion)\s+tiene|"
        r"que\s+dice\s+la\s+guia|cual\s+es\s+su\s+evaluacion)\b.*$",
        "",
        cleaned,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" ?.!,:;")


def _strip_academic_course_markers(value: str) -> str:
    # El curso academico ya se captura por course_filters.py; aqui se elimina
    # para que no contamine la frase de asignatura.
    cleaned = normalize_text(value)
    cleaned = re.sub(
        r"\b(?:el|del|de|en)?\s*curso\s+(?:anterior|pasado|previo|actual|vigente|siguiente|proximo)\b",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\b(?:este\s+curso|curso\s+academico\s+actual|curso\s+academico\s+vigente)\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:el|del|de|en)?\s*ano\s+(?:anterior|pasado|actual|siguiente|proximo)\b", " ", cleaned)
    cleaned = re.sub(r"\b20\d{2}\s*[-/]\s*20\d{2}\b", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ?.!,:;")


def _clean_query_phrase(value: str | None) -> str | None:
    if not value:
        return None
    cleaned = normalize_text(value)
    cleaned = re.sub(r"\bgrado\b.*$", " ", cleaned)
    cleaned = re.sub(
        r"\b(?:ing\.?|ingenieria)\s+(?:informatica|mecanica|minas|minera|electrica|quimica|agricola|forestal)\b.*$",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\b(?:hay|base|tabular|actual|cargad[ao]s?|etsi|titulaciones?|grados?)\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:puedo|puedes|consultar|preguntarte|disponibles?|relacionad[ao]s?)\b", " ", cleaned)
    cleaned = re.sub(r"\b(?:en|de|del|la|las|el|los|y|que)\b", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ?.!,:;")
    return cleaned or None


def _titulacion_phrase_patterns(value: str | None) -> list[str]:
    # Genera patrones LIKE y variantes frecuentes para busquedas de titulacion.
    cleaned = _clean_query_phrase(value)
    if not cleaned:
        return []
    values = {cleaned}
    if cleaned == "minas":
        values.add("minera")
    if cleaned == "minera":
        values.add("minas")
    return [f"%{item}%" for item in sorted(values)]


def _ordinal_cuatrimestre_label(value: int) -> str:
    return "Primer Cuatrimestre" if value == 1 else "Segundo Cuatrimestre"


def _exam_cuatrimestre_convocatoria_pattern(
    value: int,
    *,
    convocatoria_hint: str | None = None,
) -> str | tuple[str, ...] | None:
    # Traduce cuatrimestre + pista de convocatoria al texto almacenado en examenes.
    if convocatoria_hint and "extraordinaria" in normalize_text(convocatoria_hint):
        return f"%{convocatoria_hint}%"
    if convocatoria_hint and normalize_text(convocatoria_hint) == "incidencias":
        return "%Incidencias%"
    if convocatoria_hint:
        month = "Febrero" if value == 1 else "Junio"
        return f"%{month} / {convocatoria_hint}%"
    if value == 1:
        return "%Febrero / Primera convocatoria%"
    return "%Junio / Primera convocatoria%"


def _exam_month_from_hint(value: str | None) -> int | None:
    normalized = normalize_text(value or "")
    months = {
        "febrero": 2,
        "junio": 6,
        "julio": 7,
        "noviembre": 11,
        "diciembre": 12,
    }
    return months.get(normalized)


def _is_general_exam_listing_phrase(value: str | None) -> bool:
    if not value:
        return True
    tokens = set(_subject_tokens(value))
    noise = {
        "fecha",
        "fechas",
        "examen",
        "examenes",
        "convocatoria",
        "convocatorias",
        "primera",
        "segunda",
        "tercera",
        "extraordinaria",
            "febrero",
            "junio",
            "julio",
            "jul",
            "noviembre",
            "septiembre",
            "setiembre",
            "diciembre",
        "primer",
        "primero",
        "segundo",
        "tercer",
        "tercero",
        "cuarto",
        "quinto",
        "cuatrimestre",
    }
    return bool(tokens) and tokens <= noise


def _apply_preferred_course_filter(plan: TabularQueryPlan, preferred_course_level: str | None) -> TabularQueryPlan:
    # El perfil del usuario puede fijar curso del grado cuando la pregunta es general
    # y ya hay titulacion, pero nunca pisa una asignatura concreta.
    preferred = str(preferred_course_level or "").strip()
    if not preferred or plan.course_level or not plan.titulacion_nombre:
        return plan
    if plan.intent not in {"list_subjects", "count_subjects", "subject_exams", "subject_schedule"}:
        return plan
    if plan.subject_code or plan.subject_name:
        return plan
    if plan.subject_phrase:
        is_general_exam_list = plan.intent == "subject_exams" and _is_general_exam_listing_phrase(plan.subject_phrase)
        if not is_general_exam_list:
            return plan
    return replace(plan, course_level=preferred)


def _apply_academic_course_filter(plan: TabularQueryPlan, academic_course: str | None) -> TabularQueryPlan:
    # El selector de curso academico solo se aplica si la pregunta no fijo ya
    # un curso academico por texto u offset ("curso anterior").
    selected = _db_course_label(academic_course)
    if not selected or plan.academic_course or plan.academic_course_offset is not None:
        return plan
    return replace(plan, academic_course=selected)


def _should_try_previous_academic_courses(
    plan: TabularQueryPlan,
    *,
    explicit_academic_course: bool,
) -> bool:
    # Fallback temporal prudente: solo para eventos/asignaturas y nunca si el
    # usuario pidio explicitamente un curso academico.
    if explicit_academic_course:
        return False
    if plan.intent not in {"subject_schedule", "subject_exams", "subject_search"}:
        return False
    if not plan.titulacion_nombre:
        return False
    return bool(plan.subject_code or plan.subject_name or plan.subject_phrase)


def _prioritize_course_rows(result: TabularResult, preferred_course_level: str | None) -> TabularResult:
    # Reordena filas por curso del grado sin descartar resultados de otros cursos.
    if not preferred_course_level:
        return result
    preferred = str(preferred_course_level).strip()
    if not preferred:
        return result

    def sort_key(row):
        try:
            course = str(row["curso"] or "").strip()
        except (IndexError, KeyError):
            course = ""
        return (0 if course == preferred else 1, course)

    return replace(result, rows=sorted(result.rows, key=sort_key))


def _calendar_month_case(field: str) -> str:
    # SQL CASE reutilizable para ordenar/filtrar meses guardados como texto.
    return (
        "CASE "
        f"WHEN {field} LIKE 'Enero %%' THEN 1 "
        f"WHEN {field} LIKE 'Febrero %%' THEN 2 "
        f"WHEN {field} LIKE 'Marzo %%' THEN 3 "
        f"WHEN {field} LIKE 'Abril %%' THEN 4 "
        f"WHEN {field} LIKE 'Mayo %%' THEN 5 "
        f"WHEN {field} LIKE 'Junio %%' THEN 6 "
        f"WHEN {field} LIKE 'Julio %%' THEN 7 "
        f"WHEN {field} LIKE 'Agosto %%' THEN 8 "
        f"WHEN {field} LIKE 'Septiembre %%' THEN 9 "
        f"WHEN {field} LIKE 'Setiembre %%' THEN 9 "
        f"WHEN {field} LIKE 'Octubre %%' THEN 10 "
        f"WHEN {field} LIKE 'Noviembre %%' THEN 11 "
        f"WHEN {field} LIKE 'Diciembre %%' THEN 12 "
        "ELSE 99 END"
    )


def _sql_int_list(values: tuple[int, ...]) -> str:
    return ", ".join(str(value) for value in values)


def _calendar_state_label_case(field: str) -> str:
    # Traduce codigos institucionales del XML a etiquetas entendibles.
    return (
        "CASE "
        f"WHEN {field} IN (3, 13) THEN 'festivo' "
        f"WHEN {field} IN (1, 2, 14) THEN 'periodo no lectivo' "
        f"WHEN {field} IN (18, 23, 24, 28, 30) THEN 'periodo de evaluacion' "
        f"WHEN {field} IN (19, 20, 21, 27, 29) THEN 'dia lectivo/evaluacion' "
        f"WHEN {field} IN (4, 6, 7, 10, 26, 100) THEN 'evento academico especial' "
        f"ELSE CONCAT('estado calendario ', {field}) END"
    )


def _subject_tokens(value: str) -> list[str]:
    normalized = normalize_text(value)
    tokens = re.findall(r"[a-z0-9]+", normalized)
    return [
        token
        for token in tokens
        if token not in {"de", "del", "la", "las", "el", "los", "y", "e", "en", "para", "sobre"}
    ]


def _normalize_subject_alias(value: str) -> str:
    # Aliases cortos frecuentes en preguntas de usuario.
    text = normalize_text(value)
    text = re.sub(r"\bbdd\b", "bases de datos", text)
    text = re.sub(r"\bmates\b", "matematicas", text)
    text = re.sub(r"\bmate\b", "matematicas", text)
    text = re.sub(r"\bfunda\b", "fundamentos", text)
    text = re.sub(r"\s+", " ", text).strip(" ?.!,:;")
    return text


def _subject_aliases_for_name(name: str) -> set[str]:
    base = _normalize_subject_alias(name)
    aliases = {base}
    tokens = _subject_tokens(base)
    if not tokens:
        return aliases
    if tokens[-1] in ROMAN_VALUES:
        aliases.add(" ".join([*tokens[:-1], ROMAN_VALUES[tokens[-1]]]))
    if tokens[-1] in NUMBER_TO_ROMAN:
        aliases.add(" ".join([*tokens[:-1], NUMBER_TO_ROMAN[tokens[-1]]]))
    if base.startswith("matematicas "):
        aliases.add(base.replace("matematicas", "mates", 1))
        aliases.add(base.replace("matematicas", "matematica", 1))
    if base == "fundamentos de informatica":
        aliases.update({"funda de informatica", "funda informatica", "fundamentos informatica"})
    if base == "bases de datos":
        aliases.add("bdd")
    if base == "prevencion de riesgos laborales":
        aliases.update({"prevencion riesgos laborales", "riesgos laborales"})
    if base == "fundamentos geologicos de la ingenieria":
        aliases.update({"fundamentos geologicos", "geologicos de la ingenieria"})
    return {_normalize_subject_alias(alias) for alias in aliases if alias}


def _subject_suffix_number(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    last = tokens[-1]
    if last in ROMAN_VALUES:
        return ROMAN_VALUES[last]
    if last in NUMBER_TO_ROMAN:
        return last
    return None


def _score_subject_match(query: str, candidate_name: str) -> int:
    query_norm = _normalize_subject_alias(query)
    query_tokens = _subject_tokens(query_norm)
    if not query_tokens:
        return 0
    query_suffix = _subject_suffix_number(query_tokens)
    aliases = _subject_aliases_for_name(candidate_name)
    for alias in aliases:
        alias_tokens = _subject_tokens(alias)
        alias_suffix = _subject_suffix_number(alias_tokens)
        if query_suffix and alias_suffix and query_suffix != alias_suffix:
            continue
        if query_norm == alias:
            return 100
        if " ".join(query_tokens) == " ".join(alias_tokens):
            return 98
    best = 0
    query_token_set = set(query_tokens)
    for alias in aliases:
        alias_tokens = _subject_tokens(alias)
        alias_suffix = _subject_suffix_number(alias_tokens)
        if query_suffix and alias_suffix and query_suffix != alias_suffix:
            continue
        alias_token_set = set(alias_tokens)
        overlap = len(query_token_set & alias_token_set)
        if overlap == len(query_token_set):
            best = max(best, 80 + overlap)
        elif overlap >= max(1, len(query_token_set) - 1) and len(query_token_set) >= 2:
            best = max(best, 50 + overlap)
    return best
