from __future__ import annotations

# Carga un lote JSON generado por los scrapers tabulares dentro del esquema MySQL.
# Normaliza catalogo, fuentes y relaciones antes de confirmar la transaccion.
# El flujo general es: leer summary.json, crear registro en lotes, recorrer cada
# carpeta de titulacion, consolidar asignaturas/itinerarios a partir de horarios
# y examenes, insertar fuentes originales para trazabilidad, cargar hechos
# derivados y finalmente cargar el calendario global del lote.

import argparse
import hashlib
import json
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from database.connection import ConnectionAdapter, DatabaseError, connect_tabular_db
from database.mysql_schema import ensure_schema
from tabular.models import LoadLoteResult


def null_if_blank(value):
    # La fuente mezcla cadenas vacias y null semantico; la BD usa None para
    # simplificar filtros y evitar guardar espacios como valores reales.
    if isinstance(value, str):
        value = value.strip()
        return value if value else None
    return value


def serialize_json(value: dict | list | None) -> str:
    # Serializacion estable para campos JSON almacenados como LONGTEXT.
    return json.dumps(value or {}, ensure_ascii=False, sort_keys=True)


def get_exam_hash(
    asignatura_lote_id: int | None,
    asignatura_codigo: str,
    dia: int | None,
    mes: int | None,
    hora: str | None,
    convocatoria: str | None,
) -> str:
    """Crea hash unico para detectar cambios en examenes."""
    # El hash representa la identidad operativa del examen dentro del lote.
    # No incluye fuente_id para que el mismo examen pueda enlazarse a varias fuentes.
    data = f"{asignatura_lote_id}|{asignatura_codigo}|{dia}|{mes}|{hora}|{convocatoria}"
    return hashlib.md5(data.encode()).hexdigest()


def get_horario_hash(
    asignatura_lote_id: int,
    itinerario_id: int | None,
    cuatrimestre: int | None,
    dia_num: int | None,
    dia_semana: str | None,
    hora_inicio: str | None,
    hora_fin: str | None,
    duracion_min: int | None,
    turno: str | None,
    aula: str | None,
    semanas: str | None,
) -> str:
    # En horarios se incluyen mas campos que en examenes porque un mismo tramo
    # puede diferenciarse por turno, aula, semanas o itinerario.
    data = (
        asignatura_lote_id,
        itinerario_id,
        cuatrimestre,
        dia_num,
        dia_semana,
        hora_inicio,
        hora_fin,
        duracion_min,
        turno,
        aula,
        semanas,
    )
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def normalize_lookup_key(value: str | None) -> str | None:
    # Clave canonica para comparar nombres humanos: sin acentos, minusculas y
    # con separadores normalizados. Evita duplicar titulaciones por grafias.
    value = null_if_blank(value)
    if value is None:
        return None
    normalized = unicodedata.normalize("NFKD", value)
    stripped = "".join(char for char in normalized if not unicodedata.combining(char))
    cleaned = []
    last_was_space = False
    for char in stripped.lower():
        if char.isalnum():
            cleaned.append(char)
            last_was_space = False
        elif not last_was_space:
            cleaned.append(" ")
            last_was_space = True
    return "".join(cleaned).strip() or None


def normalize_itinerary_code(code: str | None, name: str | None = None) -> str | None:
    # Los itinerarios pueden venir por codigo, por nombre o como "Comunes".
    # Esta funcion produce una clave estable para cache y UNIQUE logicos.
    code = null_if_blank(code)
    if code:
        normalized = code.upper().replace(" ", "")
        if normalize_lookup_key(normalized) == "comun":
            return "COMUN"
        return normalized
    fallback = normalize_lookup_key(name)
    if fallback is None:
        return None
    if fallback == "comun":
        return "COMUN"
    return fallback.replace(" ", "_").upper()


def parse_int(value) -> int | None:
    value = null_if_blank(value)
    if value is None:
        return None
    return int(value)


def parse_float(value) -> float | None:
    value = null_if_blank(value)
    if value is None:
        return None
    return float(value)


def is_placeholder_aula(value: str | None) -> bool:
    # Algunas fuentes indican explicitamente que no hay aula definida; esos
    # textos no deben convertirse en aulas consultables por el usuario.
    normalized = normalize_lookup_key(value)
    return normalized is not None and normalized.startswith("no hay definidas")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class SourceDocument:
    # Representa un archivo JSON original del lote junto con su ruta relativa.
    # Se guarda entero en fuentes_scrapeo para auditoria y diffs.
    path: Path
    relative_path: str
    raw_text: str
    data: dict


@dataclass
class SubjectAccumulator:
    # Unifica datos de una asignatura que pueden venir repetidos en horarios
    # y examenes de distintos itinerarios dentro del mismo lote.
    codigo: str
    nombre: str | None = None
    nombre_ingles: str | None = None
    curso: str | None = None
    caracter: str | None = None
    creditos: float | None = None
    duracion: str | None = None
    itinerarios: set[str] = field(default_factory=set)

    def merge(
        self,
        *,
        nombre: str | None = None,
        nombre_ingles: str | None = None,
        curso: str | None = None,
        caracter: str | None = None,
        creditos: float | None = None,
        duracion: str | None = None,
        itinerary_code: str | None = None,
    ) -> None:
        self.nombre = self.nombre or null_if_blank(nombre)
        self.nombre_ingles = self.nombre_ingles or null_if_blank(nombre_ingles)
        self.curso = self.curso or null_if_blank(curso)
        self.caracter = self.caracter or null_if_blank(caracter)
        self.creditos = self.creditos if self.creditos is not None else creditos
        self.duracion = self.duracion or null_if_blank(duracion)
        if itinerary_code:
            self.itinerarios.add(itinerary_code)


def read_json_document(path: Path, lote_path: Path) -> SourceDocument:
    # Conserva raw_text para insertar exactamente el payload original en MySQL.
    raw_text = path.read_text(encoding="utf-8")
    return SourceDocument(
        path=path,
        relative_path=path.relative_to(lote_path).as_posix(),
        raw_text=raw_text,
        data=json.loads(raw_text),
    )


def find_latest_lote(raw_root: Path) -> Path:
    # Conveniencia CLI: los scrapers nombran lotes con timestamp ordenable.
    lots = sorted([path for path in raw_root.glob("lote_*") if path.is_dir()])
    if not lots:
        raise FileNotFoundError(f"No se encontraron lotes en {raw_root}")
    return lots[-1]


def ensure_schema_ready(connection: ConnectionAdapter) -> None:
    # La carga puede ejecutarse sobre una base recien creada o ya inicializada.
    ensure_schema(connection)


def load_lote_summary(lote_path: Path) -> tuple[dict, str, str]:
    # summary.json es la fuente normal del nombre/fecha del lote; si falta la
    # fecha se infiere del calendario porque siempre deberia existir uno.
    summary_path = lote_path / "summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    lote_name = summary.get("lote") or lote_path.name
    scraped_at = summary.get("scraped_at")

    if scraped_at is None:
        calendario_files = sorted((lote_path / "calendario").glob("*.json"))
        if not calendario_files:
            raise ValueError("No se pudo determinar scraped_at del lote.")
        calendario_data = read_json(calendario_files[0])
        scraped_at = calendario_data["meta"]["scraped_at"]

    return summary, lote_name, scraped_at


def extract_lote_course_info(summary: dict) -> tuple[int, int, int | None, str]:
    # year_cal/year_exam identifican el curso academico tabular; id_cal_param
    # conserva el parametro externo usado al hacer scraping.
    params = summary.get("params", {})
    year_cal = params.get("year_cal")
    year_exam = params.get("year_exam")
    id_cal_param = params.get("id_cal")

    if year_cal is None or year_exam is None:
        raise ValueError(
            "El resumen del lote no contiene `year_cal` y `year_exam`; no se puede identificar el curso del lote."
        )

    return int(year_cal), int(year_exam), parse_int(id_cal_param), f"{int(year_cal)}/{int(year_exam)}"


def collect_lote_stats(connection: ConnectionAdapter, lote_id: int) -> dict[str, int]:
    # Version local usada por loader; mantiene compatibilidad con placeholders
    # `?` porque ConnectionAdapter los traduce a la sintaxis PyMySQL.
    queries = {
        "fuentes_scrapeo": "SELECT COUNT(*) FROM fuentes_scrapeo WHERE lote_id = ?",
        "titulaciones_lote": "SELECT COUNT(*) FROM titulaciones_lote WHERE lote_id = ?",
        "itinerarios_lote": "SELECT COUNT(*) FROM itinerarios_lote WHERE lote_id = ?",
        "asignaturas_lote": "SELECT COUNT(*) FROM asignaturas_lote WHERE lote_id = ?",
        "asignatura_itinerarios_lote": """
            SELECT COUNT(*)
            FROM asignatura_itinerarios_lote ail
            JOIN asignaturas_lote al ON al.id = ail.asignatura_lote_id
            WHERE al.lote_id = ?
        """,
        "horarios": """
            SELECT COUNT(*)
            FROM horarios h
            JOIN asignaturas_lote al ON al.id = h.asignatura_lote_id
            WHERE al.lote_id = ?
        """,
        "aulas_curso_turno": """
            SELECT COUNT(*)
            FROM aulas_curso_turno act
            JOIN titulaciones_lote tl ON tl.id = act.titulacion_lote_id
            WHERE tl.lote_id = ?
        """,
        "aulas_itinerario": """
            SELECT COUNT(*)
            FROM aulas_itinerario ai
            JOIN titulaciones_lote tl ON tl.id = ai.titulacion_lote_id
            WHERE tl.lote_id = ?
        """,
        "examenes": """
            SELECT COUNT(*)
            FROM examenes e
            JOIN asignaturas_lote al ON al.id = e.asignatura_lote_id
            WHERE al.lote_id = ?
        """,
        "calendarios": "SELECT COUNT(*) FROM calendarios WHERE lote_id = ?",
        "calendario_cierre_actas": """
            SELECT COUNT(*)
            FROM calendario_cierre_actas cca
            JOIN calendarios c ON c.id = cca.calendario_id
            WHERE c.lote_id = ?
        """,
        "calendario_tfe_plazos": """
            SELECT COUNT(*)
            FROM calendario_tfe_plazos ctp
            JOIN calendarios c ON c.id = ctp.calendario_id
            WHERE c.lote_id = ?
        """,
        "calendario_dias_titulacion": """
            SELECT COUNT(*)
            FROM calendario_dias_titulacion cdt
            JOIN calendarios c ON c.id = cdt.calendario_id
            WHERE c.lote_id = ?
        """,
        "calendario_dias": """
            SELECT COUNT(*)
            FROM calendario_dias cd
            JOIN calendarios c ON c.id = cd.calendario_id
            WHERE c.lote_id = ?
        """,
        "calendario_num_dias": """
            SELECT COUNT(*)
            FROM calendario_num_dias cnd
            JOIN calendarios c ON c.id = cnd.calendario_id
            WHERE c.lote_id = ?
        """,
    }

    stats = {}
    for key, query in queries.items():
        stats[key] = connection.execute(query, (lote_id,)).fetchone()[0]
    return stats


class LoteLoader:
    # Objeto de carga para un lote concreto. Mantiene caches de IDs mientras
    # procesa una captura completa para reducir SELECT repetidos y garantizar
    # que los enlaces dentro del lote apuntan a las mismas filas.
    def __init__(self, connection: ConnectionAdapter, lote_id: int) -> None:
        self.connection = connection
        self.lote_id = lote_id
        # Caches de catalogo permanente y snapshots por lote. Las claves son
        # valores normalizados que representan las restricciones UNIQUE del esquema.
        self.titulacion_cache: dict[str, int] = {}
        self.titulacion_lote_cache: dict[int, int] = {}
        self.itinerario_cache: dict[tuple[int, str], int] = {}
        self.itinerario_lote_cache: dict[tuple[int, int], int] = {}
        self.asignatura_cache: dict[tuple[int, str], int] = {}
        self.asignatura_lote_cache: dict[tuple[int, int], int] = {}
        self.horario_cache: dict[tuple, int] = {}
        self.aula_curso_cache: dict[tuple, int] = {}
        self.aula_itinerario_cache: dict[tuple, int] = {}
        self.examen_cache: dict[tuple, int] = {}
        # Estadisticas de cambios en examenes
        self.examen_stats = {"nuevos": 0, "actualizados": 0, "sin_cambios": 0}

    def insert_source(
        self,
        *,
        titulacion_lote_id: int | None,
        tipo_fuente: str,
        document: SourceDocument,
    ) -> int:
        # Cada archivo JSON de entrada queda almacenado como fuente. Las tablas
        # derivadas enlazan a estas fuentes para auditoria y para comparar lotes.
        meta = document.data.get("meta", {})
        self.connection.execute(
            """
            INSERT INTO fuentes_scrapeo (
                lote_id,
                titulacion_lote_id,
                tipo_fuente,
                relative_path,
                source_url,
                scraped_at,
                params_json,
                payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.lote_id,
                titulacion_lote_id,
                tipo_fuente,
                document.relative_path,
                meta["source_url"],
                meta["scraped_at"],
                serialize_json(meta.get("params")),
                document.raw_text,
            ),
        )
        return self.connection.execute("SELECT LAST_INSERT_ID()").fetchone()[0]

    def resolve_titulacion(self, codigo_fuente: str, nombre: str) -> int:
        # Las titulaciones son catalogo permanente: si ya existen se actualiza
        # su nombre/codigo de referencia; si no, se insertan.
        nombre_normalizado = normalize_lookup_key(nombre)
        if nombre_normalizado is None:
            raise ValueError("La titulacion no tiene nombre valido.")

        cached = self.titulacion_cache.get(nombre_normalizado)
        if cached is not None:
            return cached

        row = self.connection.execute(
            "SELECT id FROM titulaciones WHERE nombre_normalizado = ?",
            (nombre_normalizado,),
        ).fetchone()

        if row is None:
            self.connection.execute(
                """
                INSERT INTO titulaciones (
                    codigo_fuente_referencia,
                    nombre_referencia,
                    nombre_normalizado
                ) VALUES (?, ?, ?)
                """,
                (codigo_fuente, nombre, nombre_normalizado),
            )
            titulacion_id = self.connection.execute(
                "SELECT LAST_INSERT_ID()"
            ).fetchone()[0]
        else:
            titulacion_id = row[0]
            self.connection.execute(
                """
                UPDATE titulaciones
                SET codigo_fuente_referencia = ?, nombre_referencia = ?, nombre_normalizado = ?
                WHERE id = ?
                """,
                (codigo_fuente, nombre, nombre_normalizado, titulacion_id),
            )

        self.titulacion_cache[nombre_normalizado] = titulacion_id
        return titulacion_id

    def find_titulacion_by_name(self, nombre: str | None) -> int | None:
        # Usado al cargar calendario, donde aparecen nombres de titulacion pero
        # no siempre codigos. Puede devolver None sin invalidar la fila calendario.
        nombre_normalizado = normalize_lookup_key(nombre)
        if nombre_normalizado is None:
            return None
        cached = self.titulacion_cache.get(nombre_normalizado)
        if cached is not None:
            return cached
        row = self.connection.execute(
            "SELECT id FROM titulaciones WHERE nombre_normalizado = ?",
            (nombre_normalizado,),
        ).fetchone()
        if row is None:
            return None
        self.titulacion_cache[nombre_normalizado] = row[0]
        return row[0]

    def ensure_titulacion_lote(
        self,
        *,
        titulacion_id: int,
        folder_code: str,
        codigo_fuente: str,
        nombre: str,
        centro: str | None,
        curso_academico: str | None,
    ) -> int:
        # Snapshot de una titulacion dentro de este lote: guarda el codigo de
        # carpeta/fuente y metadatos capturados en esa ejecucion concreta.
        cached = self.titulacion_lote_cache.get(titulacion_id)
        if cached is not None:
            return cached

        self.connection.execute(
            """
            INSERT INTO titulaciones_lote (
                lote_id,
                titulacion_id,
                folder_code,
                codigo_fuente,
                nombre,
                centro,
                curso_academico
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.lote_id,
                titulacion_id,
                folder_code,
                codigo_fuente,
                nombre,
                centro,
                curso_academico,
            ),
        )
        titulacion_lote_id = self.connection.execute(
            "SELECT LAST_INSERT_ID()"
        ).fetchone()[0]
        self.titulacion_lote_cache[titulacion_id] = titulacion_lote_id
        return titulacion_lote_id

    def resolve_itinerario(
        self,
        *,
        titulacion_id: int,
        codigo_fuente: str | None,
        nombre: str | None,
    ) -> int | None:
        # El itinerario pertenece al catalogo de una titulacion, no al lote.
        # Por eso se resuelve antes de crear la fila itinerarios_lote.
        codigo_normalizado = normalize_itinerary_code(codigo_fuente, nombre)
        if codigo_normalizado is None:
            return None

        cache_key = (titulacion_id, codigo_normalizado)
        cached = self.itinerario_cache.get(cache_key)
        if cached is not None:
            return cached

        nombre_referencia = null_if_blank(nombre)
        if nombre_referencia is None and codigo_normalizado == "COMUN":
            nombre_referencia = "Comunes"
        elif nombre_referencia is None:
            nombre_referencia = codigo_normalizado

        row = self.connection.execute(
            """
            SELECT id
            FROM itinerarios
            WHERE titulacion_id = ? AND codigo_normalizado = ?
            """,
            (titulacion_id, codigo_normalizado),
        ).fetchone()

        if row is None:
            self.connection.execute(
                """
                INSERT INTO itinerarios (
                    titulacion_id,
                    codigo_normalizado,
                    nombre_referencia
                ) VALUES (?, ?, ?)
                """,
                (titulacion_id, codigo_normalizado, nombre_referencia),
            )
            itinerario_id = self.connection.execute(
                "SELECT LAST_INSERT_ID()"
            ).fetchone()[0]
        else:
            itinerario_id = row[0]
            self.connection.execute(
                """
                UPDATE itinerarios
                SET nombre_referencia = COALESCE(?, nombre_referencia)
                WHERE id = ?
                """,
                (nombre_referencia, itinerario_id),
            )

        self.itinerario_cache[cache_key] = itinerario_id
        return itinerario_id

    def ensure_itinerario_lote(
        self,
        *,
        itinerario_id: int,
        codigo_fuente: str | None,
        nombre: str | None,
    ) -> int:
        # Snapshot del itinerario en el lote. Si la fuente no trae codigo/nombre,
        # se recuperan del catalogo ya resuelto para dejar una fila completa.
        cache_key = (self.lote_id, itinerario_id)
        cached = self.itinerario_lote_cache.get(cache_key)
        if cached is not None:
            return cached

        codigo_fuente = null_if_blank(codigo_fuente)
        nombre = null_if_blank(nombre)
        if codigo_fuente is None:
            codigo_fuente = self.connection.execute(
                "SELECT codigo_normalizado FROM itinerarios WHERE id = ?",
                (itinerario_id,),
            ).fetchone()[0]
        if nombre is None:
            nombre = self.connection.execute(
                "SELECT nombre_referencia FROM itinerarios WHERE id = ?",
                (itinerario_id,),
            ).fetchone()[0]

        self.connection.execute(
            """
            INSERT INTO itinerarios_lote (
                lote_id,
                itinerario_id,
                codigo_fuente,
                nombre
            ) VALUES (?, ?, ?, ?)
            """,
            (self.lote_id, itinerario_id, codigo_fuente, nombre),
        )
        itinerario_lote_id = self.connection.execute(
            "SELECT LAST_INSERT_ID()"
        ).fetchone()[0]
        self.itinerario_lote_cache[cache_key] = itinerario_lote_id
        return itinerario_lote_id

    def resolve_asignatura(self, *, titulacion_id: int, codigo: str, nombre: str) -> int:
        # La identidad estable de una asignatura es titulacion + codigo. El
        # nombre se refresca porque puede corregirse entre capturas.
        cache_key = (titulacion_id, codigo)
        cached = self.asignatura_cache.get(cache_key)
        if cached is not None:
            return cached

        row = self.connection.execute(
            """
            SELECT id
            FROM asignaturas
            WHERE titulacion_id = ? AND codigo = ?
            """,
            (titulacion_id, codigo),
        ).fetchone()

        if row is None:
            self.connection.execute(
                """
                INSERT INTO asignaturas (
                    titulacion_id,
                    codigo,
                    nombre_referencia
                ) VALUES (?, ?, ?)
                """,
                (titulacion_id, codigo, nombre),
            )
            asignatura_id = self.connection.execute(
                "SELECT LAST_INSERT_ID()"
            ).fetchone()[0]
        else:
            asignatura_id = row[0]
            self.connection.execute(
                """
                UPDATE asignaturas
                SET nombre_referencia = ?
                WHERE id = ?
                """,
                (nombre, asignatura_id),
            )

        self.asignatura_cache[cache_key] = asignatura_id
        return asignatura_id

    def ensure_asignatura_lote(
        self,
        *,
        asignatura_id: int,
        accumulator: SubjectAccumulator,
    ) -> int:
        # Snapshot de asignatura por lote: aqui se guardan atributos variables
        # de la captura, como curso, creditos, caracter o nombre en ingles.
        cache_key = (self.lote_id, asignatura_id)
        cached = self.asignatura_lote_cache.get(cache_key)
        if cached is not None:
            return cached

        self.connection.execute(
            """
            INSERT INTO asignaturas_lote (
                lote_id,
                asignatura_id,
                nombre,
                nombre_ingles,
                curso,
                caracter,
                creditos,
                duracion
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.lote_id,
                asignatura_id,
                accumulator.nombre or accumulator.codigo,
                accumulator.nombre_ingles,
                accumulator.curso,
                accumulator.caracter,
                accumulator.creditos,
                accumulator.duracion,
            ),
        )
        asignatura_lote_id = self.connection.execute(
            "SELECT LAST_INSERT_ID()"
        ).fetchone()[0]
        self.asignatura_lote_cache[cache_key] = asignatura_lote_id
        return asignatura_lote_id

    def link_asignatura_itinerario(self, *, asignatura_lote_id: int, itinerario_id: int) -> None:
        # Relacion many-to-many porque una asignatura puede aparecer en varios
        # itinerarios dentro del mismo lote.
        self.connection.execute(
            """
            INSERT IGNORE INTO asignatura_itinerarios_lote (
                asignatura_lote_id,
                itinerario_id
            ) VALUES (?, ?)
            """,
            (asignatura_lote_id, itinerario_id),
        )

    def _select_row_id(self, table: str, where_clause: str, params: tuple) -> int:
        # Tras INSERT IGNORE se necesita recuperar la fila existente o recien
        # insertada para poder enlazarla con su fuente.
        row = self.connection.execute(
            f"SELECT id FROM {table} WHERE {where_clause}",
            params,
        ).fetchone()
        if row is None:
            raise ValueError(f"No se pudo recuperar la fila en {table}.")
        return row[0]

    def upsert_horario(
        self,
        *,
        asignatura_lote_id: int,
        itinerario_id: int | None,
        cuatrimestre: int | None,
        dia_num: int | None,
        dia_semana: str | None,
        hora_inicio: str | None,
        hora_fin: str | None,
        duracion_min: int | None,
        turno: str | None,
        aula: str | None,
        semanas: str | None,
        fuente_id: int,
    ) -> None:
        # Los horarios se deduplican por hash de todos sus campos relevantes.
        # Despues se enlaza la fila con la fuente concreta que la produjo.
        cache_key = (
            asignatura_lote_id,
            itinerario_id,
            cuatrimestre,
            dia_num,
            dia_semana,
            hora_inicio,
            hora_fin,
            duracion_min,
            turno,
            aula,
            semanas,
        )
        horario_id = self.horario_cache.get(cache_key)
        if horario_id is None:
            horario_hash = get_horario_hash(*cache_key)
            params = (
                asignatura_lote_id,
                itinerario_id,
                cuatrimestre,
                dia_num,
                dia_semana,
                hora_inicio,
                hora_fin,
                duracion_min,
                turno,
                aula,
                semanas,
                horario_hash,
            )
            self.connection.execute(
                """
                INSERT IGNORE INTO horarios (
                    asignatura_lote_id,
                    itinerario_id,
                    cuatrimestre,
                    dia_num,
                    dia_semana,
                    hora_inicio,
                    hora_fin,
                    duracion_min,
                    turno,
                    aula,
                    semanas,
                    horario_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                params,
            )
            horario_id = self._select_row_id(
                "horarios",
                "horario_hash = ?",
                (horario_hash,),
            )
            self.horario_cache[cache_key] = horario_id

        self.connection.execute(
            """
            INSERT IGNORE INTO horario_fuentes (
                horario_id,
                fuente_id
            ) VALUES (?, ?)
            """,
            (horario_id, fuente_id),
        )

    def upsert_aula_curso_turno(
        self,
        *,
        titulacion_lote_id: int,
        curso: str,
        cuatrimestre: int,
        turno: str,
        aula: str,
        fuente_id: int,
    ) -> None:
        # Aulas declaradas a nivel de curso/cuatrimestre/turno, no de asignatura.
        # Complementan horarios cuando la fuente ofrece aulas agregadas.
        cache_key = (titulacion_lote_id, curso, cuatrimestre, turno, aula)
        aula_id = self.aula_curso_cache.get(cache_key)
        if aula_id is None:
            params = (titulacion_lote_id, curso, cuatrimestre, turno, aula)
            self.connection.execute(
                """
                INSERT IGNORE INTO aulas_curso_turno (
                    titulacion_lote_id,
                    curso,
                    cuatrimestre,
                    turno,
                    aula
                ) VALUES (?, ?, ?, ?, ?)
                """,
                params,
            )
            aula_id = self._select_row_id(
                "aulas_curso_turno",
                """
                titulacion_lote_id = ?
                AND curso = ?
                AND cuatrimestre = ?
                AND turno = ?
                AND aula = ?
                """,
                params,
            )
            self.aula_curso_cache[cache_key] = aula_id

        self.connection.execute(
            """
            INSERT IGNORE INTO aula_curso_turno_fuentes (
                aula_curso_turno_id,
                fuente_id
            ) VALUES (?, ?)
            """,
            (aula_id, fuente_id),
        )

    def upsert_aula_itinerario(
        self,
        *,
        titulacion_lote_id: int,
        itinerario_id: int,
        curso: str,
        cuatrimestre: int,
        aula: str,
        fuente_id: int,
    ) -> None:
        # Aulas agregadas por itinerario. Se cargan aparte porque no siempre
        # aparecen en los slots horarios de cada asignatura.
        cache_key = (titulacion_lote_id, itinerario_id, curso, cuatrimestre, aula)
        aula_id = self.aula_itinerario_cache.get(cache_key)
        if aula_id is None:
            params = (titulacion_lote_id, itinerario_id, curso, cuatrimestre, aula)
            self.connection.execute(
                """
                INSERT IGNORE INTO aulas_itinerario (
                    titulacion_lote_id,
                    itinerario_id,
                    curso,
                    cuatrimestre,
                    aula
                ) VALUES (?, ?, ?, ?, ?)
                """,
                params,
            )
            aula_id = self._select_row_id(
                "aulas_itinerario",
                """
                titulacion_lote_id = ?
                AND itinerario_id = ?
                AND curso = ?
                AND cuatrimestre = ?
                AND aula = ?
                """,
                params,
            )
            self.aula_itinerario_cache[cache_key] = aula_id

        self.connection.execute(
            """
            INSERT IGNORE INTO aula_itinerario_fuentes (
                aula_itinerario_id,
                fuente_id
            ) VALUES (?, ?)
            """,
            (aula_id, fuente_id),
        )

    def upsert_examen(
        self,
        *,
        asignatura_lote_id: int,
        itinerario_id: int | None,
        convocatoria: str | None,
        tipo_examen: str | None,
        dia: int | None,
        mes: int | None,
        hora: str | None,
        aula: str | None,
        fuente_id: int,
        asignatura_codigo: str = "",
    ) -> None:
        # Inserta examenes de forma idempotente por exam_hash y mantiene una
        # metrica simple de nuevos frente a repetidos para informes de carga.
        cache_key = (
            asignatura_lote_id,
            itinerario_id,
            convocatoria,
            tipo_examen,
            dia,
            mes,
            hora,
            aula,
        )
        
        # El hash evita duplicar el mismo examen si aparece en mas de una fuente
        # o si se recarga un lote con datos equivalentes.
        exam_hash = get_exam_hash(
            asignatura_lote_id,
            asignatura_codigo,
            dia,
            mes,
            hora,
            convocatoria,
        )
        
        examen_id = self.examen_cache.get(cache_key)
        if examen_id is None:
            # Buscar si existe por hash
            existing = self.connection.execute(
                "SELECT id FROM examenes WHERE exam_hash = ?",
                (exam_hash,),
            ).fetchone()
            
            if existing is None:
                # No existe ninguna fila equivalente: se crea el examen.
                params = (
                    asignatura_lote_id,
                    asignatura_codigo,
                    itinerario_id,
                    convocatoria,
                    tipo_examen,
                    dia,
                    mes,
                    hora,
                    aula,
                    exam_hash,
                )
                self.connection.execute(
                    """
                    INSERT INTO examenes (
                        asignatura_lote_id,
                        asignatura_codigo,
                        itinerario_id,
                        convocatoria,
                        tipo_examen,
                        dia,
                        mes,
                        hora,
                        aula,
                        exam_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
                examen_id = self.connection.execute("SELECT LAST_INSERT_ID()").fetchone()[0]
                self.examen_stats["nuevos"] += 1
            else:
                # Ya hay una fila equivalente: solo se conserva el enlace a fuente.
                examen_id = existing[0]
                self.examen_stats["sin_cambios"] += 1
            
            self.examen_cache[cache_key] = examen_id

        self.connection.execute(
            """
            INSERT IGNORE INTO examen_fuentes (
                examen_id,
                fuente_id
            ) VALUES (?, ?)
            """,
            (examen_id, fuente_id),
        )

    def load_titulacion_folder(self, folder: Path, lote_path: Path) -> None:
        # Carga una carpeta `titulaciones/<codigo>` completa. Antes de insertar
        # hechos, fusiona informacion de horarios y examenes para construir un
        # catalogo coherente de asignaturas e itinerarios de esa titulacion.
        metadata = read_json(folder / "metadata.json")
        codigo_fuente = metadata["codigo"]
        nombre = metadata["nombre"]
        folder_code = metadata.get("folder_code") or codigo_fuente

        horario_docs = [
            read_json_document(path, lote_path)
            for path in sorted((folder / "horarios").glob("*.json"))
        ]
        examen_docs = [
            read_json_document(path, lote_path)
            for path in sorted((folder / "examenes").glob("*.json"))
        ]

        if not horario_docs and not examen_docs:
            raise ValueError(f"No se encontraron fuentes para {folder.name}")

        titulacion_id = self.resolve_titulacion(codigo_fuente, nombre)

        centro = None
        curso_academico = None
        itinerary_registry: dict[str, dict[str, str | None]] = {}
        subjects: dict[str, SubjectAccumulator] = {}

        def remember_itinerary(raw_code: str | None, raw_name: str | None) -> str | None:
            # Registra itinerarios encontrados en cualquier fuente. Es comun
            # que horarios y examenes traigan datos complementarios.
            normalized = normalize_itinerary_code(raw_code, raw_name)
            if normalized is None:
                return None
            entry = itinerary_registry.setdefault(
                normalized,
                {
                    "codigo_fuente": null_if_blank(raw_code) or normalized,
                    "nombre": null_if_blank(raw_name),
                },
            )
            entry["codigo_fuente"] = entry["codigo_fuente"] or null_if_blank(raw_code) or normalized
            entry["nombre"] = entry["nombre"] or null_if_blank(raw_name)
            if entry["nombre"] is None and normalized == "COMUN":
                entry["nombre"] = "Comunes"
            return normalized

        for document in horario_docs:
            # Primera pasada sobre horarios: extrae metadatos de titulacion,
            # itinerarios y asignaturas, pero aun no inserta slots.
            horarios_data = document.data["horarios_data"]
            titulacion_data = horarios_data.get("titulacion", {})
            centro = centro or null_if_blank(titulacion_data.get("centro"))
            curso_academico = curso_academico or null_if_blank(titulacion_data.get("curso_academico"))

            for itinerary in horarios_data.get("itinerarios", []):
                remember_itinerary(itinerary.get("id"), itinerary.get("nombre"))

            for subject_row in horarios_data.get("asignaturas", []):
                subject = subjects.setdefault(
                    subject_row["codigo"],
                    SubjectAccumulator(codigo=subject_row["codigo"]),
                )
                itinerary_code = remember_itinerary(subject_row.get("itinerario"), None)
                subject.merge(
                    nombre=subject_row.get("nombre"),
                    nombre_ingles=subject_row.get("nombre_ingles"),
                    curso=subject_row.get("curso"),
                    caracter=subject_row.get("tipo"),
                    itinerary_code=itinerary_code,
                )

        for document in examen_docs:
            # Primera pasada sobre examenes: completa asignaturas con creditos,
            # caracter, duracion e itinerarios que no aparezcan en horarios.
            examenes_data = document.data["examenes_data"]

            for itinerary in examenes_data.get("itinerarios", []):
                remember_itinerary(itinerary.get("id"), itinerary.get("nombre"))

            for exam_row in examenes_data.get("examenes", []):
                if exam_row.get("asignatura_codigo") is None:
                    continue
                subject = subjects.setdefault(
                    exam_row["asignatura_codigo"],
                    SubjectAccumulator(codigo=exam_row["asignatura_codigo"]),
                )
                itinerary_code = remember_itinerary(
                    exam_row.get("itinerario_id"),
                    exam_row.get("itinerario_nombre"),
                )
                subject.merge(
                    nombre=exam_row.get("asignatura_nombre"),
                    curso=exam_row.get("curso"),
                    caracter=exam_row.get("caracter"),
                    creditos=parse_float(exam_row.get("creditos")),
                    duracion=exam_row.get("duracion"),
                    itinerary_code=itinerary_code,
                )

        titulacion_lote_id = self.ensure_titulacion_lote(
            titulacion_id=titulacion_id,
            folder_code=folder_code,
            codigo_fuente=codigo_fuente,
            nombre=nombre,
            centro=centro,
            curso_academico=curso_academico,
        )

        source_ids: dict[str, int] = {}
        # A partir de aqui cada fuente queda persistida y las filas derivadas
        # guardaran un enlace hacia su fuente original.
        for document in horario_docs:
            source_ids[document.relative_path] = self.insert_source(
                titulacion_lote_id=titulacion_lote_id,
                tipo_fuente="horarios",
                document=document,
            )
        for document in examen_docs:
            source_ids[document.relative_path] = self.insert_source(
                titulacion_lote_id=titulacion_lote_id,
                tipo_fuente="examenes",
                document=document,
            )

        itinerary_ids: dict[str, int] = {}
        # Se materializan itinerarios antes de asignaturas para poder enlazar
        # cada asignatura_lote con sus itinerarios.
        for normalized_code, info in sorted(itinerary_registry.items()):
            itinerario_id = self.resolve_itinerario(
                titulacion_id=titulacion_id,
                codigo_fuente=info["codigo_fuente"],
                nombre=info["nombre"],
            )
            if itinerario_id is None:
                continue
            self.ensure_itinerario_lote(
                itinerario_id=itinerario_id,
                codigo_fuente=info["codigo_fuente"],
                nombre=info["nombre"],
            )
            itinerary_ids[normalized_code] = itinerario_id

        subject_snapshot_ids: dict[str, int] = {}
        # Se crean asignaturas de catalogo y snapshots de lote en orden estable,
        # lo que facilita depurar cargas comparando IDs/estadisticas.
        for subject in sorted(subjects.values(), key=lambda item: (item.codigo is None, item.codigo or "")):
            if subject.codigo is None:
                continue
            asignatura_id = self.resolve_asignatura(
                titulacion_id=titulacion_id,
                codigo=subject.codigo,
                nombre=subject.nombre or subject.codigo,
            )
            asignatura_lote_id = self.ensure_asignatura_lote(
                asignatura_id=asignatura_id,
                accumulator=subject,
            )
            subject_snapshot_ids[subject.codigo] = asignatura_lote_id

            for itinerary_code in sorted(subject.itinerarios):
                itinerario_id = itinerary_ids.get(itinerary_code)
                if itinerario_id is None:
                    itinerario_id = self.resolve_itinerario(
                        titulacion_id=titulacion_id,
                        codigo_fuente=itinerary_code,
                        nombre="Comunes" if itinerary_code == "COMUN" else itinerary_code,
                    )
                    self.ensure_itinerario_lote(
                        itinerario_id=itinerario_id,
                        codigo_fuente=itinerary_code,
                        nombre="Comunes" if itinerary_code == "COMUN" else itinerary_code,
                    )
                    itinerary_ids[itinerary_code] = itinerario_id
                self.link_asignatura_itinerario(
                    asignatura_lote_id=asignatura_lote_id,
                    itinerario_id=itinerario_id,
                )

        for document in horario_docs:
            # Segunda pasada de horarios: ahora que existen IDs de titulacion,
            # asignatura e itinerario, se insertan aulas agregadas y slots.
            fuente_id = source_ids[document.relative_path]
            horarios_data = document.data["horarios_data"]

            for row in horarios_data.get("aulas_gr", []):
                # Aulas_gr describe aulas por curso/turno; se descartan
                # placeholders para que no contaminen respuestas de aula.
                curso = null_if_blank(row.get("curso"))
                cuatrimestre = parse_int(row.get("cuatrimestre"))
                turno = null_if_blank(row.get("turno"))
                aula = null_if_blank(row.get("aula"))
                if not curso or cuatrimestre is None or not turno or not aula or is_placeholder_aula(aula):
                    continue
                self.upsert_aula_curso_turno(
                    titulacion_lote_id=titulacion_lote_id,
                    curso=curso,
                    cuatrimestre=cuatrimestre,
                    turno=turno,
                    aula=aula,
                    fuente_id=fuente_id,
                )

            for row in horarios_data.get("aulas_gr_tit", []):
                # Aulas_gr_tit depende de itinerario, por eso necesita resolver
                # el codigo normalizado contra itinerary_ids.
                curso = null_if_blank(row.get("curso"))
                cuatrimestre = parse_int(row.get("cuatrimestre"))
                aula = null_if_blank(row.get("aula"))
                itinerario_id = itinerary_ids.get(normalize_itinerary_code(row.get("itinerario")))
                if (
                    not curso
                    or cuatrimestre is None
                    or itinerario_id is None
                    or not aula
                    or is_placeholder_aula(aula)
                ):
                    continue
                self.upsert_aula_itinerario(
                    titulacion_lote_id=titulacion_lote_id,
                    itinerario_id=itinerario_id,
                    curso=curso,
                    cuatrimestre=cuatrimestre,
                    aula=aula,
                    fuente_id=fuente_id,
                )

            for subject_row in horarios_data.get("asignaturas", []):
                # Los slots horarios solo se cargan si la asignatura fue
                # consolidada en la primera pasada.
                if subject_row.get("codigo") is None or subject_row["codigo"] not in subject_snapshot_ids:
                    continue
                asignatura_lote_id = subject_snapshot_ids[subject_row["codigo"]]
                itinerario_id = itinerary_ids.get(
                    normalize_itinerary_code(subject_row.get("itinerario"))
                )
                for slot in subject_row.get("horarios", []):
                    self.upsert_horario(
                        asignatura_lote_id=asignatura_lote_id,
                        itinerario_id=itinerario_id,
                        cuatrimestre=parse_int(slot.get("cuatrimestre")),
                        dia_num=parse_int(slot.get("dia_num")),
                        dia_semana=null_if_blank(slot.get("dia")),
                        hora_inicio=null_if_blank(slot.get("hora_inicio")),
                        hora_fin=null_if_blank(slot.get("hora_fin")),
                        duracion_min=parse_int(slot.get("duracion_min")),
                        turno=null_if_blank(slot.get("turno")),
                        aula=null_if_blank(slot.get("aula")),
                        semanas=null_if_blank(slot.get("semanas")),
                        fuente_id=fuente_id,
                    )

        for document in examen_docs:
            # Segunda pasada de examenes: inserta fechas/aulas de examen y las
            # enlaza con fuente y, cuando existe, con itinerario.
            fuente_id = source_ids[document.relative_path]
            examenes_data = document.data["examenes_data"]

            for row in examenes_data.get("examenes", []):
                if row.get("asignatura_codigo") is None or row["asignatura_codigo"] not in subject_snapshot_ids:
                    continue
                asignatura_lote_id = subject_snapshot_ids[row["asignatura_codigo"]]
                itinerario_id = itinerary_ids.get(
                    normalize_itinerary_code(
                        row.get("itinerario_id"),
                        row.get("itinerario_nombre"),
                    )
                )
                self.upsert_examen(
                    asignatura_lote_id=asignatura_lote_id,
                    itinerario_id=itinerario_id,
                    convocatoria=null_if_blank(row.get("convocatoria")),
                    tipo_examen=null_if_blank(row.get("tipo_examen")),
                    dia=parse_int(row.get("dia")),
                    mes=parse_int(row.get("mes")),
                    hora=null_if_blank(row.get("hora")),
                    aula=null_if_blank(row.get("aula")),
                    fuente_id=fuente_id,
                    asignatura_codigo=row.get("asignatura_codigo", ""),
                )

    def get_examen_stats(self) -> dict[str, int]:
        """Retorna estadisticas de cambios en examenes."""
        return {
            "nuevos": self.examen_stats["nuevos"],
            "actualizados": self.examen_stats["actualizados"],
            "sin_cambios": self.examen_stats["sin_cambios"],
        }

    def load_calendario(self, lote_path: Path) -> None:
        # Carga el calendario global del lote. A diferencia de horarios/examenes,
        # no pertenece a una titulacion concreta, aunque algunas filas mencionen
        # titulaciones por nombre.
        calendario_files = sorted((lote_path / "calendario").glob("*.json"))
        if len(calendario_files) != 1:
            raise ValueError(
                f"Se esperaba 1 archivo de calendario y hay {len(calendario_files)}"
            )

        document = read_json_document(calendario_files[0], lote_path)
        fuente_id = self.insert_source(
            titulacion_lote_id=None,
            tipo_fuente="calendario",
            document=document,
        )

        meta = document.data["meta"]
        calendario = document.data["calendario"]
        datos_cal = calendario.get("datos_cal", {})
        params = meta.get("params", {})

        self.connection.execute(
            """
            INSERT INTO calendarios (
                lote_id,
                fuente_id,
                titulo,
                subtitulo,
                centro,
                fecha_jc,
                year_param,
                id_cal_param
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.lote_id,
                fuente_id,
                null_if_blank(datos_cal.get("titulo")),
                null_if_blank(datos_cal.get("subtitulo")),
                null_if_blank(datos_cal.get("centro")),
                null_if_blank(calendario.get("fecha_jc")),
                params.get("year"),
                params.get("id"),
            ),
        )
        calendario_id = self.connection.execute(
            "SELECT LAST_INSERT_ID()"
        ).fetchone()[0]

        for row in calendario.get("cierre_actas", []):
            # Fechas de cierre de actas por convocatoria.
            self.connection.execute(
                """
                INSERT IGNORE INTO calendario_cierre_actas (
                    calendario_id,
                    convocatoria,
                    fecha_cierre
                ) VALUES (?, ?, ?)
                """,
                (
                    calendario_id,
                    null_if_blank(row.get("convocatoria")),
                    null_if_blank(row.get("fecha_cierre")),
                ),
            )

        for row in calendario.get("tfe_plazos", []):
            # Plazos de defensa de trabajos fin de estudios.
            self.connection.execute(
                """
                INSERT IGNORE INTO calendario_tfe_plazos (
                    calendario_id,
                    convocatoria,
                    orden,
                    fecha_ini,
                    fecha_fin
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    calendario_id,
                    str(row.get("convocatoria")) if row.get("convocatoria") is not None else "",
                    parse_int(row.get("orden")),
                    null_if_blank(row.get("fecha_ini")),
                    null_if_blank(row.get("fecha_fin")),
                ),
            )

        for row in calendario.get("dias_titulacion", []):
            # Dias especiales ligados a una titulacion concreta; si el nombre
            # no se puede resolver, se conserva igualmente el texto original.
            titulacion_nombre = null_if_blank(row.get("titulacion"))
            titulacion_id = self.find_titulacion_by_name(titulacion_nombre)
            self.connection.execute(
                """
                INSERT IGNORE INTO calendario_dias_titulacion (
                    calendario_id,
                    titulacion_id,
                    titulacion_nombre,
                    fecha
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    calendario_id,
                    titulacion_id,
                    titulacion_nombre,
                    null_if_blank(row.get("fecha")),
                ),
            )

        for row in calendario.get("dias", []):
            # Calendario dia a dia con codigos de estado/comportamiento tal
            # como vienen de la fuente institucional.
            self.connection.execute(
                """
                INSERT IGNORE INTO calendario_dias (
                    calendario_id,
                    mes_texto,
                    dia_semana_codigo,
                    dia_num,
                    estado_codigo,
                    como_codigo
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    calendario_id,
                    null_if_blank(row.get("mes_id")),
                    null_if_blank(row.get("dia_semana_tipo")),
                    parse_int(row.get("dia_num")),
                    parse_int(row.get("estado")),
                    parse_int(row.get("como")),
                ),
            )

        for row in calendario.get("num_dias", []):
            # Resumen numerico de dias por cuatrimestre y tipo.
            self.connection.execute(
                """
                INSERT IGNORE INTO calendario_num_dias (
                    calendario_id,
                    cuatrimestre,
                    tipo_dia,
                    num
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    calendario_id,
                    parse_int(row.get("cuatrimestre")),
                    null_if_blank(row.get("tipo_dia")),
                    parse_int(row.get("num")),
                ),
            )


def parse_args() -> argparse.Namespace:
    # CLI orientada a operaciones manuales: cargar el ultimo lote scrapeado o
    # una ruta concreta, opcionalmente reemplazando una carga previa del mismo lote.
    parser = argparse.ArgumentParser(
        description="Carga a MySQL un lote JSON con esquema historico normalizado."
    )
    parser.add_argument(
        "--lote-path",
        default=None,
        help="Ruta al lote (data/raw/lote_...). Si no se indica, usa el mas reciente.",
    )
    parser.add_argument(
        "--raw-root",
        default="data/raw",
        help="Ruta base donde estan los lotes.",
    )
    parser.add_argument(
        "--replace-lote",
        action="store_true",
        help="Si el lote ya existe en la BD, lo elimina y lo vuelve a cargar.",
    )
    return parser.parse_args()


def load_lote(
    connection: ConnectionAdapter,
    lote_path: Path,
    *,
    replace_lote: bool = False,
    ensure_schema: bool = False,
) -> LoadLoteResult:
    # Funcion programatica usada tanto por la CLI como por automation. No abre
    # conexion ni hace commit: deja la transaccion en manos del llamador.
    if not lote_path.exists():
        raise FileNotFoundError(f"Lote no encontrado: {lote_path}")

    if ensure_schema:
        ensure_schema_ready(connection)

    summary, lote_name, scraped_at = load_lote_summary(lote_path)
    year_cal, year_exam, id_cal_param, curso_lote = extract_lote_course_info(summary)
    params_json = serialize_json(summary.get("params"))
    summary_json = serialize_json(summary) if summary else None

    existing = connection.execute(
        "SELECT id FROM lotes WHERE nombre = ?",
        (lote_name,),
    ).fetchone()
    if existing is not None:
        # Evita duplicar una captura por accidente. Si se pide reemplazo, el
        # borrado del lote cascada elimina todas sus tablas dependientes.
        if replace_lote:
            connection.execute("DELETE FROM lotes WHERE id = ?", (existing[0],))
        else:
            raise ValueError(
                f"El lote {lote_name} ya esta cargado. Usa --replace-lote para recargarlo."
            )

    connection.execute(
        """
        INSERT INTO lotes (
            nombre,
            scraped_at,
            year_cal,
            year_exam,
            id_cal_param,
            curso_lote,
            params_json,
            summary_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lote_name,
            scraped_at,
            year_cal,
            year_exam,
            id_cal_param,
            curso_lote,
            params_json,
            summary_json,
        ),
    )
    lote_id = connection.execute("SELECT LAST_INSERT_ID()").fetchone()[0]

    titulacion_dirs = sorted(
        [path for path in (lote_path / "titulaciones").iterdir() if path.is_dir()]
    )
    if not titulacion_dirs:
        raise ValueError("No hay carpetas de titulaciones en el lote.")

    loader = LoteLoader(connection, lote_id)
    # Primero se cargan titulaciones para que el calendario pueda resolver
    # referencias por nombre cuando sea posible.
    for folder in titulacion_dirs:
        loader.load_titulacion_folder(folder, lote_path)
    loader.load_calendario(lote_path)
    stats = collect_lote_stats(connection, lote_id)
    return LoadLoteResult(
        lote_id=int(lote_id),
        lote_name=lote_name,
        year_cal=year_cal,
        year_exam=year_exam,
        stats=stats,
        exam_changes=loader.get_examen_stats(),
    )


def main() -> None:
    # Punto de entrada transaccional: schema ready, begin, carga, commit/rollback.
    args = parse_args()
    raw_root = Path(args.raw_root)
    lote_path = Path(args.lote_path) if args.lote_path else find_latest_lote(raw_root)

    try:
        with connect_tabular_db() as connection:
            ensure_schema_ready(connection)
            connection.begin()
            try:
                result = load_lote(connection, lote_path, replace_lote=args.replace_lote)
                connection.commit()
            except Exception:
                connection.rollback()
                raise
    except DatabaseError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"Carga completada desde lote: {lote_path.resolve()}")
    print(
        "Examenes - Nuevos: "
        f"{result.exam_changes['nuevos']}, Sin cambios: {result.exam_changes['sin_cambios']}"
    )
    print(json.dumps(result.stats, ensure_ascii=False))


if __name__ == "__main__":
    main()


