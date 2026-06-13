from __future__ import annotations

# Define y aplica el esquema MySQL versionado para la informacion tabular.
# Lo usan mysql_admin y tabular.loader antes de cargar lotes.

from database.connection import ConnectionAdapter, get_schema_version, set_schema_version


SCHEMA_VERSION = 2


DROP_STATEMENTS = (
    "DROP VIEW IF EXISTS v_lote_actual",
    "DROP VIEW IF EXISTS v_ultimo_lote_scrapeado",
    "DROP VIEW IF EXISTS v_ultimo_lote_del_curso_mas_reciente",
    "DROP VIEW IF EXISTS v_lotes_recientes_por_curso",
    "DROP TABLE IF EXISTS examen_fuentes",
    "DROP TABLE IF EXISTS horario_fuentes",
    "DROP TABLE IF EXISTS aula_itinerario_fuentes",
    "DROP TABLE IF EXISTS aula_curso_turno_fuentes",
    "DROP TABLE IF EXISTS calendario_num_dias",
    "DROP TABLE IF EXISTS calendario_dias",
    "DROP TABLE IF EXISTS calendario_dias_titulacion",
    "DROP TABLE IF EXISTS calendario_tfe_plazos",
    "DROP TABLE IF EXISTS calendario_cierre_actas",
    "DROP TABLE IF EXISTS calendarios",
    "DROP TABLE IF EXISTS examenes",
    "DROP TABLE IF EXISTS horarios",
    "DROP TABLE IF EXISTS aulas_itinerario",
    "DROP TABLE IF EXISTS aulas_curso_turno",
    "DROP TABLE IF EXISTS asignatura_itinerarios_lote",
    "DROP TABLE IF EXISTS asignaturas_lote",
    "DROP TABLE IF EXISTS asignaturas",
    "DROP TABLE IF EXISTS itinerarios_lote",
    "DROP TABLE IF EXISTS itinerarios",
    "DROP TABLE IF EXISTS fuentes_scrapeo",
    "DROP TABLE IF EXISTS titulaciones_lote",
    "DROP TABLE IF EXISTS titulaciones",
    "DROP TABLE IF EXISTS lotes",
    "DROP TABLE IF EXISTS schema_migrations",
)


DDL_STATEMENTS = (
    # El esquema conserva el lote como unidad de carga y enlaza cada dato
    # derivado con sus fuentes para poder comparar actualizaciones.
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INT PRIMARY KEY,
        applied_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS lotes (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        nombre VARCHAR(255) NOT NULL UNIQUE,
        scraped_at VARCHAR(40) NOT NULL,
        year_cal INT NOT NULL,
        year_exam INT NOT NULL,
        id_cal_param INT,
        curso_lote VARCHAR(20) NOT NULL,
        params_json LONGTEXT NOT NULL,
        summary_json LONGTEXT,
        created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        INDEX idx_lotes_scraped_at (scraped_at),
        INDEX idx_lotes_curso (year_cal, year_exam, scraped_at)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS titulaciones (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        codigo_fuente_referencia VARCHAR(64),
        nombre_referencia VARCHAR(512) NOT NULL,
        nombre_normalizado VARCHAR(512) NOT NULL UNIQUE,
        INDEX idx_titulaciones_codigo_ref (codigo_fuente_referencia)
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS titulaciones_lote (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        lote_id BIGINT NOT NULL,
        titulacion_id BIGINT NOT NULL,
        folder_code VARCHAR(64) NOT NULL,
        codigo_fuente VARCHAR(64) NOT NULL,
        nombre VARCHAR(512) NOT NULL,
        centro VARCHAR(255),
        curso_academico VARCHAR(40),
        UNIQUE KEY uq_titulaciones_lote_lote_titulacion (lote_id, titulacion_id),
        UNIQUE KEY uq_titulaciones_lote_folder (lote_id, folder_code),
        INDEX idx_titulaciones_lote_lote (lote_id),
        INDEX idx_titulaciones_lote_titulacion (titulacion_id),
        CONSTRAINT fk_tl_lote FOREIGN KEY (lote_id) REFERENCES lotes(id) ON DELETE CASCADE,
        CONSTRAINT fk_tl_titulacion FOREIGN KEY (titulacion_id) REFERENCES titulaciones(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS fuentes_scrapeo (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        lote_id BIGINT NOT NULL,
        titulacion_lote_id BIGINT,
        tipo_fuente VARCHAR(32) NOT NULL,
        relative_path VARCHAR(700) NOT NULL,
        source_url TEXT NOT NULL,
        scraped_at VARCHAR(40) NOT NULL,
        params_json LONGTEXT,
        payload_json LONGTEXT NOT NULL,
        UNIQUE KEY uq_fuentes_lote_path (lote_id, relative_path),
        INDEX idx_fuentes_scrapeo_lote_tipo (lote_id, tipo_fuente),
        CONSTRAINT chk_fuentes_tipo CHECK (tipo_fuente IN ('calendario', 'horarios', 'examenes')),
        CONSTRAINT fk_fuentes_lote FOREIGN KEY (lote_id) REFERENCES lotes(id) ON DELETE CASCADE,
        CONSTRAINT fk_fuentes_tl FOREIGN KEY (titulacion_lote_id) REFERENCES titulaciones_lote(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS itinerarios (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        titulacion_id BIGINT NOT NULL,
        codigo_normalizado VARCHAR(255) NOT NULL,
        nombre_referencia VARCHAR(512) NOT NULL,
        UNIQUE KEY uq_itinerarios_titulacion_codigo (titulacion_id, codigo_normalizado),
        INDEX idx_itinerarios_titulacion (titulacion_id),
        CONSTRAINT fk_itinerarios_titulacion FOREIGN KEY (titulacion_id) REFERENCES titulaciones(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS itinerarios_lote (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        lote_id BIGINT NOT NULL,
        itinerario_id BIGINT NOT NULL,
        codigo_fuente VARCHAR(255) NOT NULL,
        nombre VARCHAR(512) NOT NULL,
        UNIQUE KEY uq_itinerarios_lote (lote_id, itinerario_id),
        INDEX idx_itinerarios_lote_lote (lote_id),
        CONSTRAINT fk_il_lote FOREIGN KEY (lote_id) REFERENCES lotes(id) ON DELETE CASCADE,
        CONSTRAINT fk_il_itinerario FOREIGN KEY (itinerario_id) REFERENCES itinerarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS asignaturas (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        titulacion_id BIGINT NOT NULL,
        codigo VARCHAR(64) NOT NULL,
        nombre_referencia VARCHAR(512) NOT NULL,
        UNIQUE KEY uq_asignaturas_titulacion_codigo (titulacion_id, codigo),
        INDEX idx_asignaturas_titulacion_codigo (titulacion_id, codigo),
        CONSTRAINT fk_asignaturas_titulacion FOREIGN KEY (titulacion_id) REFERENCES titulaciones(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS asignaturas_lote (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        lote_id BIGINT NOT NULL,
        asignatura_id BIGINT NOT NULL,
        nombre VARCHAR(512) NOT NULL,
        nombre_ingles VARCHAR(512),
        curso VARCHAR(20),
        caracter VARCHAR(128),
        creditos DOUBLE,
        duracion VARCHAR(128),
        UNIQUE KEY uq_asignaturas_lote (lote_id, asignatura_id),
        INDEX idx_asignaturas_lote_lote (lote_id),
        CONSTRAINT fk_al_lote FOREIGN KEY (lote_id) REFERENCES lotes(id) ON DELETE CASCADE,
        CONSTRAINT fk_al_asignatura FOREIGN KEY (asignatura_id) REFERENCES asignaturas(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS asignatura_itinerarios_lote (
        asignatura_lote_id BIGINT NOT NULL,
        itinerario_id BIGINT NOT NULL,
        PRIMARY KEY (asignatura_lote_id, itinerario_id),
        CONSTRAINT fk_ail_al FOREIGN KEY (asignatura_lote_id) REFERENCES asignaturas_lote(id) ON DELETE CASCADE,
        CONSTRAINT fk_ail_itinerario FOREIGN KEY (itinerario_id) REFERENCES itinerarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS horarios (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        asignatura_lote_id BIGINT NOT NULL,
        itinerario_id BIGINT,
        cuatrimestre INT,
        dia_num INT,
        dia_semana VARCHAR(64),
        hora_inicio VARCHAR(20),
        hora_fin VARCHAR(20),
        duracion_min INT,
        turno VARCHAR(64),
        aula VARCHAR(255),
        semanas VARCHAR(255),
        horario_hash CHAR(64) NOT NULL UNIQUE,
        INDEX idx_horarios_asignatura (asignatura_lote_id),
        INDEX idx_horarios_itinerario (itinerario_id),
        CONSTRAINT chk_horarios_cuatrimestre CHECK (cuatrimestre IN (1, 2) OR cuatrimestre IS NULL),
        CONSTRAINT fk_horarios_al FOREIGN KEY (asignatura_lote_id) REFERENCES asignaturas_lote(id) ON DELETE CASCADE,
        CONSTRAINT fk_horarios_itinerario FOREIGN KEY (itinerario_id) REFERENCES itinerarios(id) ON DELETE SET NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS horario_fuentes (
        horario_id BIGINT NOT NULL,
        fuente_id BIGINT NOT NULL,
        PRIMARY KEY (horario_id, fuente_id),
        CONSTRAINT fk_hf_horario FOREIGN KEY (horario_id) REFERENCES horarios(id) ON DELETE CASCADE,
        CONSTRAINT fk_hf_fuente FOREIGN KEY (fuente_id) REFERENCES fuentes_scrapeo(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS aulas_curso_turno (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        titulacion_lote_id BIGINT NOT NULL,
        curso VARCHAR(20) NOT NULL,
        cuatrimestre INT NOT NULL,
        turno VARCHAR(64) NOT NULL,
        aula VARCHAR(255) NOT NULL,
        UNIQUE KEY uq_aulas_curso_turno_logicas (titulacion_lote_id, curso, cuatrimestre, turno, aula),
        CONSTRAINT chk_act_cuatrimestre CHECK (cuatrimestre IN (1, 2)),
        CONSTRAINT fk_act_tl FOREIGN KEY (titulacion_lote_id) REFERENCES titulaciones_lote(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS aula_curso_turno_fuentes (
        aula_curso_turno_id BIGINT NOT NULL,
        fuente_id BIGINT NOT NULL,
        PRIMARY KEY (aula_curso_turno_id, fuente_id),
        CONSTRAINT fk_actf_act FOREIGN KEY (aula_curso_turno_id) REFERENCES aulas_curso_turno(id) ON DELETE CASCADE,
        CONSTRAINT fk_actf_fuente FOREIGN KEY (fuente_id) REFERENCES fuentes_scrapeo(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS aulas_itinerario (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        titulacion_lote_id BIGINT NOT NULL,
        itinerario_id BIGINT NOT NULL,
        curso VARCHAR(20) NOT NULL,
        cuatrimestre INT NOT NULL,
        aula VARCHAR(255) NOT NULL,
        UNIQUE KEY uq_aulas_itinerario_logicas (titulacion_lote_id, itinerario_id, curso, cuatrimestre, aula),
        CONSTRAINT chk_ai_cuatrimestre CHECK (cuatrimestre IN (1, 2)),
        CONSTRAINT fk_ai_tl FOREIGN KEY (titulacion_lote_id) REFERENCES titulaciones_lote(id) ON DELETE CASCADE,
        CONSTRAINT fk_ai_itinerario FOREIGN KEY (itinerario_id) REFERENCES itinerarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS aula_itinerario_fuentes (
        aula_itinerario_id BIGINT NOT NULL,
        fuente_id BIGINT NOT NULL,
        PRIMARY KEY (aula_itinerario_id, fuente_id),
        CONSTRAINT fk_aif_ai FOREIGN KEY (aula_itinerario_id) REFERENCES aulas_itinerario(id) ON DELETE CASCADE,
        CONSTRAINT fk_aif_fuente FOREIGN KEY (fuente_id) REFERENCES fuentes_scrapeo(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS examenes (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        asignatura_lote_id BIGINT NOT NULL,
        asignatura_codigo VARCHAR(64),
        itinerario_id BIGINT,
        convocatoria VARCHAR(255),
        tipo_examen VARCHAR(255),
        dia INT,
        mes INT,
        hora VARCHAR(64),
        aula VARCHAR(255),
        exam_hash VARCHAR(64) UNIQUE,
        INDEX idx_examenes_asignatura (asignatura_lote_id),
        INDEX idx_examenes_itinerario (itinerario_id),
        CONSTRAINT fk_examenes_al FOREIGN KEY (asignatura_lote_id) REFERENCES asignaturas_lote(id) ON DELETE CASCADE,
        CONSTRAINT fk_examenes_itinerario FOREIGN KEY (itinerario_id) REFERENCES itinerarios(id) ON DELETE SET NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS examen_fuentes (
        examen_id BIGINT NOT NULL,
        fuente_id BIGINT NOT NULL,
        PRIMARY KEY (examen_id, fuente_id),
        CONSTRAINT fk_ef_examen FOREIGN KEY (examen_id) REFERENCES examenes(id) ON DELETE CASCADE,
        CONSTRAINT fk_ef_fuente FOREIGN KEY (fuente_id) REFERENCES fuentes_scrapeo(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calendarios (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        lote_id BIGINT NOT NULL UNIQUE,
        fuente_id BIGINT NOT NULL UNIQUE,
        titulo VARCHAR(512),
        subtitulo VARCHAR(512),
        centro VARCHAR(255),
        fecha_jc VARCHAR(40),
        year_param INT,
        id_cal_param INT,
        CONSTRAINT fk_cal_lote FOREIGN KEY (lote_id) REFERENCES lotes(id) ON DELETE CASCADE,
        CONSTRAINT fk_cal_fuente FOREIGN KEY (fuente_id) REFERENCES fuentes_scrapeo(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calendario_cierre_actas (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        calendario_id BIGINT NOT NULL,
        convocatoria VARCHAR(255) NOT NULL,
        fecha_cierre VARCHAR(40) NOT NULL,
        UNIQUE KEY uq_calendario_cierre_actas (calendario_id, convocatoria, fecha_cierre),
        CONSTRAINT fk_cca_cal FOREIGN KEY (calendario_id) REFERENCES calendarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calendario_tfe_plazos (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        calendario_id BIGINT NOT NULL,
        convocatoria VARCHAR(255) NOT NULL,
        orden INT,
        fecha_ini VARCHAR(40),
        fecha_fin VARCHAR(40),
        CONSTRAINT fk_ctp_cal FOREIGN KEY (calendario_id) REFERENCES calendarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calendario_dias_titulacion (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        calendario_id BIGINT NOT NULL,
        titulacion_id BIGINT,
        titulacion_nombre VARCHAR(512) NOT NULL,
        fecha VARCHAR(40) NOT NULL,
        CONSTRAINT fk_cdt_cal FOREIGN KEY (calendario_id) REFERENCES calendarios(id) ON DELETE CASCADE,
        CONSTRAINT fk_cdt_titulacion FOREIGN KEY (titulacion_id) REFERENCES titulaciones(id) ON DELETE SET NULL
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calendario_dias (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        calendario_id BIGINT NOT NULL,
        mes_texto VARCHAR(255) NOT NULL,
        dia_semana_codigo VARCHAR(16),
        dia_num INT,
        estado_codigo INT,
        como_codigo INT,
        INDEX idx_calendario_dias_mes (mes_texto),
        CONSTRAINT fk_cd_cal FOREIGN KEY (calendario_id) REFERENCES calendarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
    """
    CREATE TABLE IF NOT EXISTS calendario_num_dias (
        id BIGINT AUTO_INCREMENT PRIMARY KEY,
        calendario_id BIGINT NOT NULL,
        cuatrimestre INT NOT NULL,
        tipo_dia VARCHAR(255) NOT NULL,
        num INT NOT NULL,
        UNIQUE KEY uq_calendario_num_dias (calendario_id, cuatrimestre, tipo_dia),
        CONSTRAINT fk_cnd_cal FOREIGN KEY (calendario_id) REFERENCES calendarios(id) ON DELETE CASCADE
    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
    """,
)


UNIQUE_INDEX_STATEMENTS = (
    """
    CREATE UNIQUE INDEX uq_calendario_tfe_plazos ON calendario_tfe_plazos (
        calendario_id,
        convocatoria,
        ((COALESCE(orden, -1))),
        ((COALESCE(fecha_ini, ''))),
        ((COALESCE(fecha_fin, '')))
    )
    """,
    """
    CREATE UNIQUE INDEX uq_calendario_dias_titulacion ON calendario_dias_titulacion (
        calendario_id,
        ((COALESCE(titulacion_id, 0))),
        titulacion_nombre,
        fecha
    )
    """,
    """
    CREATE UNIQUE INDEX uq_calendario_dias ON calendario_dias (
        calendario_id,
        mes_texto,
        ((COALESCE(dia_semana_codigo, ''))),
        ((COALESCE(dia_num, -1))),
        ((COALESCE(estado_codigo, -1))),
        ((COALESCE(como_codigo, -1)))
    )
    """,
)


VIEW_STATEMENTS = (
    """
    CREATE OR REPLACE VIEW v_ultimo_lote_scrapeado AS
    SELECT *
    FROM lotes
    WHERE id = (
        SELECT id
        FROM lotes
        ORDER BY scraped_at DESC, id DESC
        LIMIT 1
    )
    """,
    """
    CREATE OR REPLACE VIEW v_ultimo_lote_del_curso_mas_reciente AS
    SELECT *
    FROM lotes
    WHERE id = (
        SELECT id
        FROM lotes
        ORDER BY year_cal DESC, year_exam DESC, scraped_at DESC, id DESC
        LIMIT 1
    )
    """,
    """
    CREATE OR REPLACE VIEW v_lotes_recientes_por_curso AS
    SELECT l.*
    FROM lotes l
    WHERE l.id = (
        SELECT l2.id
        FROM lotes l2
        WHERE l2.year_cal = l.year_cal
          AND l2.year_exam = l.year_exam
        ORDER BY l2.scraped_at DESC, l2.id DESC
        LIMIT 1
    )
    """,
    """
    CREATE OR REPLACE VIEW v_lote_actual AS
    SELECT *
    FROM v_ultimo_lote_scrapeado
    """,
)


def drop_schema(connection: ConnectionAdapter) -> None:
    connection.execute("SET FOREIGN_KEY_CHECKS = 0")
    for statement in DROP_STATEMENTS:
        connection.execute(statement)
    connection.execute("SET FOREIGN_KEY_CHECKS = 1")
    connection.commit()


def create_schema(connection: ConnectionAdapter, *, drop_existing: bool = False) -> None:
    if drop_existing:
        drop_schema(connection)
    for statement in DDL_STATEMENTS:
        connection.execute(statement)
    for statement in UNIQUE_INDEX_STATEMENTS:
        _execute_ignoring_duplicate_index(connection, statement)
    for statement in VIEW_STATEMENTS:
        connection.execute(statement)
    set_schema_version(connection, SCHEMA_VERSION)
    connection.commit()


def ensure_schema(connection: ConnectionAdapter) -> None:
    version = get_schema_version(connection)
    if version == SCHEMA_VERSION:
        return
    if version == 0:
        create_schema(connection, drop_existing=False)
        return
    raise RuntimeError(f"Version de esquema MySQL incompatible: {version}. Esperada: {SCHEMA_VERSION}.")


def _execute_ignoring_duplicate_index(connection: ConnectionAdapter, statement: str) -> None:
    try:
        connection.execute(statement)
    except Exception as exc:
        if "Duplicate key name" not in str(exc) and "already exists" not in str(exc):
            raise
