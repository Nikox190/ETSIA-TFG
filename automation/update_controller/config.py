from __future__ import annotations

# Carga, valida y normaliza config/update.toml para el controlador de actualizaciones.
# Centraliza todos los defaults para que runner.py y las ramas tabular/semantica
# reciban un objeto tipado en lugar de leer TOML, rutas o variables dispersas.

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfoNotFoundError

from project_paths import PROJECT_ROOT

from .timezones import resolve_timezone


class ConfigError(ValueError):
    # Error de configuracion previsto; se separa de errores de ejecucion de pipelines.
    pass


@dataclass(frozen=True)
class ExecutionConfig:
    # Opciones transversales de ejecucion del controlador.
    log_level: str = "INFO"


@dataclass(frozen=True)
class AnnualRuleConfig:
    # Regla puntual anual; schedule.py la convierte en ocurrencias por ano.
    id: str
    month: int
    day: int
    hour: int = 0
    minute: int = 0


@dataclass(frozen=True)
class ScheduleConfig:
    # Combina intervalos periodicos con reglas anuales consumibles una sola vez.
    timezone: str = "Europe/Madrid"
    interval_seconds: int = 0
    annual: tuple[AnnualRuleConfig, ...] = ()


@dataclass(frozen=True)
class PipelinesConfig:
    # Flags de alto nivel para activar o desactivar cada rama del controlador.
    tabular: bool = True
    semantic: bool = False


@dataclass(frozen=True)
class CleanupConfig:
    # Politica de limpieza previa/posterior de backups, temporales y corpus huerfanos.
    enabled: bool = True
    backup_keep_last: int = 5
    backup_min_age_days: int = 7
    temporal_max_age_hours: int = 48
    orphaned_semantic_corpus: bool = True


@dataclass(frozen=True)
class PathsConfig:
    # Rutas operativas. Los valores relativos del TOML se resuelven contra
    # config_dir, mientras que estos defaults viven anclados a PROJECT_ROOT.
    state_path: Path = PROJECT_ROOT / "data" / "update_state.json"
    log_path: Path = PROJECT_ROOT / "logs" / "update_controller.log"
    lock_path: Path = PROJECT_ROOT / "data" / "update_controller.lock"
    run_log_root: Path = PROJECT_ROOT / "data" / "update_runs"
    tabular_tmp_root: Path = PROJECT_ROOT / "u" / "tabular"
    tabular_archive_root: Path = PROJECT_ROOT / "data" / "raw"
    backup_root: Path = PROJECT_ROOT / "backups" / "update_controller"
    semantic_root: Path = PROJECT_ROOT / "data" / "guias_docentes"
    semantic_tmp_root: Path = PROJECT_ROOT / "u" / "semantic"
    vector_db_root: Path = PROJECT_ROOT / "data" / "vector_db" / "chroma"


@dataclass(frozen=True)
class TabularConfig:
    # Parametros del refresco tabular: cursos objetivo, id_cal y limites de scrapeo.
    academic_year_start_month: int = 9
    next_course_from_month: int = 6
    years: tuple[int, ...] = ()
    id_cal: int | None = None
    default_id_cal: int = 51
    cuatrs: str = "1,2"
    timeout: int = 30
    insecure: bool = False
    max_titulaciones: int | None = None
    allow_without_backup: bool = False


@dataclass(frozen=True)
class SemanticConfig:
    # Parametros de refresco de guias docentes y limites para ejecuciones controladas.
    courses: tuple[str, ...] = ()
    timeout: int = 20
    retries: int = 1
    html_timeout: int = 2
    html_retries: int = 0
    insecure: bool = False
    max_titulaciones: int | None = None
    max_guias: int | None = None


@dataclass(frozen=True)
class UpdateControllerConfig:
    # Objeto raiz que se pasa por el controlador; mantiene la ruta original para
    # auditoria y fingerprint de configuracion.
    config_path: Path
    config_dir: Path
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    pipelines: PipelinesConfig = field(default_factory=PipelinesConfig)
    cleanup: CleanupConfig = field(default_factory=CleanupConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    tabular: TabularConfig = field(default_factory=TabularConfig)
    semantic: SemanticConfig = field(default_factory=SemanticConfig)


def load_config(path: Path | str = PROJECT_ROOT / "config" / "update.toml") -> UpdateControllerConfig:
    # Entrada publica: resuelve la ruta, parsea TOML, construye dataclasses y valida.
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    config_path = config_path.resolve()
    if not config_path.exists():
        raise ConfigError(f"No existe el fichero de configuracion: {config_path}")
    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    config = config_from_dict(raw, config_path=config_path)
    validate_config(config)
    return config


def config_from_dict(raw: dict[str, Any], *, config_path: Path) -> UpdateControllerConfig:
    # Traduce el diccionario crudo del TOML al arbol tipado usado por el runtime.
    config_dir = config_path.parent.resolve()
    execution = ExecutionConfig(**(raw.get("execution") or {}))
    schedule = _schedule_from_dict(raw.get("schedule") or {})
    pipelines = PipelinesConfig(**(raw.get("pipelines") or {}))
    cleanup = CleanupConfig(**(raw.get("cleanup") or {}))
    paths = _paths_from_dict(raw.get("paths") or {}, config_dir)
    tabular = TabularConfig(**_tupled(raw.get("tabular") or {}, "years"))
    semantic = SemanticConfig(**_tupled(raw.get("semantic") or {}, "courses"))
    return UpdateControllerConfig(
        config_path=config_path.resolve(),
        config_dir=config_dir,
        execution=execution,
        schedule=schedule,
        pipelines=pipelines,
        cleanup=cleanup,
        paths=paths,
        tabular=tabular,
        semantic=semantic,
    )


def _schedule_from_dict(raw: dict[str, Any]) -> ScheduleConfig:
    # Las reglas anuales llegan como lista de tablas TOML y se vuelven tupla inmutable.
    annual_raw = raw.get("annual") or []
    annual = tuple(AnnualRuleConfig(**item) for item in annual_raw)
    return ScheduleConfig(
        timezone=raw.get("timezone", "Europe/Madrid"),
        interval_seconds=int(raw.get("interval_seconds", 0)),
        annual=annual,
    )


def _paths_from_dict(raw: dict[str, Any], config_dir: Path) -> PathsConfig:
    # Mezcla defaults con overrides y normaliza todas las rutas antes de validarlas.
    defaults = asdict(PathsConfig())
    values: dict[str, Path] = {}
    for key, default in defaults.items():
        value = raw.get(key, default)
        values[key] = _resolve_config_path(value, config_dir)
    return PathsConfig(**values)


def _resolve_config_path(value: str | Path, config_dir: Path) -> Path:
    # Las rutas relativas del TOML son relativas al propio archivo de config,
    # no necesariamente al directorio desde donde se lanza el proceso.
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (config_dir / path).resolve()


def _tupled(raw: dict[str, Any], key: str) -> dict[str, Any]:
    # Normaliza listas TOML a tuplas para mantener las configs congeladas/hashables.
    values = dict(raw)
    if key in values:
        values[key] = tuple(values[key] or ())
    return values


def validate_config(config: UpdateControllerConfig) -> None:
    # Agrupa todos los errores para que el usuario corrija la config en una pasada.
    errors: list[str] = []
    if not (config.pipelines.tabular or config.pipelines.semantic):
        errors.append("Debe haber al menos un pipeline activo.")
    try:
        resolve_timezone(config.schedule.timezone)
    except ZoneInfoNotFoundError:
        errors.append(f"Timezone invalida: {config.schedule.timezone!r}.")
    if config.schedule.interval_seconds < 0:
        errors.append("schedule.interval_seconds debe ser >= 0.")
    for rule in config.schedule.annual:
        if not rule.id.strip():
            errors.append("Cada regla anual necesita id no vacio.")
        if not 1 <= rule.month <= 12:
            errors.append(f"Mes anual invalido en {rule.id!r}: {rule.month}.")
        if not 1 <= rule.day <= 31:
            errors.append(f"Dia anual invalido en {rule.id!r}: {rule.day}.")
        if not 0 <= rule.hour <= 23 or not 0 <= rule.minute <= 59:
            errors.append(f"Hora anual invalida en {rule.id!r}.")
    if config.tabular.academic_year_start_month not in range(1, 13):
        errors.append("tabular.academic_year_start_month debe estar entre 1 y 12.")
    if config.tabular.next_course_from_month not in range(1, 13):
        errors.append("tabular.next_course_from_month debe estar entre 1 y 12.")
    if config.cleanup.backup_keep_last < 0:
        errors.append("cleanup.backup_keep_last debe ser >= 0.")
    if config.cleanup.temporal_max_age_hours < 0:
        errors.append("cleanup.temporal_max_age_hours debe ser >= 0.")
    if errors:
        raise ConfigError("Configuracion invalida:\n- " + "\n- ".join(errors))


def normalized_config_dict(config: UpdateControllerConfig) -> dict[str, Any]:
    # Representacion estable para auditoria: excluye rutas del propio archivo TOML
    # porque no cambian el comportamiento operativo del controlador.
    payload = asdict(config)
    payload.pop("config_path", None)
    payload.pop("config_dir", None)
    return _jsonable(payload)


def config_fingerprint(config: UpdateControllerConfig) -> str:
    # Huella reproducible de la configuracion normalizada, guardada en el estado.
    raw = json.dumps(normalized_config_dict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    # Convierte dataclasses ya expandidas a tipos serializables por JSON.
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value
