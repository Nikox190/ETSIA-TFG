from __future__ import annotations

# Logica de planificacion: intervalos periodicos y ocurrencias anuales.
# Decide si una ejecucion one-shot debe hacer trabajo real o salir como skip,
# usando el estado persistido para no repetir reglas anuales ya consumidas.

from dataclasses import dataclass
from datetime import datetime, timezone

from .timezones import resolve_timezone

from .config import AnnualRuleConfig, ScheduleConfig
from .state import UpdateState


@dataclass(frozen=True)
class AnnualOccurrence:
    # Instancia concreta de una regla anual para un ano determinado.
    rule_id: str
    local_datetime: str
    timezone: str
    key: str


@dataclass(frozen=True)
class SchedulingDecision:
    # Resultado completo del scheduler: si corre, por que corre y que ocurrencias
    # deben marcarse como consumidas al finalizar correctamente el run.
    run: bool
    reasons: tuple[str, ...]
    due_occurrences: tuple[AnnualOccurrence, ...]
    next_check_hint: datetime | None


def should_run(
    config: ScheduleConfig,
    state: UpdateState,
    now: datetime,
    *,
    force: bool = False,
) -> SchedulingDecision:
    # Punto de decision central. `force` evita toda logica temporal para ejecuciones manuales.
    now_utc = _ensure_aware_utc(now)
    if force:
        return SchedulingDecision(True, ("forced",), (), None)

    reasons: list[str] = []
    hints: list[datetime] = []

    if state.last_finished_at is None:
        # Sin estado previo, se permite una primera sincronizacion aunque no haya intervalo.
        reasons.append("first_run")
    elif config.interval_seconds == 0:
        reasons.append("interval_zero")
    elif config.interval_seconds > 0:
        due_at = state.last_finished_at + _seconds(config.interval_seconds)
        if now_utc >= due_at:
            reasons.append("interval_due")
        else:
            hints.append(due_at)

    due_annual = due_annual_occurrences(config, state, now_utc)
    if due_annual:
        # Las ocurrencias anuales son independientes del intervalo periodico.
        reasons.append("annual_due")

    run = bool(reasons or due_annual)
    next_hint = min(hints) if hints else None
    if not run:
        reasons.append("not_due")
    return SchedulingDecision(run, tuple(reasons), due_annual, next_hint)


def due_annual_occurrences(
    config: ScheduleConfig,
    state: UpdateState,
    now: datetime,
) -> tuple[AnnualOccurrence, ...]:
    # Revisa el ano actual y el anterior para cubrir arranques retrasados
    # justo despues de cambiar de ano.
    tz = resolve_timezone(config.timezone)
    now_local = _ensure_aware_utc(now).astimezone(tz)
    fired = set(state.annual_occurrences_fired)
    due: list[AnnualOccurrence] = []
    for rule in config.annual:
        for year in (now_local.year - 1, now_local.year):
            occurrence = annual_occurrence(rule, year, config.timezone)
            local_dt = datetime.fromisoformat(occurrence.local_datetime)
            if local_dt <= now_local and occurrence.key not in fired:
                # La key incluye regla, fecha local y timezone para no repetir
                # una ocurrencia aunque cambie el intervalo de ejecucion.
                due.append(occurrence)
    return tuple(sorted(due, key=lambda item: item.local_datetime))


def annual_occurrence(rule: AnnualRuleConfig, year: int, timezone_name: str) -> AnnualOccurrence:
    # Materializa una regla declarativa del TOML en una fecha local concreta.
    tz = resolve_timezone(timezone_name)
    local = datetime(year, rule.month, rule.day, rule.hour, rule.minute, tzinfo=tz)
    local_text = local.isoformat()
    key = f"{rule.id}@{local_text}@{timezone_name}"
    return AnnualOccurrence(rule.id, local_text, timezone_name, key)


def _ensure_aware_utc(value: datetime) -> datetime:
    # Todas las comparaciones internas se hacen en UTC aware.
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _seconds(value: int):
    # Import local para mantener arriba solo imports de dominio del scheduler.
    from datetime import timedelta

    return timedelta(seconds=value)
