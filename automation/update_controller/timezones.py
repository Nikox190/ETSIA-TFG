from __future__ import annotations

# Resolucion de zonas horarias con fallback manual para Europe/Madrid.
# Evita que el scheduler falle en Windows si no esta instalado el paquete tzdata,
# manteniendo reglas DST suficientes para la planificacion local del proyecto.

from datetime import datetime, timedelta, timezone, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def resolve_timezone(name: str) -> tzinfo:
    # Preferencia: ZoneInfo real del sistema/paquete tzdata. Solo se cae al
    # fallback manual para zonas conocidas y usadas por el controlador.
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        if name == "Europe/Madrid":
            return EuropeMadridFallback()
        if name == "UTC":
            return timezone.utc
        raise


class EuropeMadridFallback(tzinfo):
    """Fallback for Windows environments without the tzdata package."""

    def tzname(self, dt: datetime | None) -> str:
        # Nombre visible de zona segun si la fecha esta en horario de verano.
        return "CEST" if self.dst(dt) else "CET"

    def utcoffset(self, dt: datetime | None) -> timedelta:
        # Madrid es UTC+1 base y UTC+2 durante DST.
        return timedelta(hours=1) + self.dst(dt)

    def dst(self, dt: datetime | None) -> timedelta:
        # Regla europea: del ultimo domingo de marzo al ultimo domingo de octubre.
        if dt is None:
            return timedelta(0)
        naive = dt.replace(tzinfo=None)
        start_local = _last_sunday(naive.year, 3).replace(hour=2)
        end_local = _last_sunday(naive.year, 10).replace(hour=3)
        if start_local <= naive < end_local:
            return timedelta(hours=1)
        return timedelta(0)

    def fromutc(self, dt: datetime) -> datetime:
        # Implementacion necesaria para que astimezone() funcione correctamente
        # con este tzinfo manual.
        if dt.tzinfo is not self:
            raise ValueError("fromutc: dt.tzinfo is not self")
        naive_utc = dt.replace(tzinfo=None)
        start_utc = _last_sunday(naive_utc.year, 3).replace(hour=1)
        end_utc = _last_sunday(naive_utc.year, 10).replace(hour=1)
        offset = timedelta(hours=2) if start_utc <= naive_utc < end_utc else timedelta(hours=1)
        return (naive_utc + offset).replace(tzinfo=self)


def _last_sunday(year: int, month: int) -> datetime:
    # Calcula el ultimo domingo de un mes para las transiciones DST europeas.
    if month == 12:
        current = datetime(year + 1, 1, 1)
    else:
        current = datetime(year, month + 1, 1)
    current -= timedelta(days=1)
    while current.weekday() != 6:
        current -= timedelta(days=1)
    return current
