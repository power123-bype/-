from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

UTC = timezone.utc


def utc_to_market_local(timestamp: datetime, timezone_name: str) -> datetime:
    normalized = timestamp.astimezone(UTC)
    try:
        return normalized.astimezone(ZoneInfo(timezone_name))
    except ZoneInfoNotFoundError:
        if timezone_name != 'Europe/Copenhagen':
            raise
        offset = _copenhagen_offset(normalized)
        return normalized.astimezone(timezone(offset))


def local_midnight_to_utc(local_date: date, timezone_name: str) -> datetime:
    naive_local = datetime.combine(local_date, time.min)
    try:
        return naive_local.replace(tzinfo=ZoneInfo(timezone_name)).astimezone(UTC)
    except ZoneInfoNotFoundError:
        if timezone_name != 'Europe/Copenhagen':
            raise
        for hours in (1, 2):
            candidate = (naive_local - timedelta(hours=hours)).replace(tzinfo=UTC)
            if utc_to_market_local(candidate, timezone_name).replace(tzinfo=None) == naive_local:
                return candidate
        return (naive_local - timedelta(hours=1)).replace(tzinfo=UTC)


def _copenhagen_offset(timestamp: datetime) -> timedelta:
    year = timestamp.year
    summer_start = datetime.combine(_last_sunday(year, 3), time(hour=1), tzinfo=UTC)
    summer_end = datetime.combine(_last_sunday(year, 10), time(hour=1), tzinfo=UTC)
    return timedelta(hours=2) if summer_start <= timestamp < summer_end else timedelta(hours=1)


def _last_sunday(year: int, month: int) -> date:
    if month == 12:
        current = date(year + 1, 1, 1) - timedelta(days=1)
    else:
        current = date(year, month + 1, 1) - timedelta(days=1)
    while current.weekday() != 6:
        current -= timedelta(days=1)
    return current
