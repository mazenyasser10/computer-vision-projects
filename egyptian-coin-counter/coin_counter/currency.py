"""Convert an EGP total to other currencies.

Rates come from three places, tried in this order:

1. A live request to the free ExchangeRate-API endpoint (no key needed).
2. The last live rates saved on disk (``~/.cache/egyptian-coin-counter/rates.json``).
3. Rates built into this file, so the converter also works fully offline.

Every result says which of the three it used and how old the rates are.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

LIVE_URL = "https://open.er-api.com/v6/latest/EGP"

# EGP per 1 unit of each currency, from exchange-rates.org on 2026-12-17.
FALLBACK_EGP_PER_UNIT = {"USD": 54.28, "EUR": 57.95}
FALLBACK_DATE = "2026-12-17"

DEFAULT_CACHE = Path(os.environ.get("COIN_COUNTER_CACHE", Path.home() / ".cache" / "egyptian-coin-counter")) / "rates.json"
CACHE_MAX_AGE_S = 24 * 3600

SYMBOLS = {"USD": "$", "EUR": "€", "EGP": "E£"}


@dataclass(frozen=True)
class Rates:
    egp_per_unit: dict[str, float]  # e.g. {"USD": 54.28}: 1 USD costs 54.28 EGP
    source: str  # "live", "cache" or "offline"
    as_of: str  # date or timestamp of the rates

    def convert(self, amount_egp: float, currency: str) -> float:
        return amount_egp / self.egp_per_unit[currency.upper()]

    def convert_all(self, amount_egp: float, currencies=("USD", "EUR")) -> dict[str, float]:
        return {c.upper(): round(self.convert(amount_egp, c), 4) for c in currencies}


def _parse_api(payload: dict, currencies) -> dict[str, float]:
    """The API gives units of each currency per 1 EGP; invert to EGP per unit."""
    if payload.get("result") != "success" or payload.get("base_code") != "EGP":
        raise ValueError("unexpected response")
    out = {}
    for c in currencies:
        per_egp = float(payload["rates"][c])
        if per_egp <= 0:
            raise ValueError(f"bad rate for {c}")
        out[c] = 1.0 / per_egp
    return out


def fetch_live(currencies=("USD", "EUR"), timeout: float = 4.0, opener=urllib.request.urlopen) -> Rates:
    with opener(LIVE_URL, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    rates = _parse_api(payload, [c.upper() for c in currencies])
    as_of = payload.get("time_last_update_utc", time.strftime("%Y-%m-%d"))
    return Rates(rates, "live", as_of)


def _read_cache(path: Path, currencies, max_age_s: float | None) -> Rates | None:
    try:
        data = json.loads(path.read_text())
        if max_age_s is not None and time.time() - data["saved_at"] > max_age_s:
            return None
        rates = {c: float(data["egp_per_unit"][c]) for c in currencies}
        return Rates(rates, "cache", data["as_of"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_cache(path: Path, rates: Rates) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"saved_at": time.time(), "as_of": rates.as_of,
                                    "egp_per_unit": rates.egp_per_unit}, indent=2))
    except OSError:
        pass  # a read-only home folder should not stop the conversion


def get_rates(currencies=("USD", "EUR"), offline: bool = False, cache_path: Path = DEFAULT_CACHE,
              opener=urllib.request.urlopen) -> Rates:
    """Best available rates: fresh cache, then live, then any cache, then built-in."""
    currencies = [c.upper() for c in currencies]
    if not offline:
        fresh = _read_cache(cache_path, currencies, CACHE_MAX_AGE_S)
        if fresh is not None:
            return fresh
        try:
            live = fetch_live(currencies, opener=opener)
            _write_cache(cache_path, live)
            return live
        except Exception:  # no network, blocked host, API change: fall through
            pass
        stale = _read_cache(cache_path, currencies, None)
        if stale is not None:
            return stale
    missing = [c for c in currencies if c not in FALLBACK_EGP_PER_UNIT]
    if missing:
        raise KeyError(f"no offline rate for {', '.join(missing)}")
    return Rates({c: FALLBACK_EGP_PER_UNIT[c] for c in currencies}, "offline", FALLBACK_DATE)


def format_money(amount: float, currency: str) -> str:
    currency = currency.upper()
    return f"{SYMBOLS.get(currency, '')}{amount:,.2f} {currency}"
