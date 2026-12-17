import io
import json

import numpy as np
import pytest

from coin_counter import currency
from coin_counter.game import LEVELS, make_round, parse_amount, score_answer


def _fake_opener(payload):
    def opener(url, timeout=None):
        return io.BytesIO(json.dumps(payload).encode())
    return opener


def _failing_opener(url, timeout=None):
    raise OSError("no network")


API_OK = {"result": "success", "base_code": "EGP", "time_last_update_utc": "Thu, 17 Dec 2026 00:02:31 +0000",
          "rates": {"EGP": 1, "USD": 0.0185, "EUR": 0.0172}}


def test_live_rates_are_inverted_and_cached(tmp_path):
    cache = tmp_path / "rates.json"
    r = currency.get_rates(cache_path=cache, opener=_fake_opener(API_OK))
    assert r.source == "live"
    assert r.egp_per_unit["USD"] == pytest.approx(1 / 0.0185)
    assert r.convert(100, "usd") == pytest.approx(1.85)
    assert cache.exists()
    # Next call uses the fresh cache without touching the network.
    again = currency.get_rates(cache_path=cache, opener=_failing_opener)
    assert again.source == "cache"
    assert again.convert(100, "EUR") == pytest.approx(1.72)


def test_offline_fallback_when_network_fails(tmp_path):
    r = currency.get_rates(cache_path=tmp_path / "none.json", opener=_failing_opener)
    assert r.source == "offline"
    assert r.as_of == currency.FALLBACK_DATE
    assert r.convert(currency.FALLBACK_EGP_PER_UNIT["USD"], "USD") == pytest.approx(1.0)


def test_stale_cache_beats_builtin_rates(tmp_path):
    cache = tmp_path / "rates.json"
    cache.write_text(json.dumps({"saved_at": 0, "as_of": "old", "egp_per_unit": {"USD": 50.0, "EUR": 55.0}}))
    r = currency.get_rates(cache_path=cache, opener=_failing_opener)
    assert (r.source, r.egp_per_unit["USD"]) == ("cache", 50.0)


def test_bad_api_answer_falls_back(tmp_path):
    r = currency.get_rates(cache_path=tmp_path / "c.json", opener=_fake_opener({"result": "error"}))
    assert r.source == "offline"


def test_offline_flag_skips_network(tmp_path):
    r = currency.get_rates(offline=True, cache_path=tmp_path / "c.json", opener=_fake_opener(API_OK))
    assert r.source == "offline"


@pytest.mark.parametrize("text,value", [("7.5", 7.5), ("7,50", 7.5), ("7.50 EGP", 7.5), ("750 pt", 7.5),
                                        ("  3 ", 3.0), ("abc", None), ("", None)])
def test_parse_amount(text, value):
    assert parse_amount(text) == value


@pytest.mark.parametrize("seed", range(40))
def test_round_story_adds_up(seed):
    rng = np.random.default_rng(seed)
    on_table = round(float(rng.integers(1, 60)) * 0.05 + 0.1, 2)
    rnd = make_round(on_table, "medium", rng)
    assert rnd.paid_egp - rnd.price_egp == pytest.approx(rnd.owed_egp)
    assert rnd.price_egp >= 1.0
    assert rnd.short_changed_by in (0.0, 0.25, 0.5, 1.0)
    assert rnd.is_fair == (rnd.short_changed_by == 0)
    assert rnd.time_limit_s == LEVELS["medium"][2]


def test_scoring():
    rnd = make_round(4.35, "easy", np.random.default_rng(0), cheat_prob=0.0)
    assert rnd.is_fair
    fast = score_answer(rnd, 4.35, 0.0, True)
    assert fast["points"] == 200
    slow = score_answer(rnd, 4.35, rnd.time_limit_s, True)
    assert slow["points"] == 150
    assert score_answer(rnd, 4.35, 0.0, True, speed_bonus=False)["points"] == 150
    assert score_answer(rnd, 4.30, 1.0, True)["points"] == 50
    assert score_answer(rnd, 4.35, rnd.time_limit_s + 1, True)["points"] == 0
    assert score_answer(rnd, None, 1.0, None)["points"] == 0


def test_cheating_cashier_is_detected_by_the_fair_call():
    rnd = make_round(2.0, "hard", np.random.default_rng(1), cheat_prob=1.0)
    assert not rnd.is_fair and rnd.short_changed_by > 0
    assert score_answer(rnd, 2.0, 1.0, False)["fair_call_right"]
    assert not score_answer(rnd, 2.0, 1.0, True)["fair_call_right"]
