import json

import pytest

from class_quality.llm import BudgetExceeded, Spend, _extract_json

PRICE = (0.30, 2.50)  # USD per million tokens


def test_spend_refuses_call_that_could_cross_budget():
    s = Spend(budget=0.04, ledger=None)
    s.check(est_in=10_000, max_out=8_000, price=PRICE)
    s.add(10_000, 8_000, PRICE)
    with pytest.raises(BudgetExceeded):
        s.check(est_in=10_000, max_out=8_000, price=PRICE)


def test_spend_ledger_shared_between_instances(tmp_path):
    ledger = tmp_path / "spend.json"
    Spend(budget=1.0, ledger=str(ledger)).add(1_000_000, 0, PRICE)
    again = Spend(budget=1.0, ledger=str(ledger))
    assert again.usd == pytest.approx(0.30)
    assert json.loads(ledger.read_text())["calls"] == 1


def test_no_budget_means_no_limit():
    Spend(budget=None, ledger=None).check(10**9, 10**9, PRICE)


def test_extract_json_tolerates_fences():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_judgement_trims_extra_bullets_instead_of_failing():
    from class_quality.judge import Judgement

    dim = {"score": 3, "evidence": [{"timestamp": "01:00", "observation": "x"}] * 6, "rationale": "r"}
    ids = ["rapport", "engagement", "energy", "flow", "closing", "setup"]
    j = Judgement.model_validate({
        "session_type": "group class", "dimensions": [dim | {"id": i} for i in ids],
        "strengths": ["s"] * 5, "improvements": ["i"] * 5, "holistic_grade": "Good", "confidence": "medium",
        "caveats": [],
    })
    assert len(j.improvements) == 4 and len(j.dimensions[0].evidence) == 4
