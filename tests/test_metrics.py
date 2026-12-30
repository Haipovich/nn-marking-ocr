"""Тесты метрик Exact Match, Pair EM и CER."""

from __future__ import annotations

import pytest

from marking_ocr.models.metrics import (
    EvalRecord,
    compute_cer,
    evaluate_predictions,
    levenshtein_distance,
)


def test_levenshtein_and_cer() -> None:
    assert levenshtein_distance("B303529", "B303529") == 0
    assert levenshtein_distance("B303529", "B308529") == 1
    assert compute_cer("В303529", "В303529") == 0.0
    assert compute_cer("", "abc") == 1.0
    assert compute_cer("1234", "1235") == pytest.approx(0.25)


def test_evaluate_predictions_overall_and_by_prefix() -> None:
    records = [
        EvalRecord(
            "1.jpg", "В", "ММК", "В303529", "191201002", "B303529", "19120-1002", 90, "m", 0.9, 1.0
        ),
        EvalRecord("2.jpg", "Z", "Уральская Сталь", "Z33527", "7", "Z33528", "", 90, "m", 0.5, 2.0),
    ]
    res = evaluate_predictions(records)
    ov = res["overall"]
    assert ov["n"] == 2
    assert ov["exact_match_heat"] == 0.5
    assert ov["exact_match_sheet"] == 0.5
    assert ov["pair_exact_match"] == 0.5
    assert ov["non_empty_rate"] == 0.5
    assert res["by_prefix"]["В"]["pair_exact_match"] == 1.0
    assert res["by_prefix"]["Z"]["pair_exact_match"] == 0.0
