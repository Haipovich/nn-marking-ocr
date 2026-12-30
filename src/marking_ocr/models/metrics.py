"""Метрики качества распознавания маркировки: Exact Match, Pair EM и CER."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from marking_ocr.config import OCRThresholds
from marking_ocr.models.parser import canonicalize_heat, canonicalize_sheet


def levenshtein_distance(ref: str, hyp: str) -> int:
    """Классическое расстояние Левенштейна между двумя строками."""
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)

    prev = list(range(len(hyp) + 1))
    for i, r_ch in enumerate(ref, start=1):
        curr = [i] + [0] * len(hyp)
        for j, h_ch in enumerate(hyp, start=1):
            cost = 0 if r_ch == h_ch else 1
            curr[j] = min(
                curr[j - 1] + 1,  # insertion
                prev[j] + 1,  # deletion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def compute_cer(ref: str, hyp: str) -> float:
    """Посимвольная ошибка (Character Error Rate), ограниченная сверху 1.0."""
    if not ref and not hyp:
        return 0.0
    if not ref:
        return 1.0
    dist = levenshtein_distance(ref, hyp)
    return min(1.0, dist / len(ref))


@dataclass(frozen=True)
class EvalRecord:
    """Результат распознавания одного тестового изображения."""

    filename: str
    prefix: str
    supplier: str
    gt_heat: str
    gt_sheet: str
    pred_heat: str
    pred_sheet: str
    angle: int
    variant: str
    confidence: float
    elapsed_sec: float


def _aggregate_group(records: list[EvalRecord], thresholds: OCRThresholds) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    heat_matches = 0
    sheet_matches = 0
    pair_matches = 0
    non_empty = 0
    cer_heats: list[float] = []
    cer_sheets: list[float] = []
    times: list[float] = []

    for r in records:
        gh = canonicalize_heat(r.gt_heat)
        ph = canonicalize_heat(r.pred_heat)
        gs = canonicalize_sheet(r.gt_sheet)
        ps = canonicalize_sheet(r.pred_sheet)

        h_ok = bool(gh) and gh == ph
        s_ok = bool(gs) and gs == ps
        if h_ok:
            heat_matches += 1
        if s_ok:
            sheet_matches += 1
        if h_ok and s_ok:
            pair_matches += 1
        if ph and ps:
            non_empty += 1

        cer_heats.append(compute_cer(gh, ph))
        cer_sheets.append(compute_cer(gs, ps))
        times.append(r.elapsed_sec)

    em_heat = heat_matches / n
    em_sheet = sheet_matches / n
    em_pair = pair_matches / n
    cer_h = sum(cer_heats) / n
    cer_s = sum(cer_sheets) / n
    cer_avg = 0.5 * (cer_h + cer_s)
    ne_rate = non_empty / n
    avg_sec = sum(times) / n

    return {
        "n": n,
        "exact_match_heat": round(em_heat, 4),
        "exact_match_sheet": round(em_sheet, 4),
        "pair_exact_match": round(em_pair, 4),
        "cer_heat": round(cer_h, 4),
        "cer_sheet": round(cer_s, 4),
        "cer_avg": round(cer_avg, 4),
        "non_empty_rate": round(ne_rate, 4),
        "avg_sec_per_image": round(avg_sec, 3),
        "passes": {
            "exact_match_heat": em_heat >= thresholds.exact_match_heat,
            "exact_match_sheet": em_sheet >= thresholds.exact_match_sheet,
            "pair_exact_match": em_pair >= thresholds.pair_exact_match,
            "cer_max": cer_avg <= thresholds.cer_max,
            "non_empty_rate": ne_rate >= thresholds.non_empty_rate,
        },
    }


def evaluate_predictions(
    records: list[EvalRecord],
    thresholds: OCRThresholds | None = None,
) -> dict[str, Any]:
    """Считает сводные метрики и разбивку по группам/поставщикам (В, Z, V)."""
    cfg = thresholds or OCRThresholds()
    by_prefix: dict[str, list[EvalRecord]] = defaultdict(list)
    for rec in records:
        by_prefix[rec.prefix].append(rec)

    return {
        "overall": _aggregate_group(records, cfg),
        "by_prefix": {p: _aggregate_group(by_prefix[p], cfg) for p in sorted(by_prefix.keys())},
    }
