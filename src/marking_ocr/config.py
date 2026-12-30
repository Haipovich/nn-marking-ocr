"""Типизированная конфигурация проекта распознавания маркировки (OCR)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field


class OCRThresholds(BaseModel):
    """Целевые пороги качества, зафиксированные в ТЗ до экспериментов."""

    exact_match_heat: float = 0.80
    exact_match_sheet: float = 0.80
    pair_exact_match: float = 0.75
    cer_max: float = 0.10
    non_empty_rate: float = 0.90


class PreprocessConfig(BaseModel):
    """Параметры предобработки промышленных фотографий."""

    overlay_height: int = Field(default=85, ge=0)
    overlay_width: int = Field(default=190, ge=0)
    clahe_clip_limit: float = Field(default=2.5, gt=0.0)
    clahe_grid_size: int = Field(default=8, ge=2)
    dot_morph_kernel: int = Field(default=3, ge=1)
    candidate_angles: tuple[int, ...] = (90, 270, 0)


class ProjectConfig(BaseModel):
    """Корневая конфигурация путей и параметров пайплайна."""

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    thresholds: OCRThresholds = Field(default_factory=OCRThresholds)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    val_ratio: float = Field(default=0.10, gt=0.0, lt=0.5)
    test_ratio: float = Field(default=0.20, gt=0.0, lt=0.5)
    random_seed: int = 42

    @property
    def raw_data_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def samples_dir(self) -> Path:
        return self.artifacts_dir / "samples"

    @property
    def eval_results_path(self) -> Path:
        return self.artifacts_dir / "eval_results.parquet"

    @property
    def metrics_report_path(self) -> Path:
        return self.artifacts_dir / "metrics_report.json"
