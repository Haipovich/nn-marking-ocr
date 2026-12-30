"""Веб-интерфейс MVP на Streamlit для автоматического считывания маркировки листов."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from marking_ocr.config import ProjectConfig
from marking_ocr.data.dataset import parse_filename_ground_truth
from marking_ocr.models.base import ImageArray, OCREngine
from marking_ocr.models.parser import canonicalize_heat, canonicalize_sheet
from marking_ocr.pipeline.inference import (
    output_to_csv_bytes,
    output_to_json_bytes,
    recognize_image,
)


@st.cache_resource(show_spinner="Загрузка OCR-модели...")
def _load_engine(engine_label: str) -> OCREngine:
    if engine_label.startswith("RapidOCR"):
        from marking_ocr.models.rapid_engine import RapidOCREngine

        return RapidOCREngine()
    from marking_ocr.models.easy_engine import EasyOCREngine

    return EasyOCREngine(langs=["ru", "en"], gpu=False)


def _decode_bytes(data: bytes) -> ImageArray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Не удалось декодировать изображение")
    return np.asarray(img, dtype=np.uint8)


def _build_metrics_table(report: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cfg_name, data in report["configs"].items():
        ov = data["overall"]
        rows.append(
            {
                "Конфигурация": cfg_name,
                "Срез": "Все",
                "N": ov["n"],
                "EM Плавка %": round(ov["exact_match_heat"] * 100, 1),
                "EM Лист %": round(ov["exact_match_sheet"] * 100, 1),
                "Pair EM %": round(ov["pair_exact_match"] * 100, 1),
                "CER %": round(ov["cer_avg"] * 100, 1),
                "Непустые %": round(ov["non_empty_rate"] * 100, 1),
                "сек/фото": ov["avg_sec_per_image"],
            }
        )
        for prefix, g in data["by_prefix"].items():
            rows.append(
                {
                    "Конфигурация": cfg_name,
                    "Срез": f"Группа {prefix}",
                    "N": g["n"],
                    "EM Плавка %": round(g["exact_match_heat"] * 100, 1),
                    "EM Лист %": round(g["exact_match_sheet"] * 100, 1),
                    "Pair EM %": round(g["pair_exact_match"] * 100, 1),
                    "CER %": round(g["cer_avg"] * 100, 1),
                    "Непустые %": round(g["non_empty_rate"] * 100, 1),
                    "сек/фото": g["avg_sec_per_image"],
                }
            )
    out_df: pd.DataFrame = pd.DataFrame(rows)
    return out_df


def main() -> None:
    st.set_page_config(
        page_title="OCR маркировки листов — MVP",
        page_icon="🔎",
        layout="wide",
    )
    st.title("Автоматическое считывание маркировки продукции (OCR)")
    st.caption("MVP по курсу «Математические основы ИНС» · Хисматов Егор (ИПО-3)")

    cfg = ProjectConfig()
    tab_infer, tab_eval = st.tabs(["Распознавание фото", "Результаты оценки на тесте"])

    with st.sidebar:
        st.header("Настройки OCR")
        engine_label = (
            st.selectbox(
                "OCR-движок",
                ["RapidOCR (PP-OCRv6 ONNX)", "EasyOCR (CRAFT + CRNN)"],
                index=0,
            )
            or "RapidOCR (PP-OCRv6 ONNX)"
        )
        multi_angle = st.checkbox("Мульти-поворот (90° / 270° / 0°)", value=True)
        preprocess = st.checkbox("Предобработка (маска + CLAHE + точки)", value=True)

        source_mode = (
            st.radio("Источник изображения", ["Тестовый пример", "Загрузить файл"])
            or "Тестовый пример"
        )

    with tab_infer:
        img_bgr: ImageArray | None = None
        filename = ""
        gt_heat = ""
        gt_sheet = ""

        if source_mode == "Тестовый пример":
            sample_paths = sorted(cfg.samples_dir.glob("*.jpg"))
            if not sample_paths:
                st.warning("Тестовые примеры в artifacts/samples/ не найдены. Загрузите файл.")
            else:
                names = [p.name for p in sample_paths]
                picked = st.selectbox("Выберите тестовое фото", names, index=0) or names[0]
                chosen_path = cfg.samples_dir / str(picked)
                filename = chosen_path.name
                buf = np.fromfile(str(chosen_path), dtype=np.uint8)
                decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if decoded is not None:
                    img_bgr = np.asarray(decoded, dtype=np.uint8)
                try:
                    sample = parse_filename_ground_truth(chosen_path)
                    gt_heat, gt_sheet = sample.heat_no, sample.sheet_no
                    st.info(
                        f"Эталон из имени файла — Поставщик: **{sample.supplier}**, "
                        f"Плавка: **{gt_heat}**, Лист: **{gt_sheet}**"
                    )
                except ValueError:
                    pass
        else:
            uploaded = st.file_uploader("Загрузите фото листа", type=["jpg", "jpeg", "png"])
            if uploaded is not None:
                filename = uploaded.name
                img_bgr = _decode_bytes(uploaded.getvalue())

        if img_bgr is not None:
            col_orig, col_res = st.columns(2)
            col_orig.image(
                cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
                caption="Исходное изображение",
                use_container_width=True,
            )

            if st.button("Распознать маркировку", type="primary"):
                engine = _load_engine(str(engine_label))
                with st.spinner("Выполняется детекция и распознавание..."):
                    out = recognize_image(
                        img_bgr,
                        engine,
                        multi_angle=multi_angle,
                        preprocess=preprocess,
                        cfg=cfg.preprocess,
                    )
                st.session_state["last_ocr_out"] = out
                st.session_state["last_ocr_file"] = filename
                st.session_state["last_gt"] = (gt_heat, gt_sheet)

            if (
                "last_ocr_out" in st.session_state
                and st.session_state.get("last_ocr_file") == filename
            ):
                out = st.session_state["last_ocr_out"]
                col_res.image(
                    cv2.cvtColor(out.overlay_image_bgr, cv2.COLOR_BGR2RGB),
                    caption=(
                        f"Результат ({out.result.variant}, поворот {out.result.angle}°, "
                        f"{out.result.elapsed_sec:.2f} с)"
                    ),
                    use_container_width=True,
                )

                st.subheader("Извлечённые реквизиты")
                p = out.parsed
                gt_h, gt_s = st.session_state.get("last_gt", ("", ""))
                heat_ok = canonicalize_heat(p.heat_no) == canonicalize_heat(gt_h)
                sheet_ok = canonicalize_sheet(p.sheet_no) == canonicalize_sheet(gt_s)
                fields_rows = [
                    {"Поле": "Поставщик (шаблон)", "Распознано": p.supplier, "Эталон": "—"},
                    {
                        "Поле": "Номер плавки",
                        "Распознано": p.heat_no or "—",
                        "Эталон": f"{gt_h} ({'✅' if heat_ok else '❌'})" if gt_h else "—",
                    },
                    {
                        "Поле": "Номер листа",
                        "Распознано": p.sheet_no or "—",
                        "Эталон": f"{gt_s} ({'✅' if sheet_ok else '❌'})" if gt_s else "—",
                    },
                    {
                        "Поле": "Марка стали / класс",
                        "Распознано": p.steel_grade or "—",
                        "Эталон": "—",
                    },
                    {"Поле": "Габариты", "Распознано": p.dimensions or "—", "Эталон": "—"},
                    {
                        "Поле": "Средняя уверенность (conf)",
                        "Распознано": f"{p.mean_confidence:.3f}",
                        "Эталон": "—",
                    },
                ]
                st.dataframe(pd.DataFrame(fields_rows), use_container_width=True, hide_index=True)

                with st.expander("Сырой вывод OCR (текстовые фрагменты)"):
                    st.code(out.result.raw_text or "(пусто)")

                dl1, dl2 = st.columns(2)
                stem = Path(filename).stem or "result"
                dl1.download_button(
                    "Скачать результат (JSON)",
                    data=output_to_json_bytes(out, filename=filename),
                    file_name=f"{stem}.json",
                    mime="application/json",
                )
                dl2.download_button(
                    "Скачать результат (CSV)",
                    data=output_to_csv_bytes(out, filename=filename),
                    file_name=f"{stem}.csv",
                    mime="text/csv",
                )

    with tab_eval:
        st.subheader("Сводка бенчмарка на отложенной тестовой выборке")
        if not cfg.metrics_report_path.exists():
            st.warning("Отчёт оценки не найден. Запустите: python -m marking_ocr.pipeline.evaluate")
        else:
            report = json.loads(cfg.metrics_report_path.read_text(encoding="utf-8"))
            st.dataframe(
                _build_metrics_table(report),
                use_container_width=True,
                hide_index=True,
            )
            th = report["thresholds"]
            st.info(
                f"Пороги ТЗ (зафиксированы до экспериментов): "
                f"Exact Match плавка ≥ {th['exact_match_heat'] * 100:.0f}%, "
                f"лист ≥ {th['exact_match_sheet'] * 100:.0f}%, "
                f"Pair EM ≥ {th['pair_exact_match'] * 100:.0f}%, "
                f"CER ≤ {th['cer_max'] * 100:.0f}%."
            )


if __name__ == "__main__":
    main()
