# Руководство по развертыванию и эксплуатации

**Проект:** Создание системы автоматического считывания маркировки продукции (буквенные и цифровые изображения)
**Версия документа:** v1.0
**Дата:** 30.12.2026
**Исполнитель:** Хисматов Егор, группа ИПО-3

---

## 1. Системные требования

| Компонент | Минимальные требования | Рекомендуемые |
|---|---|---|
| ОС | Windows 10/11 (x64) или Linux (Ubuntu 22.04+) | Windows 11 x64 |
| Python | 3.10 – 3.13 | 3.11 – 3.13 |
| Процессор | 4 ядра x86_64 | 8+ ядер |
| Оперативная память | 8 ГБ | 16 ГБ |
| Свободное место на диске | 2,5 ГБ (код + `.venv` + модели OCR) | 4 ГБ (с полным датасетом 2 906 JPG) |
| GPU | Не требуется (`RapidOCR` работает на CPU ONNX) | NVIDIA CUDA (ускоряет `EasyOCR`) |
| Сеть | Доступ к PyPI при установке и к GitHub/Mirror при первом запуске `EasyOCR` | `RapidOCR` использует встроенные ONNX-веса офлайн |

---

## 2. Структура проекта

```text
nn-marking-ocr/
├── .github/workflows/ci.yml              # CI (ruff, mypy, pytest)
├── .pre-commit-config.yaml               # Локальные pre-commit хуки
├── pyproject.toml                        # Зависимости, ruff, mypy, pytest
├── requirements.txt                      # Плоский список зависимостей
├── docs/                                 # ТЗ, отчёт, инструкция, руководство
├── data/raw/                             # 2 906 JPG-изображений (не в git)
├── artifacts/
│   ├── samples/                          # 12 тестовых фото (4 В, 4 Z, 4 V) для демо
│   ├── eval_results.parquet              # Построчные результаты бенчмарка
│   └── metrics_report.json               # Сводные метрики и версии библиотек
├── src/marking_ocr/                      # Исходный код пакета
└── tests/                                # Автономные юнит-тесты (с моком OCR)
```

---

## 3. Пошаговое развертывание (первый запуск ≤ 30 минут)

### Шаг 1. Подготовка виртуального окружения (Windows PowerShell)
```powershell
cd C:\Users\hisma\Documents\nn-marking-ocr
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### Шаг 2. Запуск веб-интерфейса Streamlit
```powershell
.\.venv\Scripts\streamlit.exe run src\marking_ocr\app\streamlit_app.py --server.port 8502
```
Откройте `http://localhost:8502`. В папке `artifacts/samples/` уже лежат 12 тестовых снимков — демонстрация работает сразу, даже без 650 МБ сырого датасета `data/raw/`.

### Шаг 3. Повторный запуск бенчмарка на отложенном тесте
1. Поместите все 2 906 JPG-файлов в `data/raw/`.
2. Выполните:
```powershell
.\.venv\Scripts\python.exe -u -m marking_ocr.pipeline.evaluate
```
3. Скрипт выполнит стратифицированное разбиение (`Train=2035 / Val=290 / Test=581`), обновит `artifacts/samples/`, прогонит `RapidOCR baseline`, `RapidOCR enhanced` (`N=120`) и `EasyOCR enhanced` (`N=24`), и сохранит `artifacts/metrics_report.json` и `artifacts/eval_results.parquet` (~7–8 мин на CPU).

---

## 4. Проверка работоспособности и контроль качества

Юнит-тесты используют заглушку `OCREngine` и выполняются за ~1,5 с полностью офлайн:
```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe src
.\.venv\Scripts\pytest.exe --cov=marking_ocr --cov-report=term-missing
.\.venv\Scripts\pre-commit.exe install
```

---

## 5. Эксплуатация и устранение неисправностей (Troubleshooting)

| Проблема | Диагностика | Решение |
|---|---|---|
| Ошибка скачивания весов с `modelscope.cn` | При попытке сменить `ocr_version`/`lang_type` в `RapidOCR` без доступа к зеркалу | Использовать конфигурацию по умолчанию (`RapidOCREngine()`), работающую на встроенных локальных ONNX-весах |
| OpenCV не открывает файл с русским именем на Windows | `cv2.imread()` не поддерживает UTF-8 пути в Windows | В проекте используется `_read_image_unicode()` (`np.fromfile` + `cv2.imdecode`) |
| Долгая обработка в режиме `EasyOCR` | `CRAFT + CRNN` на CPU занимает ~7 с/фото | Для оперативной работы использовать `RapidOCR (PP-OCRv6 ONNX)` (~1,9 с/фото) |
| Порт `8502` занят | Ошибка запуска `Streamlit` | Передать другой порт: `--server.port 8512` |
| Временный сбой сети при `pip install` | `NameResolutionError` / `ReadTimeoutError` | Повторить с `--default-timeout=60 --retries 5` |

---

## 6. Резервное копирование и ограничения эксплуатации

- **Резервное копирование:** сохранять `artifacts/metrics_report.json` и `artifacts/samples/` (веса `RapidOCR` входят в пакет, веса `EasyOCR` кэшируются в `~/.EasyOCR/`).
- **Ограничения MVP:** не поддерживается потоковый захват RTSP-видео с камер конвейера, интеграция с MES/ERP, хранение истории в БД и дообучение весов из интерфейса.
