"""
Универсальная загрузка моделей поведенческой аутентификации.

Поддерживаются два бэкенда:
  - joblib (.joblib / .pkl) — sklearn-модели (RandomForestClassifier)
  - keras  (.keras / .h5)   — нейросети (CNN+RNN, например cba_cnn_rnn.keras)

Выбор модели — флагом ``backend`` или по имени/расширению файла:

    load_model("data/models/rf_model.joblib")   # auto → joblib
    load_model("data/models/cba_cnn_rnn.keras") # auto → keras
    load_model(backend="keras")                 # найти keras-модель в MODELS_DIR
    load_model(backend="joblib")                # найти joblib-модель в MODELS_DIR

Для keras-модели рядом с файлом автоматически ищутся вспомогательные файлы:
  - scaler.joblib / <имя_модели>_scaler.joblib — нормализатор признаков
  - feature_columns.json / metadata.json / <имя_модели>_features.json —
    порядок признаков, на которых обучалась модель

Если нормализатор не найден, признаки подаются как есть (с предупреждением
в лог): keras-модель обучалась на StandardScaler, поэтому для корректных
предсказаний scaler лучше сохранить рядом с моделью.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

JOBLIB_EXTENSIONS = (".joblib", ".pkl", ".pickle")
KERAS_EXTENSIONS = (".keras", ".h5", ".hdf5")
SUPPORTED_BACKENDS = ("auto", "joblib", "keras")

# Длина псевдо-последовательности из скрипта обучения (T = 12)
DEFAULT_SEQ_LEN = 12


@dataclass
class LoadedModel:
    """Результат загрузки модели любого поддерживаемого типа."""

    model: Any
    backend: str
    path: str
    feature_columns: List[str] = field(default_factory=list)
    scaler: Any = None
    seq_len: int = 0
    channels: int = 0
    n_features: int = 0

    @property
    def is_keras(self) -> bool:
        return self.backend == "keras"


# Определение типа модели


def normalize_backend(backend: Optional[str]) -> str:
    """Приводит название бэкенда к нижнему регистру и проверяет его."""
    value = (backend or "auto").strip().lower()
    if value not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Неизвестный тип модели: {backend!r}. "
            f"Допустимо: {', '.join(SUPPORTED_BACKENDS)}"
        )
    return value


def config_backend() -> str:
    """Тип модели по умолчанию из config.py (MODEL_BACKEND)."""
    try:
        from config import MODEL_BACKEND

        return normalize_backend(MODEL_BACKEND)
    except Exception:
        return "auto"


def detect_backend(path: str, backend: Optional[str] = "auto") -> str:
    """Определяет бэкенд модели по расширению файла (или явно заданному флагу)."""
    value = normalize_backend(backend)
    if value != "auto":
        return value

    ext = os.path.splitext(str(path))[1].lower()
    if ext in KERAS_EXTENSIONS:
        return "keras"
    if ext in JOBLIB_EXTENSIONS:
        return "joblib"

    raise ValueError(
        f"Не удалось определить тип модели по файлу {path!r}. "
        f"Укажите backend='joblib' или backend='keras'."
    )


def is_keras_model(model: Any) -> bool:
    """Проверяет, что объект является keras-моделью."""
    if model is None:
        return False
    if isinstance(model, LoadedModel):
        return model.backend == "keras"

    module = type(model).__module__ or ""
    if module.startswith(("keras", "tensorflow")):
        return True

    # Запасной вариант: у keras-модели есть input_shape/save, но нет classes_
    return (
        hasattr(model, "input_shape")
        and hasattr(model, "save")
        and not hasattr(model, "classes_")
    )


# Загрузка моделей


def load_joblib_model(path: str) -> Any:
    """Загружает sklearn-модель через joblib."""
    import joblib

    logger.info(f"Загрузка joblib-модели: {path}")
    return joblib.load(path)


def load_keras_model(path: str) -> Any:
    """
    Загружает keras-модель.

    TensorFlow импортируется лениво, чтобы joblib-модели работали
    даже без установленного tensorflow.
    """
    errors = []

    # 1) Пробуем tensorflow.keras (TF 2.x)
    try:
        from tensorflow import keras as tf_keras
    except ImportError as e:
        errors.append(e)
    else:
        try:
            logger.info(f"Загрузка keras-модели (tensorflow): {path}")
            return tf_keras.models.load_model(path, compile=False)
        except Exception as e:
            logger.debug(f"tensorflow.keras не смог загрузить модель: {e}")
            errors.append(e)

    # 2) Пробуем standalone keras (Keras 3)
    try:
        import keras
    except ImportError as e:
        errors.append(e)
    else:
        try:
            logger.info(f"Загрузка keras-модели (keras): {path}")
            return keras.models.load_model(path, compile=False)
        except Exception as e:
            logger.debug(f"keras не смог загрузить модель: {e}")
            errors.append(e)

    if errors and all(isinstance(e, ImportError) for e in errors):
        raise ImportError(
            "Для загрузки keras-модели нужен TensorFlow/Keras.\n"
            "Установите: pip install tensorflow\n"
            f"Файл модели: {path}"
        ) from errors[-1]

    raise RuntimeError(
        f"Не удалось загрузить keras-модель {path}: {errors[-1] if errors else 'неизвестная ошибка'}"
    ) from (errors[-1] if errors else None)


def get_keras_input_shape(model: Any) -> Optional[Tuple[Optional[int], ...]]:
    """Возвращает input_shape keras-модели в виде обычного кортежа."""
    shape = getattr(model, "input_shape", None)
    if shape is None:
        return None

    if isinstance(shape, list):
        if not shape:
            return None
        shape = shape[0]

    if hasattr(shape, "as_list"):
        shape = shape.as_list()

    try:
        return tuple(None if d is None else int(d) for d in shape)
    except (TypeError, ValueError):
        return None


def infer_keras_geometry(
    input_shape: Optional[Tuple[Optional[int], ...]],
) -> Tuple[int, int]:
    """
    По input_shape модели возвращает (seq_len, channels).

    Для табличного входа (None, F) seq_len = 0, channels = F.
    Для последовательности (None, T, C) seq_len = T, channels = C.
    """
    if not input_shape or len(input_shape) < 2:
        return 0, 0

    if len(input_shape) == 2:
        return 0, int(input_shape[1] or 0)

    return int(input_shape[-2] or 0), int(input_shape[-1] or 0)


# Поиск вспомогательных файлов и модели в папке


def _default_models_dir() -> str:
    try:
        from config import MODELS_DIR

        return MODELS_DIR
    except Exception:
        return os.path.join("data", "models")


def _first_existing(directory: str, names: List[str]) -> Optional[str]:
    for name in names:
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            return path
    return None


def resolve_model_path(
    backend: Optional[str] = "auto",
    models_dir: Optional[str] = None,
) -> str:
    """
    Находит путь к модели в папке моделей.

    "auto" сначала уважает MODEL_PATH из config.py, затем ищет известные имена.

    Args:
        backend: "auto" | "joblib" | "keras"
        models_dir: папка с моделями (по умолчанию MODELS_DIR из config)

    Returns:
        Путь к файлу модели.

    Raises:
        FileNotFoundError: если подходящая модель не найдена.
    """
    value = normalize_backend(backend)
    directory = models_dir or _default_models_dir()

    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Папка с моделями не найдена: {directory}")

    # Явно выбранная модель в config.py (имеет смысл только для auto)
    if value == "auto":
        try:
            from config import MODEL_PATH

            if MODEL_PATH and os.path.isfile(MODEL_PATH):
                return MODEL_PATH
        except Exception:
            pass

    files = sorted(os.listdir(directory))

    if value == "joblib":
        found = _first_existing(
            directory,
            ["rf_model.joblib", "model.joblib", "random_forest.joblib"],
        )
        if found:
            return found
        extensions = JOBLIB_EXTENSIONS
    elif value == "keras":
        found = _first_existing(
            directory,
            ["cba_cnn_rnn.keras", "model.keras", "cba_cnn_rnn.h5"],
        )
        if found:
            return found
        extensions = KERAS_EXTENSIONS
    else:  # auto
        found = _first_existing(
            directory,
            ["rf_model.joblib", "cba_cnn_rnn.keras", "model.joblib", "model.keras"],
        )
        if found:
            return found
        extensions = JOBLIB_EXTENSIONS + KERAS_EXTENSIONS

    for name in files:
        if name.lower().endswith(extensions):
            return os.path.join(directory, name)

    raise FileNotFoundError(
        f"В папке {directory} нет модели типа {value!r}. "
        f"Доступные файлы: {', '.join(files) or '—'}"
    )


def _read_json(path: str) -> Optional[Dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError) as e:
        logger.warning(f"Не удалось прочитать {path}: {e}")
        return None


def read_feature_columns(
    directory: str,
    model_path: Optional[str] = None,
) -> Tuple[List[str], Optional[str]]:
    """
    Ищет порядок признаков в JSON-файлах рядом с моделью.

    Returns:
        (список признаков, путь к найденному файлу или None)
    """
    stem = ""
    if model_path:
        stem = os.path.splitext(os.path.basename(model_path))[0]

    candidates = []
    if stem:
        candidates += [f"{stem}_features.json", f"{stem}_metadata.json"]
    candidates += ["feature_columns.json", "metadata.json"]

    for name in candidates:
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        data = _read_json(path)
        if not data:
            continue
        columns = data.get("feature_columns")
        if isinstance(columns, list) and columns:
            return [str(c) for c in columns], path

    return [], None


def read_scaler(path: str) -> Any:
    """Загружает нормализатор из joblib-файла."""
    import joblib

    data = joblib.load(path)
    if isinstance(data, dict) and "scaler" in data:
        return data["scaler"]
    return data


def find_scaler_path(directory: str, model_path: Optional[str] = None) -> Optional[str]:
    """Ищет файл нормализатора рядом с keras-моделью."""
    stem = ""
    if model_path:
        stem = os.path.splitext(os.path.basename(model_path))[0]

    candidates = []
    if stem:
        candidates += [f"{stem}_scaler.joblib", f"{stem}_normalizer.joblib"]
    candidates += ["scaler.joblib", "standard_scaler.joblib"]

    return _first_existing(directory, candidates)


def default_feature_columns() -> List[str]:
    """Порядок признаков по умолчанию — из FeaturePipeline."""
    try:
        from features.feature_pipeline import FeaturePipeline

        return list(FeaturePipeline().feature_names)
    except Exception as e:  # pragma: no cover - защита от циклических импортов
        logger.debug(f"Не удалось получить признаки из FeaturePipeline: {e}")
        return []


# Основная функция


def load_model(
    path: Optional[str] = None,
    backend: Optional[str] = "auto",
    models_dir: Optional[str] = None,
    feature_columns: Optional[List[str]] = None,
    scaler: Any = None,
    scaler_path: Optional[str] = None,
    seq_len: Optional[int] = None,
) -> LoadedModel:
    """
    Загружает модель joblib или keras и сопутствующие данные.

    Args:
        path: путь к файлу модели. Если None — ищется в models_dir по backend.
        backend: "auto" (по расширению), "joblib" или "keras".
        models_dir: папка для поиска модели, если path не задан.
        feature_columns: явный порядок признаков (иначе ищется в JSON рядом).
        scaler: готовый нормализатор (StandardScaler / FeatureNormalizer / dict).
        scaler_path: путь к joblib-файлу нормализатора.
        seq_len: длина последовательности для keras (по умолчанию из модели
                 или DEFAULT_SEQ_LEN).

    Returns:
        LoadedModel с полями model, backend, feature_columns, scaler, seq_len,
        channels, n_features.
    """
    value = normalize_backend(backend)

    # Если файл не задан явно — берём тип модели из config.py (MODEL_BACKEND)
    if path is None:
        if value == "auto":
            value = config_backend()
        path = resolve_model_path(value, models_dir)

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Файл модели не найден: {path}")

    backend = detect_backend(path, value)
    directory = os.path.dirname(os.path.abspath(path))

    columns = [str(c) for c in feature_columns] if feature_columns else []

    if backend == "joblib":
        model = load_joblib_model(path)

        scaler_obj = scaler
        if scaler_obj is None and scaler_path:
            scaler_obj = read_scaler(scaler_path)

        n_features = int(getattr(model, "n_features_in_", 0) or 0)

        if not columns:
            columns, found = read_feature_columns(directory, path)
            if found:
                logger.info(f"Порядок признаков загружен из {found}")
        if not columns:
            defaults = default_feature_columns()
            if n_features and len(defaults) == n_features:
                columns = defaults
                logger.info("Порядок признаков взят из FeaturePipeline")

        return LoadedModel(
            model=model,
            backend="joblib",
            path=path,
            feature_columns=columns,
            scaler=scaler_obj,
            seq_len=0,
            channels=0,
            n_features=n_features or len(columns),
        )

    # ── keras ──
    model = load_keras_model(path)
    model_seq_len, channels = infer_keras_geometry(get_keras_input_shape(model))

    if seq_len:
        model_seq_len = int(seq_len)
    elif model_seq_len <= 0 and channels <= 0:
        model_seq_len = DEFAULT_SEQ_LEN

    scaler_obj = scaler
    if scaler_obj is None and scaler_path:
        scaler_obj = read_scaler(scaler_path)
    if scaler_obj is None:
        auto_scaler = find_scaler_path(directory, path)
        if auto_scaler:
            scaler_obj = read_scaler(auto_scaler)
            logger.info(f"Нормализатор для keras-модели загружен из {auto_scaler}")
        else:
            logger.warning(
                "Для keras-модели не найден нормализатор (scaler.joblib). "
                "Признаки будут подаваться без нормализации — сохраните "
                "StandardScaler рядом с моделью."
            )

    if not columns:
        columns, found = read_feature_columns(directory, path)
        if found:
            logger.info(f"Порядок признаков загружен из {found}")
    if not columns:
        defaults = default_feature_columns()
        capacity = model_seq_len * channels if model_seq_len > 0 and channels > 0 else 0
        if defaults and (not capacity or len(defaults) <= capacity):
            columns = defaults
            logger.info("Порядок признаков взят из FeaturePipeline")
        elif defaults:
            logger.warning(
                f"Keras-модель ожидает не более {capacity} признаков, "
                f"а FeaturePipeline даёт {len(defaults)}. Положите "
                "feature_columns.json рядом с моделью."
            )

    n_features = len(columns)
    if not n_features and model_seq_len and channels:
        n_features = model_seq_len * channels

    return LoadedModel(
        model=model,
        backend="keras",
        path=path,
        feature_columns=columns,
        scaler=scaler_obj,
        seq_len=model_seq_len,
        channels=channels,
        n_features=n_features,
    )
