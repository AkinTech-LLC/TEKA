"""
Предиктор — вычисляет anomaly score для текущего поведения.

Поддерживаются две модели:
  - joblib (sklearn, RandomForestClassifier) — predict_proba по вектору признаков
  - keras  (CNN+RNN, cba_cnn_rnn.keras)     — predict по псевдо-последовательности

Для keras-модели признаки нормализуются сохранённым нормализатором (если он
передан) и укладываются в последовательность (T, C), как при обучении.

anomaly_score:
  0.0 = полное совпадение с профилем (100% свой)
  1.0 = полное несоответствие (100% чужой)
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from .loader import is_keras_model, load_model

logger = logging.getLogger(__name__)


class Predictor:
    """Предсказание аномальности поведения."""

    def __init__(
        self,
        model: Any,
        feature_columns: List[str],
        backend: Optional[str] = None,
        scaler: Any = None,
        seq_len: Optional[int] = None,
        channels: Optional[int] = None,
    ):
        """
        Args:
            model: обученная модель (RandomForestClassifier или keras-модель)
            feature_columns: список признаков (в том же порядке, что при обучении)
            backend: "joblib" | "keras"; если None — определяется по модели
            scaler: нормализатор для keras-модели (StandardScaler, FeatureNormalizer
                    или dict с ключами "means"/"stds")
            seq_len: длина последовательности T для keras-модели
            channels: число каналов C для keras-модели
        """
        self._model = model
        self._feature_columns = list(feature_columns)

        if backend is None:
            backend = "keras" if is_keras_model(model) else "joblib"
        backend = backend.strip().lower()
        if backend not in ("joblib", "keras"):
            raise ValueError(f"Неизвестный тип модели: {backend!r}")
        self._backend = backend

        self._scaler = scaler
        self._seq_len = int(seq_len) if seq_len else 0
        self._channels = int(channels) if channels else 0

        # Проверяем, что набор признаков помещается во вход keras-модели
        if self._backend == "keras" and self._channels > 0:
            capacity = self._seq_len * self._channels if self._seq_len > 0 else self._channels
            if len(self._feature_columns) > capacity:
                raise ValueError(
                    f"Keras-модель ожидает {capacity} признак(ов), "
                    f"а передано {len(self._feature_columns)}. "
                    "Укажите правильный порядок признаков (feature_columns) "
                    "или положите feature_columns.json рядом с моделью."
                )

        # История предсказаний (для сглаживания)
        self._score_history: List[float] = []
        self._max_history: int = 10

    @classmethod
    def from_path(
        cls,
        path: Optional[str] = None,
        backend: Optional[str] = None,
        models_dir: Optional[str] = None,
        feature_columns: Optional[List[str]] = None,
        scaler: Any = None,
        scaler_path: Optional[str] = None,
        seq_len: Optional[int] = None,
    ) -> "Predictor":
        """
        Создаёт предиктор по пути к модели (или по типу модели в MODELS_DIR).

        Примеры:
            Predictor.from_path("data/models/rf_model.joblib")
            Predictor.from_path("data/models/cba_cnn_rnn.keras")
            Predictor.from_path(backend="keras")
        """
        loaded = load_model(
            path=path,
            backend=backend,
            models_dir=models_dir,
            feature_columns=feature_columns,
            scaler=scaler,
            scaler_path=scaler_path,
            seq_len=seq_len,
        )

        if not loaded.feature_columns:
            raise ValueError(
                f"Не удалось определить порядок признаков для модели {loaded.path}. "
                "Передайте feature_columns явно или положите feature_columns.json "
                "рядом с моделью."
            )

        logger.info(
            f"Предиктор создан: backend={loaded.backend}, "
            f"признаков={len(loaded.feature_columns)}, модель={loaded.path}"
        )

        return cls(
            model=loaded.model,
            feature_columns=loaded.feature_columns,
            backend=loaded.backend,
            scaler=loaded.scaler,
            seq_len=loaded.seq_len,
            channels=loaded.channels,
        )

    @property
    def feature_columns(self) -> List[str]:
        return self._feature_columns

    @property
    def backend(self) -> str:
        """Тип используемой модели: "joblib" или "keras"."""
        return self._backend

    @property
    def model(self) -> Any:
        return self._model

    @property
    def score_history(self) -> List[float]:
        """История последних anomaly scores."""
        return list(self._score_history)

    def predict(self, features: Dict[str, float]) -> Dict:
        """
        Вычисляет anomaly score для одного вектора признаков.

        Args:
            features: словарь {имя_признака: значение}

        Returns:
            {
                "anomaly_score": float (0.0-1.0),
                "anomaly_score_smoothed": float (сглаженный),
                "is_legitimate": bool,
                "confidence": float,
                "label": str ("normal"/"warning"/"alert"/"critical"),
            }
        """
        proba_legit = self._predict_legit_proba(features)

        # anomaly_score = вероятность того, что это НЕ легитимный пользователь
        anomaly_score = float(np.clip(1.0 - proba_legit, 0.0, 1.0))

        # Добавляем в историю и сглаживаем
        self._score_history.append(anomaly_score)
        if len(self._score_history) > self._max_history:
            self._score_history.pop(0)

        smoothed = self._exponential_smoothing(self._score_history)

        # Определяем уровень
        label = self._classify_score(smoothed)
        is_legitimate = label in ("normal", "warning")
        confidence = abs(0.5 - anomaly_score) * 2  # 0=неуверен, 1=уверен

        return {
            "anomaly_score": round(anomaly_score, 4),
            "anomaly_score_smoothed": round(smoothed, 4),
            "is_legitimate": is_legitimate,
            "confidence": round(confidence, 4),
            "label": label,
        }

    def predict_batch(self, features_df) -> List[Dict]:
        """
        Вычисляет anomaly score для DataFrame признаков.

        Args:
            features_df: DataFrame с признаками

        Returns:
            Список результатов предсказания
        """
        results = []

        for _, row in features_df.iterrows():
            features = {
                col: row[col]
                for col in self._feature_columns
                if col in row.index
            }
            result = self.predict(features)
            results.append(result)

        return results

    def reset_history(self):
        """Сбрасывает историю предсказаний."""
        self._score_history.clear()

    # ── Внутренние методы ──

    def _predict_legit_proba(self, features: Dict[str, float]) -> float:
        """Вероятность того, что поведение принадлежит своему пользователю."""
        X = self._features_to_array(features)

        if self._backend == "keras":
            return self._keras_legit_proba(X)

        # Вероятности классов [P(чужой), P(свой)]
        proba = self._model.predict_proba(X)[0]

        # Индекс 1 = "свой" (label=1), индекс 0 = "чужой" (label=0)
        classes = list(self._model.classes_)
        if 1 in classes:
            return float(proba[classes.index(1)])

        return 0.5  # Fallback

    def _keras_legit_proba(self, X: np.ndarray) -> float:
        """Вероятность "свой" по keras-модели."""
        X = self._apply_scaler(X)
        X = self._reshape_for_keras(X)

        prediction = self._model.predict(X, verbose=0)
        values = np.asarray(prediction, dtype=float).ravel()

        if values.size == 0:
            return 0.5
        if values.size == 1:
            # Sigmoid-выход — уже вероятность класса "свой"
            p = values[0]
        else:
            # Softmax: [чужой, свой]
            p = values[1]

        return float(np.clip(p, 0.0, 1.0))

    def _apply_scaler(self, X: np.ndarray) -> np.ndarray:
        """Применяет нормализатор к матрице (1, F), если он задан."""
        scaler = self._scaler
        if scaler is None:
            return X

        try:
            # sklearn StandardScaler / MinMaxScaler
            if hasattr(scaler, "transform"):
                return np.asarray(scaler.transform(X), dtype=np.float32)

            # FeatureNormalizer из features.feature_pipeline
            means = getattr(scaler, "_means", None)
            stds = getattr(scaler, "_stds", None)

            # dict {"means": ..., "stds": ...}
            if means is None and isinstance(scaler, dict):
                means = scaler.get("means")
                stds = scaler.get("stds")

            if means is not None and stds is not None:
                means = np.asarray(means, dtype=np.float32).ravel()
                stds = np.asarray(stds, dtype=np.float32).ravel()
                if means.size != X.shape[1] or stds.size != X.shape[1]:
                    raise ValueError(
                        f"Нормализатор обучен на {means.size} признаках, "
                        f"а модели передано {X.shape[1]}"
                    )
                stds = np.where(stds == 0, 1.0, stds)
                return ((X - means) / stds).astype(np.float32)
        except Exception as e:
            logger.warning(
                f"Не удалось применить нормализатор ({e}); "
                "признаки используются без нормализации"
            )
            return X

        logger.warning(
            "Неизвестный тип нормализатора — признаки используются без нормализации"
        )
        return X

    def _reshape_for_keras(self, X: np.ndarray) -> np.ndarray:
        """
        Укладывает вектор признаков в псевдо-последовательность (1, T, C).

        Повторяет логику обучения:
            T = 12, C = ceil(F / T), PAD = T * C - F
        """
        if self._seq_len <= 0:
            # Табличный вход keras-модели (None, F)
            return X.astype(np.float32)

        n_features = X.shape[1]
        seq_len = self._seq_len
        channels = self._channels

        if channels <= 0:
            channels = max(1, int(np.ceil(n_features / seq_len)))

        target = seq_len * channels
        if target < n_features:
            # Модель уже, чем текущий набор признаков — увеличиваем T
            seq_len = max(1, int(np.ceil(n_features / channels)))
            target = seq_len * channels

        if target > n_features:
            X = np.pad(X, ((0, 0), (0, target - n_features)), mode="constant")

        return np.ascontiguousarray(
            X.reshape(1, seq_len, channels), dtype=np.float32
        )

    def _features_to_array(self, features: Dict[str, float]) -> np.ndarray:
        """Преобразует словарь признаков в массив numpy в правильном порядке."""
        values = []
        for col in self._feature_columns:
            val = features.get(col, 0.0)
            # Обработка некорректных значений
            if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                val = 0.0
            values.append(float(val))

        return np.array(values, dtype=np.float32).reshape(1, -1)

    @staticmethod
    def _exponential_smoothing(values: List[float], alpha: float = 0.3) -> float:
        """
        Экспоненциальное сглаживание для уменьшения ложных срабатываний.
        Более свежие значения имеют больший вес.
        """
        if not values:
            return 0.0
        if len(values) == 1:
            return values[0]

        smoothed = values[0]
        for val in values[1:]:
            smoothed = alpha * val + (1 - alpha) * smoothed
        return smoothed

    @staticmethod
    def _classify_score(score: float) -> str:
        """Классифицирует anomaly score по уровням."""
        if score < 0.25:
            return "normal"
        elif score < 0.40:
            return "warning"
        elif score < 0.55:
            return "alert"
        else:
            return "critical"

    def set_thresholds(self, normal: float, warning: float, alert: float):
        """Устанавливает пороги из GUI. Переопределяет _classify_score."""
        def custom_classify(score: float) -> str:
            if score < normal:
                return "normal"
            elif score < warning:
                return "warning"
            elif score < alert:
                return "alert"
            else:
                return "critical"
        self._classify_score = custom_classify
