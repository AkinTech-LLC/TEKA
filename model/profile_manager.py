"""
Менеджер профилей пользователей.

Управляет сохранением и загрузкой:
- Обученная модель (.joblib для sklearn или .keras для нейросети)
- Нормализатор/скейлер признаков (.joblib)
- Метаданные профиля (.json)

Каждый профиль — это папка с файлами:
  profiles/
    user_20260306_110418/
      model.joblib        (или model.keras)
      normalizer.joblib
      scaler.joblib       (нормализатор для keras-модели, если есть)
      metadata.json
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional

import joblib

from .loader import (
    get_keras_input_shape,
    infer_keras_geometry,
    is_keras_model,
    load_model,
)

logger = logging.getLogger(__name__)


class ProfileManager:
    """Управление профилями пользователей."""

    def __init__(self, profiles_dir: str):
        """
        Args:
            profiles_dir: директория для хранения профилей
        """
        self._profiles_dir = profiles_dir
        os.makedirs(profiles_dir, exist_ok=True)

    def save_profile(
        self,
        model,
        normalizer,
        feature_columns: List[str],
        metrics: Dict,
        profile_name: Optional[str] = None,
        source_file: Optional[str] = None,
        backend: Optional[str] = None,
        scaler=None,
    ) -> str:
        """
        Сохраняет профиль пользователя.

        Args:
            model: обученная модель (RandomForestClassifier или keras-модель)
            normalizer: обученный FeatureNormalizer (или None)
            feature_columns: список признаков
            metrics: метрики обучения
            profile_name: имя профиля (если None — генерируется)
            source_file: исходный файл данных
            backend: "joblib" или "keras"; если None — определяется по модели
            scaler: нормализатор признаков для keras-модели (StandardScaler)

        Returns:
            Путь к директории профиля
        """
        if profile_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            profile_name = f"user_{timestamp}"

        profile_dir = os.path.join(self._profiles_dir, profile_name)
        os.makedirs(profile_dir, exist_ok=True)

        # Определяем тип модели
        if backend is None:
            backend = "keras" if is_keras_model(model) else "joblib"
        backend = backend.strip().lower()

        seq_len = 0
        channels = 0

        # Сохраняем модель
        if backend == "keras":
            model_path = os.path.join(profile_dir, "model.keras")
            model.save(model_path)
            seq_len, channels = infer_keras_geometry(get_keras_input_shape(model))
        else:
            model_path = os.path.join(profile_dir, "model.joblib")
            joblib.dump(model, model_path)

        # Сохраняем нормализатор
        if normalizer is not None:
            normalizer_path = os.path.join(profile_dir, "normalizer.joblib")
            normalizer.save(normalizer_path)

        # Сохраняем скейлер для keras-модели
        if scaler is not None:
            scaler_path = os.path.join(profile_dir, "scaler.joblib")
            joblib.dump(scaler, scaler_path)

        # Сохраняем метаданные
        metadata = {
            "profile_name": profile_name,
            "created_at": datetime.now().isoformat(),
            "backend": backend,
            "feature_columns": feature_columns,
            "n_features": len(feature_columns),
            "metrics": _serialize_metrics(metrics),
            "source_file": source_file,
        }
        if backend == "keras":
            metadata["seq_len"] = seq_len
            metadata["channels"] = channels

        metadata_path = os.path.join(profile_dir, "metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"Профиль сохранён: {profile_dir} (backend={backend})")
        return profile_dir

    def load_profile(self, profile_name: str, backend: Optional[str] = None) -> Dict:
        """
        Загружает профиль пользователя.

        Тип модели определяется по метаданным ("backend") или по файлам:
        model.joblib — sklearn, model.keras/model.h5 — keras.

        Args:
            profile_name: имя профиля
            backend: принудительный тип модели ("joblib" | "keras"), иначе
                     берётся из метаданных/по расширению файла

        Returns:
            {
                "model": модель (sklearn или keras),
                "backend": "joblib" | "keras",
                "scaler": нормализатор для keras или None,
                "seq_len": длина последовательности T (0 для sklearn),
                "channels": число каналов C (0 для sklearn),
                "normalizer": FeatureNormalizer или None,
                "feature_columns": list,
                "metadata": dict,
            }
        """
        profile_dir = os.path.join(self._profiles_dir, profile_name)

        if not os.path.exists(profile_dir):
            raise FileNotFoundError(f"Профиль не найден: {profile_dir}")

        # Загружаем метаданные (нужны для определения типа модели)
        metadata_path = os.path.join(profile_dir, "metadata.json")
        metadata = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)

        feature_columns = metadata.get("feature_columns", [])
        backend = (backend or metadata.get("backend") or "").strip().lower()

        joblib_path = os.path.join(profile_dir, "model.joblib")
        keras_path = _find_keras_model(profile_dir)

        if backend == "keras" or (backend not in ("joblib",) and keras_path and not os.path.exists(joblib_path)):
            model_path = keras_path
        elif os.path.exists(joblib_path):
            model_path = joblib_path
        else:
            model_path = keras_path

        if not model_path:
            raise FileNotFoundError(
                f"В профиле {profile_name} нет файла модели "
                f"(model.joblib / model.keras)"
            )

        # Загружаем модель (joblib или keras) — тип определяется по файлу
        loaded = load_model(
            model_path,
            feature_columns=feature_columns or None,
        )

        # Загружаем нормализатор (если есть)
        normalizer = None
        normalizer_path = os.path.join(profile_dir, "normalizer.joblib")
        if os.path.exists(normalizer_path):
            from features.feature_pipeline import FeatureNormalizer
            normalizer = FeatureNormalizer()
            normalizer.load(normalizer_path)

        if not feature_columns:
            feature_columns = loaded.feature_columns

        logger.info(
            f"Профиль загружен: {profile_name} "
            f"(backend={loaded.backend}, {len(feature_columns)} признаков)"
        )

        return {
            "model": loaded.model,
            "backend": loaded.backend,
            "scaler": loaded.scaler,
            "seq_len": loaded.seq_len,
            "channels": loaded.channels,
            "normalizer": normalizer,
            "feature_columns": feature_columns,
            "metadata": metadata,
        }

    def list_profiles(self) -> List[Dict]:
        """
        Возвращает список доступных профилей.

        Returns:
            Список словарей с информацией о профилях.
        """
        profiles = []

        if not os.path.exists(self._profiles_dir):
            return profiles

        for name in sorted(os.listdir(self._profiles_dir)):
            profile_dir = os.path.join(self._profiles_dir, name)
            if not os.path.isdir(profile_dir):
                continue

            metadata_path = os.path.join(profile_dir, "metadata.json")
            if not os.path.exists(metadata_path):
                continue

            try:
                with open(metadata_path, "r", encoding="utf-8") as f:
                    metadata = json.load(f)

                metrics = metadata.get("metrics", {})
                profiles.append({
                    "name": name,
                    "created_at": metadata.get("created_at", ""),
                    "backend": metadata.get("backend", "joblib"),
                    "n_features": metadata.get("n_features", 0),
                    "accuracy": metrics.get("accuracy", 0),
                    "f1": metrics.get("f1", 0),
                    "far": metrics.get("far", 0),
                    "frr": metrics.get("frr", 0),
                    "source_file": metadata.get("source_file", ""),
                })
            except Exception as e:
                logger.warning(f"Ошибка чтения профиля {name}: {e}")

        return profiles

    def delete_profile(self, profile_name: str):
        """Удаляет профиль."""
        import shutil

        profile_dir = os.path.join(self._profiles_dir, profile_name)
        if os.path.exists(profile_dir):
            shutil.rmtree(profile_dir)
            logger.info(f"Профиль удалён: {profile_name}")
        else:
            logger.warning(f"Профиль не найден: {profile_name}")

    def get_latest_profile(self) -> Optional[str]:
        """Возвращает имя последнего созданного профиля."""
        profiles = self.list_profiles()
        if not profiles:
            return None
        return profiles[-1]["name"]


def _find_keras_model(directory: str) -> Optional[str]:
    """Ищет файл keras-модели в папке профиля."""
    for name in ("model.keras", "model.h5", "model.hdf5"):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            return path
    return None


def _serialize_metrics(metrics: Dict) -> Dict:
    """Подготавливает метрики для сериализации в JSON."""
    result = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, str, bool)):
            result[key] = value
        elif isinstance(value, list):
            result[key] = [
                _serialize_metrics(item) if isinstance(item, dict) else item
                for item in value
            ]
        elif isinstance(value, dict):
            result[key] = _serialize_metrics(value)
        else:
            result[key] = str(value)
    return result
