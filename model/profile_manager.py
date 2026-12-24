"""
Менеджер профилей пользователей.

Управляет сохранением и загрузкой:
- Обученная модель (.joblib)
- Нормализатор признаков (.joblib)
- Метаданные профиля (.json)

Каждый профиль — это папка с файлами:
  profiles/
    user_20260306_110418/
      model.joblib
      normalizer.joblib
      metadata.json
"""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional

import joblib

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
    ) -> str:
        """
        Сохраняет профиль пользователя.

        Args:
            model: обученная модель RandomForestClassifier
            normalizer: обученный FeatureNormalizer (или None)
            feature_columns: список признаков
            metrics: метрики обучения
            profile_name: имя профиля (если None — генерируется)
            source_file: исходный файл данных

        Returns:
            Путь к директории профиля
        """
        if profile_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            profile_name = f"user_{timestamp}"

        profile_dir = os.path.join(self._profiles_dir, profile_name)
        os.makedirs(profile_dir, exist_ok=True)

        # Сохраняем модель
        model_path = os.path.join(profile_dir, "model.joblib")
        joblib.dump(model, model_path)

        # Сохраняем нормализатор
        if normalizer is not None:
            normalizer_path = os.path.join(profile_dir, "normalizer.joblib")
            normalizer.save(normalizer_path)

        # Сохраняем метаданные
        metadata = {
            "profile_name": profile_name,
            "created_at": datetime.now().isoformat(),
            "feature_columns": feature_columns,
            "n_features": len(feature_columns),
            "metrics": _serialize_metrics(metrics),
            "source_file": source_file,
        }

        metadata_path = os.path.join(profile_dir, "metadata.json")
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        logger.info(f"Профиль сохранён: {profile_dir}")
        return profile_dir

    def load_profile(self, profile_name: str) -> Dict:
        """
        Загружает профиль пользователя.

        Args:
            profile_name: имя профиля

        Returns:
            {
                "model": RandomForestClassifier,
                "normalizer": FeatureNormalizer или None,
                "feature_columns": list,
                "metadata": dict,
            }
        """
        profile_dir = os.path.join(self._profiles_dir, profile_name)

        if not os.path.exists(profile_dir):
            raise FileNotFoundError(f"Профиль не найден: {profile_dir}")

        # Загружаем модель
        model_path = os.path.join(profile_dir, "model.joblib")
        model = joblib.load(model_path)

        # Загружаем метаданные
        metadata_path = os.path.join(profile_dir, "metadata.json")
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        feature_columns = metadata.get("feature_columns", [])

        logger.info(
            f"Профиль загружен: {profile_name} "
            f"({len(feature_columns)} признаков)"
        )

        return {
            "model": model,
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
