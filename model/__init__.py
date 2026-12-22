"""
CBA Model — модуль машинного обучения.

Основные компоненты:
  - Trainer: обучение Random Forest на данных пользователя
  - Predictor: вычисление anomaly score (joblib или keras-модель)
  - ProfileManager: сохранение/загрузка профилей
  - loader: универсальная загрузка моделей joblib и keras
"""

from .loader import (
    LoadedModel,
    detect_backend,
    is_keras_model,
    load_model,
    resolve_model_path,
)
from .trainer import Trainer
from .predictor import Predictor
from .profile_manager import ProfileManager

__all__ = [
    "Trainer",
    "Predictor",
    "ProfileManager",
    "LoadedModel",
    "load_model",
    "detect_backend",
    "is_keras_model",
    "resolve_model_path",
]
