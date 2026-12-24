"""
CBA Features — модуль извлечения поведенческих признаков.

Основные компоненты:
  - keyboard_features: признаки клавиатурного ввода
  - mouse_features: признаки мыши
  - FeaturePipeline: полный пайплайн (CSV → признаки)
  - FeatureNormalizer: нормализация признаков
"""

from .feature_pipeline import FeaturePipeline

__all__ = ["FeaturePipeline"]
