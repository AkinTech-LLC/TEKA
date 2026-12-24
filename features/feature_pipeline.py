"""
Пайплайн извлечения признаков.

Берёт сырой CSV файл сессии и преобразует его в датасет признаков:
1. Загрузка CSV
2. Разбиение на временные окна (скользящее окно)
3. Извлечение клавиатурных + мышиных признаков для каждого окна
4. Нормализация
5. Сохранение в CSV

Каждая строка результата — один вектор признаков (одно временное окно).
"""

import os
import csv
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Optional, Tuple

from .keyboard_features import extract_keyboard_features, get_feature_names as kb_feature_names
from .mouse_features import extract_mouse_features, get_feature_names as ms_feature_names

logger = logging.getLogger(__name__)


class FeaturePipeline:
    """Пайплайн преобразования сырых данных в признаки."""

    def __init__(
        self,
        window_size: float = 30.0,
        window_overlap: float = 15.0,
    ):
        """
        Args:
            window_size: размер временного окна в секундах
            window_overlap: перекрытие окон в секундах
        """
        self.window_size = window_size
        self.window_overlap = window_overlap
        self._feature_names: Optional[List[str]] = None

    @property
    def feature_names(self) -> List[str]:
        """Полный список имён признаков (клавиатура + мышь + комбинированные)."""
        if self._feature_names is None:
            self._feature_names = (
                kb_feature_names()
                + ms_feature_names()
                + self._combined_feature_names()
            )
        return self._feature_names

    @property
    def n_features(self) -> int:
        """Количество признаков."""
        return len(self.feature_names)

    def process_file(self, csv_path: str) -> pd.DataFrame:
        """
        Обрабатывает CSV файл сессии и возвращает DataFrame признаков.

        Args:
            csv_path: путь к CSV файлу с сырыми данными

        Returns:
            DataFrame, где каждая строка — вектор признаков одного окна.
        """
        logger.info(f"Обработка файла: {csv_path}")

        # 1. Загрузка
        events = self._load_csv(csv_path)
        if not events:
            logger.warning(f"Файл пуст или не удалось загрузить: {csv_path}")
            return pd.DataFrame()

        logger.info(f"  Загружено событий: {len(events)}")

        # 2. Разбиение на окна
        windows = self._split_into_windows(events)
        logger.info(f"  Окон: {len(windows)}")

        if not windows:
            return pd.DataFrame()

        # 3. Извлечение признаков для каждого окна
        feature_rows = []
        for i, window_events in enumerate(windows):
            features = self._extract_window_features(window_events)
            features["window_index"] = i
            features["window_start"] = window_events[0]["timestamp"]
            features["window_end"] = window_events[-1]["timestamp"]
            feature_rows.append(features)

        df = pd.DataFrame(feature_rows)

        # Упорядочиваем столбцы
        meta_cols = ["window_index", "window_start", "window_end"]
        feature_cols = [c for c in df.columns if c not in meta_cols]
        df = df[meta_cols + sorted(feature_cols)]

        logger.info(
            f"  Результат: {len(df)} окон x {len(feature_cols)} признаков"
        )

        return df

    def process_file_and_save(
        self,
        csv_path: str,
        output_dir: str,
        output_filename: Optional[str] = None,
    ) -> str:
        """
        Обрабатывает CSV и сохраняет признаки в файл.

        Returns:
            Путь к сохранённому файлу.
        """
        df = self.process_file(csv_path)

        if df.empty:
            raise ValueError(f"Не удалось извлечь признаки из {csv_path}")

        os.makedirs(output_dir, exist_ok=True)

        if output_filename is None:
            base = os.path.splitext(os.path.basename(csv_path))[0]
            output_filename = f"features_{base}.csv"

        output_path = os.path.join(output_dir, output_filename)
        df.to_csv(output_path, index=False)

        logger.info(f"  Сохранено: {output_path}")
        return output_path

    def extract_features_realtime(self, events: List[Dict]) -> Optional[Dict[str, float]]:
        """
        Извлекает признаки из списка событий (для режима мониторинга).
        Не использует окна — берёт все переданные события как одно окно.

        Args:
            events: список событий за последний период

        Returns:
            Словарь признаков или None если данных недостаточно
        """
        if len(events) < 10:
            return None
        return self._extract_window_features(events)

    def _load_csv(self, csv_path: str) -> List[Dict]:
        """Загружает CSV файл в список словарей."""
        events = []
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Приводим типы
                    event = {
                        "timestamp": float(row.get("timestamp", 0)),
                        "device": row.get("device", ""),
                        "event_type": row.get("event_type", ""),
                        "key_id": row.get("key_id", ""),
                        "duration": float(row.get("duration", 0)),
                        "x": float(row.get("x", 0)),
                        "y": float(row.get("y", 0)),
                        "speed": float(row.get("speed", 0)),
                        "button": row.get("button", ""),
                        "pressed": row.get("pressed", "").lower() in ("true", "1"),
                        "dx": int(float(row.get("dx", 0))),
                        "dy": int(float(row.get("dy", 0))),
                    }
                    events.append(event)
        except Exception as e:
            logger.error(f"Ошибка загрузки CSV: {e}")

        return events

    def _split_into_windows(self, events: List[Dict]) -> List[List[Dict]]:
        """
        Разбивает события на временные окна со скользящим перекрытием.
        """
        if not events:
            return []

        events_sorted = sorted(events, key=lambda e: e["timestamp"])
        start_time = events_sorted[0]["timestamp"]
        end_time = events_sorted[-1]["timestamp"]

        step = self.window_size - self.window_overlap
        if step <= 0:
            step = self.window_size / 2

        windows = []
        window_start = start_time

        while window_start + self.window_size <= end_time + 1.0:
            window_end = window_start + self.window_size

            # Собираем события в окне
            window_events = [
                e for e in events_sorted
                if window_start <= e["timestamp"] < window_end
            ]

            # Минимум событий для осмысленного окна
            if len(window_events) >= 10:
                windows.append(window_events)

            window_start += step

        return windows

    def _extract_window_features(self, events: List[Dict]) -> Dict[str, float]:
        """Извлекает все признаки из одного окна."""
        # Разделяем по устройствам
        kb_events = [e for e in events if e["device"] == "keyboard"]
        ms_events = [e for e in events if e["device"] == "mouse"]

        # Извлекаем признаки
        kb_features = extract_keyboard_features(kb_events)
        ms_features = extract_mouse_features(ms_events)

        # Комбинированные признаки
        combined = self._compute_combined_features(kb_events, ms_events, events)

        # Объединяем
        features = {}
        features.update(kb_features)
        features.update(ms_features)
        features.update(combined)

        return features

    def _compute_combined_features(
        self,
        kb_events: List[Dict],
        ms_events: List[Dict],
        all_events: List[Dict],
    ) -> Dict[str, float]:
        """
        Вычисляет комбинированные признаки (взаимодействие клавиатуры и мыши).
        """
        total = max(len(all_events), 1)

        features = {
            # Соотношение устройств
            "combined_kb_ratio": len(kb_events) / total,
            "combined_ms_ratio": len(ms_events) / total,
        }

        # Частота переключений между устройствами
        if len(all_events) >= 2:
            sorted_events = sorted(all_events, key=lambda e: e["timestamp"])
            switches = 0
            for i in range(1, len(sorted_events)):
                if sorted_events[i]["device"] != sorted_events[i - 1]["device"]:
                    switches += 1

            time_span = sorted_events[-1]["timestamp"] - sorted_events[0]["timestamp"]
            features["combined_switch_count"] = switches
            features["combined_switch_rate"] = (
                (switches / time_span) * 60 if time_span > 0 else 0.0
            )

            # Общая активность (событий в минуту)
            features["combined_events_per_min"] = (
                (len(all_events) / time_span) * 60 if time_span > 0 else 0.0
            )
        else:
            features["combined_switch_count"] = 0
            features["combined_switch_rate"] = 0.0
            features["combined_events_per_min"] = 0.0

        return features

    @staticmethod
    def _combined_feature_names() -> List[str]:
        """Имена комбинированных признаков."""
        return sorted([
            "combined_kb_ratio",
            "combined_ms_ratio",
            "combined_switch_count",
            "combined_switch_rate",
            "combined_events_per_min",
        ])


