"""
Менеджер оповещений и реагирования.

Получает результат проверки от AuthMonitor и выполняет действия:
- normal:   логирование
- warning:  логирование + запись события
- alert:    всплывающее уведомление + запрос пароля
- critical: блокировка экрана
"""

import os
import csv
import time
import logging
import platform
import subprocess
from datetime import datetime
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


class AlertManager:
    """Управление оповещениями и реагированием на аномалии."""

    def __init__(
        self,
        log_dir: str,
        on_alert: Optional[Callable] = None,
        lock_enabled: bool = True,
    ):
        """
        Args:
            log_dir: директория для лог-файлов событий
            on_alert: колбэк при любом событии (для UI)
            lock_enabled: разрешена ли блокировка экрана
        """
        self._log_dir = log_dir
        self._on_alert = on_alert
        self._lock_enabled = lock_enabled

        os.makedirs(log_dir, exist_ok=True)

        # Файл лога событий
        self._log_file = os.path.join(
            log_dir,
            f"events_{datetime.now().strftime('%Y%m%d')}.csv"
        )
        self._init_log_file()

        # История событий (в памяти)
        self._events: List[Dict] = []

        # Счётчики подряд идущих тревог
        self._consecutive_alerts = 0
        self._consecutive_criticals = 0

    @property
    def events(self) -> List[Dict]:
        """История событий."""
        return list(self._events)

    @property
    def consecutive_alerts(self) -> int:
        """Количество тревог подряд."""
        return self._consecutive_alerts

    def process_check(self, result: Dict):
        """
        Обрабатывает результат проверки от AuthMonitor.

        Args:
            result: словарь с результатом проверки
        """
        label = result.get("label", "normal")
        score = result.get("anomaly_score_smoothed", 0)
        timestamp = result.get("timestamp", time.time())

        # Обновляем счётчики
        if label in ("alert", "critical"):
            self._consecutive_alerts += 1
        else:
            self._consecutive_alerts = 0

        if label == "critical":
            self._consecutive_criticals += 1
        else:
            self._consecutive_criticals = 0

        # Формируем событие
        event = {
            "timestamp": datetime.fromtimestamp(timestamp).strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "level": label.upper(),
            "anomaly_score": round(score, 4),
            "n_events": result.get("n_events", 0),
            "confidence": result.get("confidence", 0),
            "consecutive_alerts": self._consecutive_alerts,
            "action_taken": "none",
        }

        # Выполняем действие в зависимости от уровня
        if label == "normal":
            event["action_taken"] = "log"

        elif label == "warning":
            event["action_taken"] = "log_warning"
            logger.warning(
                f"ВНИМАНИЕ: anomaly score {score:.3f} — "
                f"поведение отклоняется от профиля"
            )

        elif label == "alert":
            event["action_taken"] = "notification"
            logger.warning(
                f"ТРЕВОГА: anomaly score {score:.3f} — "
                f"подозрительное поведение ({self._consecutive_alerts} подряд)"
            )
            self._show_notification(
                "CBA — Тревога",
                f"Обнаружено подозрительное поведение.\n"
                f"Anomaly score: {score:.1%}\n"
                f"Подтвердите вашу личность."
            )

        elif label == "critical":
            logger.critical(
                f"БЛОКИРОВКА: anomaly score {score:.3f} — "
                f"критическое несоответствие профилю "
                f"({self._consecutive_criticals} подряд)"
            )

            if self._lock_enabled and self._consecutive_criticals >= 2:
                event["action_taken"] = "lock_screen"
                self._lock_screen()
            else:
                event["action_taken"] = "notification_critical"
                self._show_notification(
                    "CBA — КРИТИЧЕСКОЕ ПРЕДУПРЕЖДЕНИЕ",
                    f"Поведение не соответствует профилю!\n"
                    f"Anomaly score: {score:.1%}\n"
                    f"Экран будет заблокирован при следующем срабатывании."
                )

        # Сохраняем событие
        self._events.append(event)
        if len(self._events) > 1000:
            self._events.pop(0)

        self._write_log(event)

        # Колбэк для UI
        if self._on_alert:
            self._on_alert(event)

    def _init_log_file(self):
        """Создаёт файл лога если не существует."""
        if not os.path.exists(self._log_file):
            with open(self._log_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp", "level", "anomaly_score", "n_events",
                    "confidence", "consecutive_alerts", "action_taken",
                ])
                writer.writeheader()

    def _write_log(self, event: Dict):
        """Записывает событие в лог-файл."""
        try:
            with open(self._log_file, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp", "level", "anomaly_score", "n_events",
                    "confidence", "consecutive_alerts", "action_taken",
                ])
                writer.writerow(event)
        except Exception as e:
            logger.error(f"Ошибка записи лога: {e}")

    def _show_notification(self, title: str, message: str):
        """Показывает уведомление ПОВЕРХ всех окон."""
        system = platform.system()

        try:
            if system == "Windows":
                import tkinter as tk
                from tkinter import messagebox as mb

                temp = tk.Tk()
                temp.withdraw()
                temp.attributes("-topmost", True)
                mb.showwarning(title, message, parent=temp)
                temp.destroy()

            elif system == "Linux":
                subprocess.Popen(
                    ["notify-send", "-u", "critical", title, message],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

        except Exception as e:
            logger.warning(f"Не удалось показать уведомление: {e}")

    def _lock_screen(self):
        """Блокирует экран."""
        system = platform.system()

        try:
            if system == "Windows":
                # Блокировка через rundll32
                subprocess.Popen(
                    ["rundll32.exe", "user32.dll,LockWorkStation"]
                )
                logger.info("Экран заблокирован (Windows)")

            elif system == "Linux":
                # Пробуем разные способы блокировки
                lock_commands = [
                    ["loginctl", "lock-session"],      # systemd
                    ["xdg-screensaver", "lock"],        # X11 generic
                    ["dm-tool", "lock"],                 # LightDM
                    ["xscreensaver-command", "-lock"],   # xscreensaver
                ]
                for cmd in lock_commands:
                    try:
                        subprocess.Popen(
                            cmd,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        logger.info(f"Экран заблокирован ({' '.join(cmd)})")
                        return
                    except FileNotFoundError:
                        continue

                logger.warning("Не удалось заблокировать экран — команда не найдена")

        except Exception as e:
            logger.error(f"Ошибка блокировки экрана: {e}")
