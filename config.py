"""
CBA — Continuous Behavioral Authentication
Глобальная конфигурация системы
"""

import os
import platform

# ── Пути ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
FEATURES_DIR = os.path.join(DATA_DIR, "features")
MODELS_DIR = os.path.join(DATA_DIR, "models")
DB_PATH = os.path.join(DATA_DIR, "cba.db")

# Создаём директории если не существуют
for d in [RAW_DATA_DIR, FEATURES_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Платформа ──
PLATFORM = platform.system()  # "Windows" или "Linux"
IS_WINDOWS = PLATFORM == "Windows"
IS_LINUX = PLATFORM == "Linux"

# ── Сбор данных ──
# Интервал записи событий (секунды) — насколько часто сбрасывать буфер в файл
COLLECTOR_FLUSH_INTERVAL = 5.0

# Формат имени файла с сырыми данными
RAW_DATA_PREFIX = "raw_data"

# ── Извлечение признаков ──
# Размер скользящего окна (секунды)
FEATURE_WINDOW_SIZE = 30.0
# Перекрытие окон (секунды)
FEATURE_WINDOW_OVERLAP = 15.0

# ── Модель ──
# Параметры Random Forest
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 15
RF_RANDOM_STATE = 42

# Какую модель загружать:
#   "auto"   — по расширению файла MODEL_PATH (или по имени в MODELS_DIR)
#   "joblib" — sklearn-модель (RandomForest), например rf_model.joblib
#   "keras"  — нейросеть CNN+RNN, например cba_cnn_rnn.keras
MODEL_BACKEND = "auto"

# Путь к используемой модели. Чтобы переключиться — просто поменяйте файл:
#   os.path.join(MODELS_DIR, "rf_model.joblib")
#   os.path.join(MODELS_DIR, "cba_cnn_rnn.keras")
MODEL_PATH = os.path.join(MODELS_DIR, "rf_model.joblib")

# Длина псевдо-последовательности T для keras-модели (как при обучении)
KERAS_SEQ_LEN = 12

# ── Мониторинг ──
# Интервал проверки аутентичности (секунды)
MONITOR_CHECK_INTERVAL = 15.0

# Пороги аномальности (0.0 — 1.0)
THRESHOLD_NORMAL = 0.25       # 0–25%: норма
THRESHOLD_WARNING = 0.40      # 25–40%: внимание
THRESHOLD_ALERT = 0.55        # 40–55%: тревога
# > 55%: блокировка

# Действия при тревоге
ACTION_WARNING = "log"         # только логирование
ACTION_ALERT = "prompt"        # запрос пароля
ACTION_CRITICAL = "lock"       # блокировка экрана

# ── Логирование ──
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
