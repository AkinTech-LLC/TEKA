"""
CBA — Continuous Behavioral Authentication
Точка входа приложения.

Использование:
  python main.py              — запуск GUI (по умолчанию)
  python main.py --collect    — быстрый сбор данных из консоли
  python main.py --diagnose   — диагностика платформы
"""

import argparse
import logging
import sys
import os

# Добавляем корень проекта в path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT, RAW_DATA_DIR

# Настройка логирования
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format=LOG_FORMAT,
    datefmt=LOG_DATE_FORMAT,
)
logger = logging.getLogger("CBA")


def run_diagnose():
    """Диагностика платформы."""
    from collector.platform_adapter import print_platform_report
    print_platform_report()


def run_collect(duration_minutes: float = 5.0, user_name: str = None, is_impostor: bool = False):
    """Быстрый сбор данных из консоли."""
    from collector.session_manager import SessionManager
    import time

    print("=" * 50)
    print("  CBA — Сбор поведенческих данных")
    print("=" * 50)
    print(f"  Длительность: {duration_minutes} мин.")
    print(f"  Директория: {RAW_DATA_DIR}")

    # Формируем имя файла
    filename = None
    if user_name:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        role = "impostor" if is_impostor else "user"
        filename = f"raw_data_{role}_{user_name}_{timestamp}"
        print(f"  Пользователь: {user_name} ({'злоумышленник' if is_impostor else 'легитимный'})")

    print()
    print("  Работайте за компьютером как обычно.")
    print("  Нажмите Ctrl+C для досрочной остановки.")
    print("=" * 50)
    print()

    session = SessionManager(data_dir=RAW_DATA_DIR)
    filepath = session.start_session(filename=filename)
    print(f"  Запись: {os.path.basename(filepath)}")
    print()

    try:
        end_time = time.time() + duration_minutes * 60
        while time.time() < end_time and session.is_active:
            stats = session.stats
            elapsed = stats["elapsed_formatted"]
            total = stats["total_events"]
            kb = stats["keyboard_events"]
            ms = stats["mouse_events"]

            sys.stdout.write(
                f"\r  [{elapsed}] Событий: {total} "
                f"(клавиатура: {kb}, мышь: {ms})    "
            )
            sys.stdout.flush()
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\n\n  Остановка по Ctrl+C...")

    stats = session.stop_session()
    print(f"\n\n  Готово!")
    print(f"  Записано событий: {stats['total_events']}")
    print(f"  Время записи: {stats['elapsed_formatted']}")
    print(f"  Файл: {stats['file']}")
    print()


def run_train_real(legitimate_user: str):
    """Обучение модели на реальных данных нескольких пользователей."""
    from model.real_data_trainer import RealDataTrainer, prepare_datasets
    from model.profile_manager import ProfileManager
    from model.metrics_viz import generate_all_charts
    from config import (
        FEATURES_DIR, MODELS_DIR,
        RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_RANDOM_STATE,
        FEATURE_WINDOW_SIZE, FEATURE_WINDOW_OVERLAP,
    )

    print("=" * 50)
    print("  CBA — Обучение на реальных данных")
    print("=" * 50)
    print(f"  Легитимный пользователь: {legitimate_user}")
    print()

    # Подготовка датасетов
    print("  Подготовка данных...")
    legit_df, impostor_dfs, impostor_names = prepare_datasets(
        raw_data_dir=RAW_DATA_DIR,
        features_dir=FEATURES_DIR,
        legitimate_user=legitimate_user,
        window_size=FEATURE_WINDOW_SIZE,
        window_overlap=FEATURE_WINDOW_OVERLAP,
    )

    if legit_df is None or legit_df.empty:
        print(f"\n  Не найдены данные легитимного пользователя '{legitimate_user}'.")
        print(f"  Соберите данные: python main.py --collect 15 --user {legitimate_user}")
        return

    if not impostor_dfs:
        print(f"\n  Не найдены данные злоумышленников.")
        print(f"  Соберите данные: python main.py --collect 10 --user Петров --impostor")
        return

    print(f"\n  Легитимный: {len(legit_df)} окон")
    for i, (name, df) in enumerate(zip(impostor_names, impostor_dfs)):
        print(f"  Злоумышленник '{name}': {len(df)} окон")
    print()

    # Обучение
    trainer = RealDataTrainer(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE,
    )

    print("  Обучение модели...")
    metrics = trainer.train(legit_df, impostor_dfs)

    # Метрики
    print()
    print("  Результаты (тестовая выборка):")
    print(f"    Accuracy:  {metrics['accuracy']:.3f}")
    print(f"    Precision: {metrics['precision']:.3f}")
    print(f"    Recall:    {metrics['recall']:.3f}")
    print(f"    F1-score:  {metrics['f1']:.3f}")
    print(f"    FAR:       {metrics.get('far', 0):.3f}")
    print(f"    FRR:       {metrics.get('frr', 0):.3f}")
    if "roc_auc" in metrics:
        print(f"    ROC AUC:   {metrics['roc_auc']:.3f}")
    if metrics.get("cv_f1_mean", 0) > 0:
        print(f"    CV F1:     {metrics['cv_f1_mean']:.3f} ± {metrics['cv_f1_std']:.3f}")
    print(f"    Время:     {metrics['training_time_sec']:.1f} сек")
    print(f"    Данные:    {metrics['n_legitimate']} своих + {metrics['n_impostors']} чужих ({metrics['n_impostor_users']} человек)")
    print()

    if "top_features" in metrics:
        print("  Самые важные признаки:")
        for feat in metrics["top_features"][:5]:
            print(f"    {feat['name']}: {feat['importance']:.4f}")
        print()

    # Генерация графиков
    charts_dir = os.path.join(MODELS_DIR, "charts")
    print("  Генерация графиков...")
    X_train, y_train = trainer.train_data
    if X_train is not None:
        chart_files = generate_all_charts(
            model=trainer.model,
            X_train=X_train,
            y_train=y_train,
            feature_names=trainer.feature_columns,
            output_dir=charts_dir,
            show=False,
        )
        for f in chart_files:
            print(f"    Сохранён: {os.path.basename(f)}")
    print()

    # Сохранение профиля
    profile_mgr = ProfileManager(MODELS_DIR)
    profile_dir = profile_mgr.save_profile(
        model=trainer.model,
        normalizer=None,
        feature_columns=trainer.feature_columns,
        metrics=metrics,
        profile_name=f"user_{legitimate_user}",
    )

    print(f"  Профиль сохранён: {os.path.basename(profile_dir)}")
    print(f"  Графики: {charts_dir}")
    print()
    print("  Готово! Теперь можно запускать мониторинг.")
    print()


def run_extract(csv_path: str = None):
    """Извлечение признаков из CSV файлов."""
    from features.feature_pipeline import FeaturePipeline
    from config import RAW_DATA_DIR, FEATURES_DIR, FEATURE_WINDOW_SIZE, FEATURE_WINDOW_OVERLAP

    print("=" * 50)
    print("  CBA — Извлечение признаков")
    print("=" * 50)

    pipeline = FeaturePipeline(
        window_size=FEATURE_WINDOW_SIZE,
        window_overlap=FEATURE_WINDOW_OVERLAP,
    )

    print(f"  Окно: {FEATURE_WINDOW_SIZE}с, перекрытие: {FEATURE_WINDOW_OVERLAP}с")
    print()

    # Если файл указан явно — обрабатываем только его
    if csv_path is not None:
        if not os.path.exists(csv_path):
            print(f"  Файл не найден: {csv_path}")
            return
        files_to_process = [csv_path]
    else:
        # Обрабатываем ВСЕ файлы в data/raw/
        if not os.path.exists(RAW_DATA_DIR):
            print("  Папка data/raw/ не найдена.")
            return
        files_to_process = sorted([
            os.path.join(RAW_DATA_DIR, f)
            for f in os.listdir(RAW_DATA_DIR)
            if f.startswith("raw_data_") and f.endswith(".csv")
        ])
        if not files_to_process:
            print("  Нет доступных файлов сессий.")
            print(f"  Сначала соберите данные: python main.py --collect")
            return
        print(f"  Найдено файлов: {len(files_to_process)}")
        print()

    total_windows = 0
    processed = 0

    for filepath in files_to_process:
        filename = os.path.basename(filepath)
        try:
            output_path = pipeline.process_file_and_save(
                csv_path=filepath,
                output_dir=FEATURES_DIR,
            )

            import pandas as pd
            df = pd.read_csv(output_path)
            n_windows = len(df)
            total_windows += n_windows
            processed += 1

            file_type = "СВОЙ" if "_user_" in filename else "ЧУЖОЙ"
            print(f"  [{file_type}] {filename} → {n_windows} окон")

        except Exception as e:
            print(f"  [ОШИБКА] {filename}: {e}")

    print()
    print(f"  Обработано файлов: {processed}/{len(files_to_process)}")
    print(f"  Всего окон: {total_windows}")
    print(f"  Признаков в каждом окне: {pipeline.n_features}")
    print()


def run_train(features_path: str = None):
    """Обучение модели на извлечённых признаках."""
    import pandas as pd
    from features.feature_pipeline import FeatureNormalizer
    from model.trainer import Trainer
    from model.predictor import Predictor
    from model.profile_manager import ProfileManager
    from config import (
        FEATURES_DIR, MODELS_DIR,
        RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_RANDOM_STATE,
    )

    print("=" * 50)
    print("  CBA — Обучение модели")
    print("=" * 50)

    # Если файл не указан — берём последний из features
    if features_path is None:
        feature_files = sorted([
            f for f in os.listdir(FEATURES_DIR)
            if f.startswith("features_") and f.endswith(".csv")
        ]) if os.path.exists(FEATURES_DIR) else []

        if not feature_files:
            print("  Нет файлов признаков.")
            print("  Сначала извлеките признаки: python main.py --extract")
            return
        features_path = os.path.join(FEATURES_DIR, feature_files[-1])
        print(f"  Используется: {feature_files[-1]}")

    if not os.path.exists(features_path):
        print(f"  Файл не найден: {features_path}")
        return

    # Загружаем признаки
    df = pd.read_csv(features_path)
    print(f"  Загружено: {len(df)} окон, {len(df.columns) - 3} признаков")
    print()

    if len(df) < 3:
        print("  Слишком мало данных для обучения (нужно минимум 3 окна).")
        print("  Соберите больше данных: python main.py --collect 10")
        return

    # Обучаем
    trainer = Trainer(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RF_RANDOM_STATE,
    )

    print("  Обучение модели...")
    metrics = trainer.train(df)

    # Показываем метрики
    print()
    print("  Результаты обучения:")
    print(f"    Accuracy:  {metrics['accuracy']:.3f}")
    print(f"    Precision: {metrics['precision']:.3f}")
    print(f"    Recall:    {metrics['recall']:.3f}")
    print(f"    F1-score:  {metrics['f1']:.3f}")
    print(f"    FAR:       {metrics['far']:.3f} (ложное принятие чужого)")
    print(f"    FRR:       {metrics['frr']:.3f} (ложное отклонение своего)")
    if metrics.get("cv_f1_mean", 0) > 0:
        print(f"    CV F1:     {metrics['cv_f1_mean']:.3f} ± {metrics['cv_f1_std']:.3f}")
    print(f"    Время:     {metrics['training_time_sec']:.1f} сек")
    print()

    # Топ-5 важных признаков
    if "top_features" in metrics:
        print("  Самые важные признаки:")
        for feat in metrics["top_features"][:5]:
            print(f"    {feat['name']}: {feat['importance']:.4f}")
        print()

    # Тестируем предиктор на обучающих данных
    predictor = Predictor(trainer.model, trainer.feature_columns)
    meta_cols = {"window_index", "window_start", "window_end"}
    feature_cols = [c for c in df.columns if c not in meta_cols]

    print("  Проверка на обучающих данных (должно быть 'normal'):")
    for i, (_, row) in enumerate(df.iterrows()):
        features = {col: row[col] for col in feature_cols}
        result = predictor.predict(features)
        status = result["label"].upper()
        score = result["anomaly_score"]
        marker = "OK" if result["is_legitimate"] else "!!"
        print(f"    Окно {i}: score={score:.3f} [{status}] {marker}")
        if i >= 4:
            if len(df) > 5:
                print(f"    ... (ещё {len(df) - 5} окон)")
            break
    print()

    # Сохраняем профиль
    profile_mgr = ProfileManager(MODELS_DIR)
    profile_dir = profile_mgr.save_profile(
        model=trainer.model,
        normalizer=None,
        feature_columns=trainer.feature_columns,
        metrics=metrics,
        source_file=features_path,
    )

    print(f"  Профиль сохранён: {os.path.basename(profile_dir)}")
    print()
    print("  Готово! Теперь можно запускать мониторинг.")
    print()


def run_gui():
    """Запуск графического интерфейса."""
    from ui.main_window import MainWindow
    app = MainWindow()
    app.run()


def run_monitor(profile_name: str = None, backend: str = None, model_path: str = None):
    """Запуск непрерывного мониторинга."""
    from model.predictor import Predictor
    from monitor.auth_monitor import AuthMonitor
    from monitor.alert_manager import AlertManager
    from config import MODELS_DIR, DATA_DIR, MONITOR_CHECK_INTERVAL, FEATURE_WINDOW_SIZE
    import time as _time

    print("=" * 50)
    print("  CBA — Непрерывный мониторинг")
    print("=" * 50)

    # Создаём предиктор:
    #  - если задан --model, грузим модель напрямую (joblib или keras)
    #  - иначе — из профиля (тип модели берётся из профиля/метаданных)
    if model_path:
        predictor = Predictor.from_path(model_path, backend=backend)
        print(f"  Модель: {predictor.backend} ({model_path})")
    else:
        from model.profile_manager import ProfileManager

        profile_mgr = ProfileManager(MODELS_DIR)

        if profile_name is None:
            profile_name = profile_mgr.get_latest_profile()
            if profile_name is None:
                print("  Нет обученных профилей.")
                print("  Сначала обучите модель: python main.py --train")
                return

        print(f"  Профиль: {profile_name}")

        try:
            profile = profile_mgr.load_profile(profile_name, backend=backend)
        except FileNotFoundError:
            print(f"  Профиль не найден: {profile_name}")
            return

        predictor = Predictor(
            model=profile["model"],
            feature_columns=profile["feature_columns"],
            backend=profile.get("backend"),
            scaler=profile.get("scaler"),
            seq_len=profile.get("seq_len"),
            channels=profile.get("channels"),
        )
        print(f"  Модель: {profile.get('backend', 'joblib')}")

    # Создаём менеджер оповещений
    log_dir = os.path.join(DATA_DIR, "logs")
    alert_mgr = AlertManager(log_dir=log_dir, lock_enabled=True)

    # Колбэк для вывода в консоль
    def on_check(result):
        alert_mgr.process_check(result)

        score = result["anomaly_score_smoothed"]
        label = result["label"].upper()
        check_num = result["check_number"]
        n_events = result["n_events"]

        # Цветовая индикация в консоли
        if label == "NORMAL":
            status = "[ OK ]"
        elif label == "WARNING":
            status = "[ !! ]"
        elif label == "ALERT":
            status = "[!!!!]"
        else:
            status = "[LOCK]"

        print(
            f"  {status} Проверка #{check_num}: "
            f"score={score:.1%} ({label}) "
            f"событий={n_events}"
        )

    # Запускаем мониторинг
    auth_monitor = AuthMonitor(
        predictor=predictor,
        check_interval=MONITOR_CHECK_INTERVAL,
        window_size=FEATURE_WINDOW_SIZE,
        on_check=on_check,
    )

    print(f"  Интервал проверки: {MONITOR_CHECK_INTERVAL}с")
    print(f"  Блокировка экрана: включена")
    print()
    print("  Мониторинг активен. Работайте как обычно.")
    print("  Нажмите Ctrl+C для остановки.")
    print()
    print("  " + "-" * 46)

    auth_monitor.start()

    try:
        while auth_monitor.is_running:
            _time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n\n  Остановка мониторинга...")

    auth_monitor.stop()

    # Итоги
    history = auth_monitor.check_history
    if history:
        scores = [h["anomaly_score_smoothed"] for h in history]
        labels = [h["label"] for h in history]
        print()
        print("  Итоги мониторинга:")
        print(f"    Проверок:    {len(history)}")
        print(f"    Ср. score:   {sum(scores)/len(scores):.3f}")
        print(f"    Макс. score: {max(scores):.3f}")
        print(f"    NORMAL:      {labels.count('normal')}")
        print(f"    WARNING:     {labels.count('warning')}")
        print(f"    ALERT:       {labels.count('alert')}")
        print(f"    CRITICAL:    {labels.count('critical')}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="CBA — Continuous Behavioral Authentication"
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Диагностика платформы и проверка разрешений",
    )
    parser.add_argument(
        "--collect",
        nargs="?",
        const=5.0,
        type=float,
        metavar="MINUTES",
        help="Сбор данных (по умолчанию 5 минут)",
    )
    parser.add_argument(
        "--user",
        type=str,
        metavar="NAME",
        help="Имя пользователя при сборе данных",
    )
    parser.add_argument(
        "--impostor",
        action="store_true",
        help="Пометить данные как злоумышленник",
    )
    parser.add_argument(
        "--extract",
        nargs="?",
        const="__latest__",
        type=str,
        metavar="CSV_FILE",
        help="Извлечение признаков (по умолчанию — последний файл)",
    )
    parser.add_argument(
        "--train",
        nargs="?",
        const="__latest__",
        type=str,
        metavar="FEATURES_FILE",
        help="Обучение модели (по умолчанию — последний файл признаков)",
    )
    parser.add_argument(
        "--train-real",
        type=str,
        metavar="USER_NAME",
        help="Обучение на реальных данных (укажите имя легитимного пользователя)",
    )
    parser.add_argument(
        "--monitor",
        nargs="?",
        const="__latest__",
        type=str,
        metavar="PROFILE_NAME",
        help="Запуск мониторинга (по умолчанию — последний профиль)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "joblib", "keras"],
        default=None,
        help="Тип модели: auto (по расширению), joblib или keras",
    )
    parser.add_argument(
        "--model",
        type=str,
        metavar="PATH",
        default=None,
        help="Путь к файлу модели (.joblib/.keras) вместо профиля",
    )

    args = parser.parse_args()

    if args.diagnose:
        run_diagnose()
    elif args.collect is not None:
        run_collect(
            duration_minutes=args.collect,
            user_name=args.user,
            is_impostor=args.impostor,
        )
    elif args.extract is not None:
        csv_file = None if args.extract == "__latest__" else args.extract
        run_extract(csv_path=csv_file)
    elif args.train is not None:
        feat_file = None if args.train == "__latest__" else args.train
        run_train(features_path=feat_file)
    elif args.train_real is not None:
        run_train_real(legitimate_user=args.train_real)
    elif args.monitor is not None:
        prof = None if args.monitor == "__latest__" else args.monitor
        run_monitor(profile_name=prof, backend=args.backend, model_path=args.model)
    else:
        run_gui()


if __name__ == "__main__":
    main()
