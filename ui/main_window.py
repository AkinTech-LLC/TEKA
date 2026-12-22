"""
Программный комплекс непрерывной поведенческой аутентификации — GUI v4.

4 вкладки: Мониторинг | Сбор данных | Обучение | Конфигурация
Светлая тема. Работающие ползунки порогов.
Выпадающий список профилей. Статистика устройств ввода.
"""

import os, sys, tkinter as tk, threading, logging, time as _time
from tkinter import ttk, messagebox, simpledialog
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    RAW_DATA_DIR, FEATURES_DIR, MODELS_DIR, DATA_DIR,
    FEATURE_WINDOW_SIZE, FEATURE_WINDOW_OVERLAP,
    RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_RANDOM_STATE,
    MONITOR_CHECK_INTERVAL,
    THRESHOLD_NORMAL, THRESHOLD_WARNING, THRESHOLD_ALERT,
)

logger = logging.getLogger(__name__)


class MainWindow:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Программный комплекс непрерывной поведенческой аутентификации")
        self.root.geometry("980x670")
        self.root.minsize(860, 600)

        self._monitor_running = False
        self._auth_monitor = None
        self._alert_manager = None
        self._predictor = None
        self._session_manager = None
        self._collection_active = False
        self._collection_timer = None

        self._threshold_normal = THRESHOLD_NORMAL
        self._threshold_warning = THRESHOLD_WARNING
        self._threshold_alert = THRESHOLD_ALERT

        self._score_history = []
        self._max_history = 60

        self._build_ui()
        self._refresh_data_list()
        self._refresh_profiles()
        self._refresh_profile_combo()

    def _build_ui(self):
        self._notebook = ttk.Notebook(self.root)
        self._notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self._build_tab_monitoring()
        self._build_tab_collection()
        self._build_tab_training()
        self._build_tab_config()
        self.root.bind_all("<Button-1>", lambda e: e.widget.focus_set() if not isinstance(e.widget, tk.Spinbox) else None)


    # ══════════════════════════════════════════
    #  ВКЛАДКА 1: МОНИТОРИНГ
    # ══════════════════════════════════════════

    def _build_tab_monitoring(self):
        tab = tk.Frame(self._notebook)
        self._notebook.add(tab, text="  Мониторинг  ")

        top = tk.Frame(tab)
        top.pack(fill=tk.X, padx=10, pady=(10, 5))

        self._btn_start = tk.Button(top, text="\u25B6 Запустить", command=self._start_monitoring, bg="#4CAF50", fg="white", relief=tk.FLAT, padx=12, pady=4)
        self._btn_start.pack(side=tk.LEFT, padx=(0, 5))
        self._btn_stop = tk.Button(top, text="\u25A0 Остановить", command=self._stop_monitoring, bg="#f44336", fg="white", relief=tk.FLAT, padx=12, pady=4, state=tk.DISABLED)
        self._btn_stop.pack(side=tk.LEFT, padx=5)

        tk.Label(top, text="Профиль:").pack(side=tk.LEFT, padx=(15, 3))
        self._profile_combo = ttk.Combobox(top, width=25, state="readonly")
        self._profile_combo.pack(side=tk.LEFT, padx=3)

        sf = tk.Frame(top)
        sf.pack(side=tk.RIGHT)
        self._status_dot = tk.Label(sf, text="\u2B24", fg="gray", font=("Arial", 12))
        self._status_dot.pack(side=tk.LEFT, padx=3)
        self._status_lbl = tk.Label(sf, text="Остановлен", font=("Arial", 10, "bold"), fg="gray")
        self._status_lbl.pack(side=tk.LEFT, padx=3)
        self._score_lbl = tk.Label(sf, text="", font=("Arial", 14, "bold"), fg="gray")
        self._score_lbl.pack(side=tk.LEFT, padx=(15, 0))

        # Дашборд
        cards = tk.Frame(tab)
        cards.pack(fill=tk.X, padx=10, pady=5)

        c1 = tk.LabelFrame(cards, text="Статус", padx=10, pady=8)
        c1.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 3))
        self._d_status = tk.Label(c1, text="ОСТАНОВЛЕН", font=("Arial", 16, "bold"), fg="gray")
        self._d_status.pack()
        self._d_detail = tk.Label(c1, text="\u2014", font=("Arial", 9), fg="gray")
        self._d_detail.pack()

        c2 = tk.LabelFrame(cards, text="Anomaly Score", padx=10, pady=8)
        c2.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
        self._d_score = tk.Label(c2, text="\u2014", font=("Arial", 22, "bold"), fg="green")
        self._d_score.pack()
        self._d_level = tk.Label(c2, text="", font=("Arial", 9), fg="gray")
        self._d_level.pack()

        c3 = tk.LabelFrame(cards, text="Устройства ввода", padx=10, pady=8)
        c3.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(3, 0))
        self._d_input_stats = tk.Label(c3, text="KB: \u2014  MS: \u2014", font=("Arial", 11, "bold"), fg="gray")
        self._d_input_stats.pack()
        self._d_input_detail = tk.Label(c3, text="", font=("Arial", 9), fg="gray")
        self._d_input_detail.pack()

        # График
        cf = tk.LabelFrame(tab, text="Anomaly Score (реальное время)", padx=5, pady=5)
        cf.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        self._chart = tk.Canvas(cf, bg="#fafafa", height=170, highlightthickness=0)
        self._chart.pack(fill=tk.BOTH, expand=True)

        # Логи
        lf = tk.LabelFrame(tab, text="Журнал событий", padx=5, pady=5)
        lf.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        self._log_text = tk.Text(lf, height=7, state=tk.DISABLED, font=("Consolas", 9), bg="#fafafa", fg="#333", wrap=tk.WORD)
        self._log_text.pack(fill=tk.BOTH, expand=True)
        sb = tk.Scrollbar(self._log_text, command=self._log_text.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self._log_text.config(yscrollcommand=sb.set)

    # ══════════════════════════════════════════
    #  ВКЛАДКА 2: СБОР ДАННЫХ
    # ══════════════════════════════════════════

    def _build_tab_collection(self):
        tab = tk.Frame(self._notebook)
        self._notebook.add(tab, text="  Сбор данных  ")

        top = tk.Frame(tab)
        top.pack(fill=tk.X, padx=10, pady=(10, 5))

        tk.Button(top, text="\u25B6 Начать сбор", command=self._start_collection, bg="#2196F3", fg="white", relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=(0, 5))
        tk.Button(top, text="\u25A0 Остановить", command=self._stop_collection, bg="#FF9800", fg="white", relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="\u2699 Извлечь признаки", command=self._extract_all, bg="#9C27B0", fg="white", relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="Обновить", command=self._refresh_data_list, relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="Удалить", command=self._delete_data, relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)

        self._collect_st = tk.Label(tab, text="", font=("Arial", 9), fg="gray")
        self._collect_st.pack(fill=tk.X, padx=10)

        lf = tk.LabelFrame(tab, text="Файлы сырых данных (data/raw/)", padx=5, pady=5)
        lf.pack(fill=tk.BOTH, expand=True, padx=10, pady=(5, 10))

        cols = ("filename", "type", "events", "size", "created")
        self._dtree = ttk.Treeview(lf, columns=cols, show="headings", height=15)
        for c, t, w in [("filename", "Файл", 320), ("type", "Тип", 80), ("events", "Событий", 80), ("size", "Размер", 80), ("created", "Дата", 150)]:
            self._dtree.heading(c, text=t)
            self._dtree.column(c, width=w, anchor=tk.CENTER if c != "filename" else tk.W)
        sb = ttk.Scrollbar(lf, orient=tk.VERTICAL, command=self._dtree.yview)
        self._dtree.configure(yscrollcommand=sb.set)
        self._dtree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._dcount = tk.Label(tab, text="", font=("Arial", 9), fg="gray")
        self._dcount.pack(padx=10, pady=(0, 5))

    # ══════════════════════════════════════════
    #  ВКЛАДКА 3: ОБУЧЕНИЕ
    # ══════════════════════════════════════════

    def _build_tab_training(self):
        tab = tk.Frame(self._notebook)
        self._notebook.add(tab, text="  Обучение  ")

        top = tk.Frame(tab)
        top.pack(fill=tk.X, padx=10, pady=(10, 5))

        tk.Button(top, text="Обучить модель", command=self._train_model, bg="#9C27B0", fg="white", relief=tk.FLAT, padx=12, pady=4).pack(side=tk.LEFT, padx=(0, 5))
        tk.Button(top, text="Загрузить профиль", command=self._load_profile, relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="Обновить", command=self._refresh_profiles, relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)
        tk.Button(top, text="Удалить", command=self._delete_profile, relief=tk.FLAT, padx=10, pady=4).pack(side=tk.LEFT, padx=5)

        pf = tk.LabelFrame(tab, text="Обученные профили", padx=5, pady=5)
        pf.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        cols = ("name", "accuracy", "f1", "far", "frr", "created")
        self._ptree = ttk.Treeview(pf, columns=cols, show="headings", height=8)
        for c, t, w in [("name", "Профиль", 200), ("accuracy", "Accuracy", 80), ("f1", "F1", 80), ("far", "FAR", 80), ("frr", "FRR", 80), ("created", "Создан", 160)]:
            self._ptree.heading(c, text=t)
            self._ptree.column(c, width=w, anchor=tk.CENTER if c != "name" else tk.W)
        self._ptree.pack(fill=tk.BOTH, expand=True)

        mf = tk.LabelFrame(tab, text="Результат последнего обучения", padx=10, pady=5)
        mf.pack(fill=tk.X, padx=10, pady=(5, 10))
        self._mtxt = tk.Text(mf, height=5, state=tk.DISABLED, font=("Consolas", 9), bg="#f8f8f8")
        self._mtxt.pack(fill=tk.X)

    # ══════════════════════════════════════════
    #  ВКЛАДКА 4: КОНФИГУРАЦИЯ
    # ══════════════════════════════════════════

    def _build_tab_config(self):
        tab = tk.Frame(self._notebook)
        self._notebook.add(tab, text="  Конфигурация  ")

        p = tk.LabelFrame(tab, text="Параметры системы", padx=15, pady=10)
        p.pack(fill=tk.X, padx=15, pady=(15, 10))

        tk.Label(p, text="Интервал проверки (сек):").grid(row=0, column=0, sticky=tk.W, pady=5)
        self._cfg_int = tk.Spinbox(p, from_=5, to=120, increment=5, width=10)
        self._cfg_int.delete(0, tk.END)
        self._cfg_int.insert(0, str(int(MONITOR_CHECK_INTERVAL)))
        self._cfg_int.grid(row=0, column=1, sticky=tk.W, padx=10, pady=5)
        self._cfg_int.bind("<Return>", lambda e: self.root.focus_set())

        tk.Label(p, text="Размер окна анализа (сек):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self._cfg_win = tk.Spinbox(p, from_=10, to=120, increment=5, width=10)
        self._cfg_win.delete(0, tk.END)
        self._cfg_win.insert(0, str(int(FEATURE_WINDOW_SIZE)))
        self._cfg_win.grid(row=1, column=1, sticky=tk.W, padx=10, pady=5)
        self._cfg_win.bind("<Return>", lambda e: self.root.focus_set())

        t = tk.LabelFrame(tab, text="Пороги аномальности", padx=15, pady=10)
        t.pack(fill=tk.X, padx=15, pady=10)

        self._sc_norm = tk.Scale(t, from_=0, to=100, orient=tk.HORIZONTAL, length=350, label="Норма (до):", fg="#4CAF50", command=self._apply_thresholds)
        self._sc_norm.set(int(THRESHOLD_NORMAL * 100))
        self._sc_norm.pack(fill=tk.X, pady=3)

        self._sc_warn = tk.Scale(t, from_=0, to=100, orient=tk.HORIZONTAL, length=350, label="Внимание (до):", fg="#FFC107", command=self._apply_thresholds)
        self._sc_warn.set(int(THRESHOLD_WARNING * 100))
        self._sc_warn.pack(fill=tk.X, pady=3)

        self._sc_alert = tk.Scale(t, from_=0, to=100, orient=tk.HORIZONTAL, length=350, label="Тревога (до):", fg="#FF9800", command=self._apply_thresholds)
        self._sc_alert.set(int(THRESHOLD_ALERT * 100))
        self._sc_alert.pack(fill=tk.X, pady=3)

        tk.Label(t, text="Выше порога тревоги = CRITICAL (блокировка экрана)", font=("Arial", 9), fg="#f44336").pack(anchor=tk.W, pady=(5, 0))

        a = tk.LabelFrame(tab, text="Действия при тревоге", padx=15, pady=10)
        a.pack(fill=tk.X, padx=15, pady=(0, 10))
        self._cfg_lock = tk.BooleanVar(value=True)
        tk.Checkbutton(a, text="Разрешить блокировку экрана при CRITICAL", variable=self._cfg_lock).pack(anchor=tk.W)
        self._cfg_notify = tk.BooleanVar(value=True)
        tk.Checkbutton(a, text="Показывать уведомления при ALERT", variable=self._cfg_notify).pack(anchor=tk.W)

        bottom = tk.Frame(tab)
        bottom.pack(fill=tk.X, padx=15, pady=(0, 15))
        tk.Button(bottom, text="Проверка стабильности", command=self._run_diagnose, bg="#607D8B", fg="white", relief=tk.FLAT, padx=12, pady=4).pack(side=tk.LEFT, padx=5)

    def _apply_thresholds(self, _=None):
        self._threshold_normal = self._sc_norm.get() / 100.0
        self._threshold_warning = self._sc_warn.get() / 100.0
        self._threshold_alert = self._sc_alert.get() / 100.0
        if self._predictor:
            self._predictor.set_thresholds(self._threshold_normal, self._threshold_warning, self._threshold_alert)

    # ══════════════════════════════════════════
    #  ДИАГНОСТИКА
    # ══════════════════════════════════════════

    def _run_diagnose(self):
        import platform as plat

        lines = ["=== Диагностика системы ==="]

        # ОС
        os_name = plat.system()
        if os_name == "Windows":
            lines.append(f"ОС: Windows {plat.version()}")
        elif os_name == "Linux":
            lines.append(f"ОС: Linux {plat.release()}")
        else:
            lines.append(f"ОС: {os_name} {plat.version()}")

        lines.append(f"Python: {sys.version.split()[0]}")
        lines.append(f"Архитектура: {plat.machine()}")

        # Библиотеки
        for lib in ["pynput", "sklearn", "numpy", "pandas", "matplotlib", "joblib", "scipy"]:
            try:
                __import__(lib)
                lines.append(f"  {lib}: OK")
            except ImportError:
                lines.append(f"  {lib}: НЕ УСТАНОВЛЕНА")

        # Папки
        for folder, name in [(RAW_DATA_DIR, "data/raw"), (FEATURES_DIR, "data/features"), (MODELS_DIR, "data/models")]:
            lines.append(f"  {name}: {'OK' if os.path.exists(folder) else 'не найдена'}")

        # Профили
        try:
            from model.profile_manager import ProfileManager
            profiles = ProfileManager(MODELS_DIR).list_profiles()
            lines.append(f"  Профилей: {len(profiles)}")
        except Exception as e:
            lines.append(f"  Профили: ОШИБКА ({e})")

        # Сначала спрашиваем пользователя
        proceed = messagebox.askokcancel(
            "Проверка устройств ввода",
            "Сейчас начнётся проверка клавиатуры и мыши (3 секунды).\n\n"
            "После нажатия OK:\n"
            "- Нажимайте любые клавиши на клавиатуре\n"
            "- Двигайте мышью и кликайте\n\n"
            "Это нужно чтобы программа убедилась что устройства работают."
        )

        if proceed:
            lines.append("")
            lines.append("Проверка устройств ввода (3 сек)...")

            kb_ok, ms_ok, kb_count, ms_count = self._test_input_devices(duration=3.0)

            if kb_ok:
                lines.append(f"  Клавиатура: OK ({kb_count} событий за 3 сек)")
            else:
                lines.append(f"  Клавиатура: НЕТ ДАННЫХ")

            if ms_ok:
                lines.append(f"  Мышь: OK ({ms_count} событий за 3 сек)")
            else:
                lines.append(f"  Мышь: НЕТ ДАННЫХ")

            if not kb_ok or not ms_ok:
                lines.append("")
                lines.append("ВНИМАНИЕ: Устройства не обнаружены:")
                if plat.system() == "Linux":
                    lines.append("  - Wayland не поддерживается pynput")
                    lines.append("  - Используйте X11 или добавьте пользователя в группу input")
                else:
                    lines.append("  - Запустите программу от имени администратора")
        else:
            lines.append("")
            lines.append("Проверка устройств ввода: пропущена")

        lines.append("")
        lines.append("=== Проверка завершена ===")

        # Показываем результат
        top = tk.Toplevel(self.root)
        top.title("Диагностика системы")
        top.geometry("500x450")
        top.attributes("-topmost", True)
        txt = tk.Text(top, font=("Consolas", 10), bg="#f8f8f8", wrap=tk.WORD)
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        txt.insert(tk.END, "\n".join(lines))
        txt.config(state=tk.DISABLED)
        tk.Button(top, text="Закрыть", command=top.destroy, padx=20, pady=5).pack(pady=10)

    def _test_input_devices(self, duration=3.0):
        """Тестирует клавиатуру и мышь реальным захватом."""
        kb_events = []
        ms_events = []

        try:
            from pynput import keyboard, mouse

            def on_key(key):
                kb_events.append(1)

            def on_move(x, y):
                ms_events.append(1)

            def on_click(x, y, button, pressed):
                ms_events.append(1)

            kl = keyboard.Listener(on_press=on_key)
            ml = mouse.Listener(on_move=on_move, on_click=on_click)

            kl.start()
            ml.start()

            _time.sleep(duration)

            kl.stop()
            ml.stop()

        except Exception as e:
            logger.error(f"Ошибка тестирования устройств: {e}")

        kb_ok = len(kb_events) > 0
        ms_ok = len(ms_events) > 0

        return kb_ok, ms_ok, len(kb_events), len(ms_events)

    # ══════════════════════════════════════════
    #  МОНИТОРИНГ
    # ══════════════════════════════════════════

    def _start_monitoring(self):
        if self._monitor_running:
            return

        pn = self._profile_combo.get()
        if not pn:
            messagebox.showinfo("Мониторинг", "Выберите профиль из списка.\nЕсли профилей нет — сначала обучите модель.")
            return

        from model.profile_manager import ProfileManager
        try:
            prof = ProfileManager(MODELS_DIR).load_profile(pn)
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось загрузить профиль: {e}")
            return

        from model.predictor import Predictor
        from monitor.auth_monitor import AuthMonitor
        from monitor.alert_manager import AlertManager

        self._predictor = Predictor(
            model=prof["model"],
            feature_columns=prof["feature_columns"],
            backend=prof.get("backend"),
            scaler=prof.get("scaler"),
            seq_len=prof.get("seq_len"),
            channels=prof.get("channels"),
        )
        self._predictor.set_thresholds(self._threshold_normal, self._threshold_warning, self._threshold_alert)

        ld = os.path.join(DATA_DIR, "logs")
        self._alert_manager = AlertManager(log_dir=ld, on_alert=lambda ev: self.root.after(0, lambda e=ev: self._on_alert(e)), lock_enabled=self._cfg_lock.get())

        iv = float(self._cfg_int.get())
        ws = float(self._cfg_win.get())

        self._auth_monitor = AuthMonitor(predictor=self._predictor, check_interval=iv, window_size=ws, on_check=self._on_check)
        self._auth_monitor.start()
        self._monitor_running = True
        self._score_history.clear()

        self._btn_start.config(state=tk.DISABLED)
        self._btn_stop.config(state=tk.NORMAL)
        self._status_dot.config(fg="#4CAF50")
        self._status_lbl.config(text="Мониторинг", fg="#4CAF50")
        self._d_status.config(text="МОНИТОРИНГ", fg="#4CAF50")
        self._d_detail.config(text=f"профиль: {pn}, интервал: {iv}с")
        self._log(f"Мониторинг запущен (профиль: {pn}, интервал: {iv}с)")

    def _stop_monitoring(self):
        if not self._monitor_running:
            return
        self._auth_monitor.stop()
        self._monitor_running = False
        self._btn_start.config(state=tk.NORMAL)
        self._btn_stop.config(state=tk.DISABLED)
        self._status_dot.config(fg="gray")
        self._status_lbl.config(text="Остановлен", fg="gray")
        self._d_status.config(text="ОСТАНОВЛЕН", fg="gray")
        self._d_detail.config(text="\u2014")
        self._d_input_stats.config(text="KB: \u2014  MS: \u2014", fg="gray")
        self._log("Мониторинг остановлен")

    def _on_check(self, r):
        if not r:
            return
        if self._alert_manager:
            self._alert_manager.process_check(r)
        self.root.after(0, lambda r=r: self._upd_mon(r))

    def _upd_mon(self, r):
        s = r["anomaly_score_smoothed"]
        l = r["label"]
        n_events = r.get("n_events", 0)

        colors = {"normal": "#4CAF50", "warning": "#FFC107", "alert": "#FF9800", "critical": "#f44336"}
        c = colors.get(l, "gray")

        self._d_score.config(text=f"{s:.0%}", fg=c)
        self._d_level.config(text=l.upper())
        self._score_lbl.config(text=f"{s:.0%}", fg=c)
        self._status_dot.config(fg=c)
        self._d_status.config(text=l.upper(), fg=c)

        # Статистика устройств ввода
        kb_ev = r.get("keyboard_events", 0)
        ms_ev = r.get("mouse_events", 0)
        total = kb_ev + ms_ev
        if total > 0:
            kb_pct = kb_ev * 100 // total
            ms_pct = 100 - kb_pct
            self._d_input_stats.config(text=f"KB: {kb_ev} ({kb_pct}%)  MS: {ms_ev} ({ms_pct}%)", fg="#333")
            status_parts = []
            if kb_ev == 0:
                status_parts.append("Клавиатура: НЕТ ДАННЫХ")
            if ms_ev == 0:
                status_parts.append("Мышь: НЕТ ДАННЫХ")
            self._d_input_detail.config(text=" | ".join(status_parts) if status_parts else "Оба устройства активны", fg="#f44336" if status_parts else "gray")
        else:
            self._d_input_stats.config(text=f"Событий: {n_events}", fg="gray")
            self._d_input_detail.config(text="Мало данных", fg="#FF9800")

        self._score_history.append(s)
        if len(self._score_history) > self._max_history:
            self._score_history.pop(0)
        self._draw_chart()
        self._log(f"[{l.upper()}] Score: {s:.1%} \u2014 KB:{kb_ev} MS:{ms_ev} (всего: {n_events})")

        # Уведомление ПОВЕРХ всех окон при ALERT/CRITICAL
        if l == "alert" and self._cfg_notify.get():
            self.root.attributes("-topmost", True)
            self.root.after(3000, lambda: self.root.attributes("-topmost", False))
        elif l == "critical":
            self.root.attributes("-topmost", True)
            self.root.after(5000, lambda: self.root.attributes("-topmost", False))

    def _on_alert(self, ev):
        action = ev.get("action_taken", "")
        if action and action not in ("log", "log_warning"):
            self._log(f"  -> Действие: {action}")

    def _draw_chart(self):
        c = self._chart
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 50 or h < 50 or not self._score_history:
            return
        pad = 40
        for thr, col, nm in [(self._threshold_normal, "#4CAF50", f"{int(self._threshold_normal*100)}%"), (self._threshold_warning, "#FFC107", f"{int(self._threshold_warning*100)}%"), (self._threshold_alert, "#FF9800", f"{int(self._threshold_alert*100)}%")]:
            y = h - pad - (h - 2 * pad) * thr
            c.create_line(pad, y, w - 10, y, fill=col, dash=(4, 4))
            c.create_text(pad - 5, y, text=nm, anchor=tk.E, fill=col, font=("Arial", 7))
        n = len(self._score_history)
        if n < 2:
            return
        pts = [(pad + (w - pad - 10) * i / max(n - 1, 1), h - pad - (h - 2 * pad) * min(s, 1.0)) for i, s in enumerate(self._score_history)]
        for i in range(1, len(pts)):
            s = self._score_history[i]
            cl = "#4CAF50" if s < self._threshold_normal else "#FFC107" if s < self._threshold_warning else "#FF9800" if s < self._threshold_alert else "#f44336"
            c.create_line(pts[i-1][0], pts[i-1][1], pts[i][0], pts[i][1], fill=cl, width=2)
        for i, (x, y) in enumerate(pts):
            s = self._score_history[i]
            cl = "#4CAF50" if s < self._threshold_normal else "#FFC107" if s < self._threshold_warning else "#FF9800" if s < self._threshold_alert else "#f44336"
            c.create_oval(x - 3, y - 3, x + 3, y + 3, fill=cl, outline="")
        c.create_line(pad, pad, pad, h - pad, fill="#999")
        c.create_line(pad, h - pad, w - 10, h - pad, fill="#999")
        c.create_text(pad - 5, h - pad, text="0%", anchor=tk.E, fill="#888", font=("Arial", 7))
        c.create_text(pad - 5, pad, text="100%", anchor=tk.E, fill="#888", font=("Arial", 7))

    # ══════════════════════════════════════════
    #  СБОР ДАННЫХ
    # ══════════════════════════════════════════

    def _start_collection(self):
        if self._collection_active:
            messagebox.showinfo("Сбор", "Сбор уже активен")
            return

        # 3 диалога: фамилия → роль → длительность
        name = simpledialog.askstring("Сбор данных", "Введите фамилию пользователя:")
        if not name:
            return
        is_imp = messagebox.askyesno("Роль", f"'{name}' \u2014 злоумышленник?\n\nДа \u2014 impostor\nНет \u2014 легитимный")
        dur_str = simpledialog.askstring("Длительность", "Длительность записи (минут):", initialvalue="10")
        if not dur_str:
            return
        try:
            dur = int(dur_str)
        except ValueError:
            messagebox.showerror("Ошибка", "Введите число")
            return

        from collector.session_manager import SessionManager
        self._session_manager = SessionManager(data_dir=RAW_DATA_DIR)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        role = "impostor" if is_imp else "user"
        fn = f"raw_data_{role}_{name}_{ts}"
        self._session_manager.start_session(filename=fn)
        self._collection_active = True

        rt = "злоумышленник" if is_imp else "легитимный"
        self._log(f"Сбор начат: {name} ({rt}), {dur} мин")
        self._collect_st.config(text=f"Запись: {name} ({rt})...", fg="#2196F3")
        self._collection_timer = self.root.after(dur * 60 * 1000, self._stop_collection)
        self._upd_coll()

    def _stop_collection(self):
        if not self._collection_active:
            return
        if self._collection_timer:
            self.root.after_cancel(self._collection_timer)
            self._collection_timer = None
        self._collection_active = False
        st = self._session_manager.stop_session()
        self._log(f"Сбор завершён: {st['total_events']} событий за {st['elapsed_formatted']}")
        self._collect_st.config(text=f"Завершено: {st['total_events']} событий", fg="gray")
        self._refresh_data_list()

    def _upd_coll(self):
        if not self._collection_active:
            return
        st = self._session_manager.stats
        self._collect_st.config(text=f"Запись [{st['elapsed_formatted']}] \u2014 событий: {st['total_events']} (KB:{st['keyboard_events']} MS:{st['mouse_events']})", fg="#2196F3")
        self.root.after(1000, self._upd_coll)

    def _extract_all(self):
        self._log("Извлечение признаков из всех файлов...")
        def do():
            try:
                from features.feature_pipeline import FeaturePipeline
                import pandas as pd
                pipe = FeaturePipeline(window_size=float(self._cfg_win.get()), window_overlap=float(self._cfg_win.get()) / 2)
                if not os.path.exists(RAW_DATA_DIR):
                    self.root.after(0, lambda: self._log("Папка data/raw/ не найдена"))
                    return
                files = sorted([os.path.join(RAW_DATA_DIR, f) for f in os.listdir(RAW_DATA_DIR) if f.startswith("raw_data_") and f.endswith(".csv")])
                total = 0
                for fp in files:
                    try:
                        out = pipe.process_file_and_save(fp, FEATURES_DIR)
                        df = pd.read_csv(out)
                        total += len(df)
                        fn = os.path.basename(fp)
                        ft = "СВОЙ" if "_user_" in fn else "ЧУЖОЙ"
                        self.root.after(0, lambda f=fn, t=ft, n=len(df): self._log(f"  [{t}] {f} -> {n} окон"))
                    except Exception as e:
                        self.root.after(0, lambda f=os.path.basename(fp), err=e: self._log(f"  [ОШИБКА] {f}: {err}"))
                self.root.after(0, lambda: self._log(f"Извлечение завершено: {len(files)} файлов, {total} окон"))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Ошибка", str(e)))
        threading.Thread(target=do, daemon=True).start()

    def _delete_data(self):
        sel = self._dtree.selection()
        if not sel:
            return
        fn = self._dtree.item(sel[0])["values"][0]
        if messagebox.askyesno("Удаление", f"Удалить {fn}?"):
            try:
                os.remove(os.path.join(RAW_DATA_DIR, fn))
            except:
                pass
            self._refresh_data_list()

    def _refresh_data_list(self):
        for i in self._dtree.get_children():
            self._dtree.delete(i)
        if not os.path.exists(RAW_DATA_DIR):
            self._dcount.config(text="")
            return
        files = sorted([f for f in os.listdir(RAW_DATA_DIR) if f.endswith(".csv")])
        for fn in files:
            fp = os.path.join(RAW_DATA_DIR, fn)
            sz = os.path.getsize(fp) // 1024
            ft = "СВОЙ" if "_user_" in fn else "ЧУЖОЙ" if "_impostor_" in fn else "?"
            cr = datetime.fromtimestamp(os.path.getmtime(fp)).strftime("%Y-%m-%d %H:%M")
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    ev = sum(1 for _ in f) - 1
            except:
                ev = "?"
            self._dtree.insert("", tk.END, values=(fn, ft, ev, f"{sz} КБ", cr))
        self._dcount.config(text=f"Файлов: {len(files)}")

    # ══════════════════════════════════════════
    #  ОБУЧЕНИЕ
    # ══════════════════════════════════════════

    def _train_model(self):
        user = simpledialog.askstring("Обучение", "Введите фамилию легитимного пользователя:")
        if not user:
            return
        self._log(f"Обучение модели для: {user}...")
        def do():
            try:
                from model.real_data_trainer import RealDataTrainer, prepare_datasets
                from model.profile_manager import ProfileManager
                from model.metrics_viz import generate_all_charts
                ldf, idfs, ins = prepare_datasets(raw_data_dir=RAW_DATA_DIR, features_dir=FEATURES_DIR, legitimate_user=user, window_size=float(self._cfg_win.get()), window_overlap=float(self._cfg_win.get()) / 2)
                if ldf is None or ldf.empty:
                    self.root.after(0, lambda: messagebox.showinfo("Обучение", f"Данные '{user}' не найдены"))
                    return
                if not idfs:
                    self.root.after(0, lambda: messagebox.showinfo("Обучение", "Данные злоумышленников не найдены"))
                    return
                tr = RealDataTrainer(n_estimators=RF_N_ESTIMATORS, max_depth=RF_MAX_DEPTH, random_state=RF_RANDOM_STATE)
                m = tr.train(ldf, idfs)
                cd = os.path.join(MODELS_DIR, "charts")
                Xt, yt = tr.train_data
                if Xt is not None:
                    generate_all_charts(model=tr.model, X_train=Xt, y_train=yt, feature_names=tr.feature_columns, output_dir=cd, show=False)
                ProfileManager(MODELS_DIR).save_profile(model=tr.model, normalizer=None, feature_columns=tr.feature_columns, metrics=m, profile_name=f"user_{user}")
                def upd():
                    self._log(f"Модель обучена: Acc={m['accuracy']:.3f} F1={m['f1']:.3f} FAR={m.get('far', 0):.3f} FRR={m.get('frr', 0):.3f}")
                    self._show_met(m)
                    self._refresh_profiles()
                    self._refresh_profile_combo()
                self.root.after(0, upd)
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Ошибка", str(e)))
        threading.Thread(target=do, daemon=True).start()

    def _load_profile(self):
        sel = self._ptree.selection()
        if not sel:
            messagebox.showinfo("Обучение", "Выберите профиль из списка")
            return
        nm = self._ptree.item(sel[0])["values"][0]
        self._profile_combo.set(nm)
        self._log(f"Профиль выбран: {nm}")

    def _delete_profile(self):
        sel = self._ptree.selection()
        if not sel:
            return
        nm = self._ptree.item(sel[0])["values"][0]
        if messagebox.askyesno("Удаление", f"Удалить {nm}?"):
            from model.profile_manager import ProfileManager
            ProfileManager(MODELS_DIR).delete_profile(nm)
            self._refresh_profiles()
            self._refresh_profile_combo()

    def _refresh_profiles(self):
        for i in self._ptree.get_children():
            self._ptree.delete(i)
        from model.profile_manager import ProfileManager
        for p in ProfileManager(MODELS_DIR).list_profiles():
            self._ptree.insert("", tk.END, values=(p["name"], f"{p['accuracy']:.3f}" if p["accuracy"] else "\u2014", f"{p['f1']:.3f}" if p["f1"] else "\u2014", f"{p['far']:.3f}" if p.get("far") else "\u2014", f"{p['frr']:.3f}" if p.get("frr") else "\u2014", p["created_at"][:19] if p.get("created_at") else ""))

    def _refresh_profile_combo(self):
        from model.profile_manager import ProfileManager
        profiles = ProfileManager(MODELS_DIR).list_profiles()
        names = [p["name"] for p in profiles]
        self._profile_combo["values"] = names
        if names:
            self._profile_combo.set(names[-1])

    def _show_met(self, m):
        self._mtxt.config(state=tk.NORMAL)
        self._mtxt.delete("1.0", tk.END)
        self._mtxt.insert(tk.END, f"Accuracy: {m['accuracy']:.3f}   Precision: {m['precision']:.3f}   Recall: {m['recall']:.3f}   F1: {m['f1']:.3f}\nFAR: {m.get('far', 0):.3f}   FRR: {m.get('frr', 0):.3f}   Время: {m['training_time_sec']:.1f}с\n")
        if "top_features" in m:
            self._mtxt.insert(tk.END, "Важные признаки: ")
            for f in m["top_features"][:5]:
                self._mtxt.insert(tk.END, f"{f['name']}({f['importance']:.3f}) ")
        self._mtxt.config(state=tk.DISABLED)

    # ══════════════════════════════════════════
    #  УТИЛИТЫ
    # ══════════════════════════════════════════

    def _log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_text.config(state=tk.NORMAL)
        self._log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self._log_text.see(tk.END)
        self._log_text.config(state=tk.DISABLED)

    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        if self._monitor_running:
            self._stop_monitoring()
        if self._collection_active:
            self._stop_collection()
        self.root.destroy()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    MainWindow().run()

if __name__ == "__main__":
    main()
