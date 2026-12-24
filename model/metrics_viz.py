"""
Визуализация метрик модели.

Генерирует графики:
  - ROC-кривая
  - Confusion Matrix
  - Feature Importance (топ-20)
  - Распределение anomaly scores

Графики можно показать в GUI или сохранить в файл.
"""

import os
import numpy as np
import matplotlib
# matplotlib.use("TkAgg")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from typing import Optional, List, Dict


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Figure:
    """
    Строит ROC-кривую.

    Args:
        y_true: истинные метки (0/1)
        y_scores: предсказанные вероятности класса 1
        save_path: путь для сохранения (если нужно)
        show: показать окно
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color="#2196F3", lw=2, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Случайный классификатор")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#2196F3")

    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel("False Positive Rate (FAR)", fontsize=11)
    ax.set_ylabel("True Positive Rate (1 - FRR)", fontsize=11)
    ax.set_title("ROC-кривая модели аутентификации", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Figure:
    """Строит матрицу ошибок."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Чужой", "Свой"],
    )
    disp.plot(ax=ax, cmap="Blues", values_format="d")

    ax.set_title("Матрица ошибок (Confusion Matrix)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Предсказание модели", fontsize=11)
    ax.set_ylabel("Истинное значение", fontsize=11)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    top_n: int = 20,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Figure:
    """Строит график важности признаков."""
    # Сортируем по важности
    indices = np.argsort(importances)[::-1][:top_n]
    top_names = [feature_names[i] for i in indices]
    top_values = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = []
    for name in top_names:
        if name.startswith("kb_"):
            colors.append("#9C27B0")  # Фиолетовый — клавиатура
        elif name.startswith("ms_"):
            colors.append("#2196F3")  # Синий — мышь
        else:
            colors.append("#FF9800")  # Оранжевый — комбинированные

    bars = ax.barh(range(len(top_names)), top_values, color=colors, height=0.7)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Важность признака", fontsize=11)
    ax.set_title(f"Топ-{top_n} важных признаков", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    # Легенда
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#9C27B0", label="Клавиатура"),
        Patch(facecolor="#2196F3", label="Мышь"),
        Patch(facecolor="#FF9800", label="Комбинированные"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=9)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_score_distribution(
    legitimate_scores: List[float],
    impostor_scores: List[float],
    threshold: float = 0.5,
    save_path: Optional[str] = None,
    show: bool = True,
) -> Figure:
    """Строит распределение anomaly scores для своих и чужих."""
    fig, ax = plt.subplots(figsize=(8, 5))

    if legitimate_scores:
        ax.hist(
            legitimate_scores, bins=20, alpha=0.6, color="#4CAF50",
            label=f"Легитимный пользователь (n={len(legitimate_scores)})",
            density=True, edgecolor="white",
        )

    if impostor_scores:
        ax.hist(
            impostor_scores, bins=20, alpha=0.6, color="#f44336",
            label=f"Злоумышленник (n={len(impostor_scores)})",
            density=True, edgecolor="white",
        )

    ax.axvline(x=threshold, color="#FF9800", linestyle="--", lw=2, label=f"Порог ({threshold:.0%})")

    ax.set_xlabel("Anomaly Score", fontsize=11)
    ax.set_ylabel("Плотность", fontsize=11)
    ax.set_title("Распределение оценок аномальности", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_monitoring_timeline(
    timestamps: List[float],
    scores: List[float],
    labels: List[str],
    save_path: Optional[str] = None,
    show: bool = True,
) -> Figure:
    """Строит таймлайн мониторинга."""
    from datetime import datetime

    fig, ax = plt.subplots(figsize=(12, 5))

    times = [datetime.fromtimestamp(t) for t in timestamps]

    color_map = {
        "normal": "#4CAF50",
        "warning": "#FFC107",
        "alert": "#FF9800",
        "critical": "#f44336",
    }
    colors = [color_map.get(l, "gray") for l in labels]

    ax.scatter(times, scores, c=colors, s=40, zorder=3)
    ax.plot(times, scores, color="#888", lw=1, alpha=0.5, zorder=2)

    # Пороговые линии
    ax.axhline(y=0.30, color="#4CAF50", linestyle="--", alpha=0.5, label="Норма (30%)")
    ax.axhline(y=0.60, color="#FFC107", linestyle="--", alpha=0.5, label="Внимание (60%)")
    ax.axhline(y=0.85, color="#f44336", linestyle="--", alpha=0.5, label="Блокировка (85%)")

    ax.set_ylim([0, 1.05])
    ax.set_xlabel("Время", fontsize=11)
    ax.set_ylabel("Anomaly Score", fontsize=11)
    ax.set_title("Таймлайн мониторинга", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.autofmt_xdate()
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def generate_all_charts(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    output_dir: str,
    show: bool = False,
) -> List[str]:
    """
    Генерирует все графики и сохраняет в директорию.

    Returns:
        Список путей к сохранённым файлам
    """
    os.makedirs(output_dir, exist_ok=True)
    saved_files = []

    # 1. ROC-кривая
    y_proba = model.predict_proba(X_train)
    classes = list(model.classes_)
    legit_idx = classes.index(1) if 1 in classes else 0
    y_scores = y_proba[:, legit_idx]

    path = os.path.join(output_dir, "roc_curve.png")
    plot_roc_curve(y_train, y_scores, save_path=path, show=show)
    saved_files.append(path)

    # 2. Confusion Matrix
    y_pred = model.predict(X_train)
    path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(y_train, y_pred, save_path=path, show=show)
    saved_files.append(path)

    # 3. Feature Importance
    path = os.path.join(output_dir, "feature_importance.png")
    plot_feature_importance(
        feature_names, model.feature_importances_,
        save_path=path, show=show,
    )
    saved_files.append(path)

    # 4. Score Distribution
    legit_scores = 1.0 - y_proba[y_train == 1, legit_idx]
    impostor_scores = 1.0 - y_proba[y_train == 0, legit_idx]
    path = os.path.join(output_dir, "score_distribution.png")
    plot_score_distribution(
        legit_scores.tolist(), impostor_scores.tolist(),
        save_path=path, show=show,
    )
    saved_files.append(path)

    return saved_files
