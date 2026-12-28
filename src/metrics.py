"""Regresyon ve tahmin doğruluk metrikleri (numpy ile sıfırdan)."""

from __future__ import annotations

import numpy as np


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) < 2:
        return float("nan")
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot <= 0.0:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(yt[mask] - yp[mask])))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Yüzde cinsinden ortalama mutlak yüzde hata (0-100+)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp) & (np.abs(yt) > 1e-12)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0)


def within_band_pct(y_true: np.ndarray, y_pred: np.ndarray, band_pct: float = 15.0) -> float:
    """Tahminlerin gerçek değere göre ±band_pct içinde kalan yüzdesi."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp) & (np.abs(yt) > 1e-12)
    if not np.any(mask):
        return float("nan")
    rel_err = np.abs((yp[mask] - yt[mask]) / yt[mask]) * 100.0
    return float(np.mean(rel_err <= band_pct) * 100.0)


def accuracy_from_mape(mape_value: float) -> float:
    """Doğruluk oranı = clip(100 - MAPE, 0, 100)."""
    if not np.isfinite(mape_value):
        return float("nan")
    return float(np.clip(100.0 - mape_value, 0.0, 100.0))


def compute_log_and_linear_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    band_pct: float = 15.0,
) -> dict[str, float]:
    """Hem log(T) hem T = exp(log T) ölçeğinde tüm metrikleri hesaplar."""
    yt_log = np.asarray(y_true_log, dtype=float)
    yp_log = np.asarray(y_pred_log, dtype=float)
    yp_log_safe = np.clip(yp_log, -50.0, 50.0)

    yt = np.exp(yt_log)
    yp = np.exp(yp_log_safe)

    mape_t = mape(yt, yp)
    return {
        "r2_log": r2_score(yt_log, yp_log_safe),
        "rmse_log": rmse(yt_log, yp_log_safe),
        "mae_log": mae(yt_log, yp_log_safe),
        "r2_T": r2_score(yt, yp),
        "rmse_T": rmse(yt, yp),
        "mae_T": mae(yt, yp),
        "mape_T": mape_t,
        "within_15_pct": within_band_pct(yt, yp, band_pct=band_pct),
        "accuracy_pct": accuracy_from_mape(mape_t),
    }
