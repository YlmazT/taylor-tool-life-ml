"""NumPy ile sıfırdan Gradient Descent (GD, Momentum, Adam), Ridge kapalı form, CV ve teşhis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd

from src.metrics import compute_log_and_linear_metrics, rmse as rmse_fn
from src.taylor import D0_REF, F0_REF, TOOL_KEYS

FEATURE_NAMES_DEG1: tuple[str, ...] = ("ln(V)", "ln(f/f0)", "ln(d/d0)")
FEATURE_NAMES_DEG2: tuple[str, ...] = (
    "ln(V)",
    "ln(f/f0)",
    "ln(d/d0)",
    "ln(V)²",
    "ln(f/f0)²",
    "ln(d/d0)²",
    "ln(V)·ln(f/f0)",
    "ln(V)·ln(d/d0)",
    "ln(f/f0)·ln(d/d0)",
)


def build_features(
    V: np.ndarray | float,
    f: np.ndarray | float,
    d: np.ndarray | float,
    degree: int = 1,
    f0: float = F0_REF,
    d0: float = D0_REF,
) -> np.ndarray:
    """Taylor log-özellik matrisini oluşturur (degree=1 -> 3 özellik, degree=2 -> 9 özellik)."""
    v_arr = np.atleast_1d(np.asarray(V, dtype=float))
    f_arr = np.atleast_1d(np.asarray(f, dtype=float))
    d_arr = np.atleast_1d(np.asarray(d, dtype=float))
    x0 = np.log(v_arr)
    x1 = np.log(f_arr / f0)
    x2 = np.log(d_arr / d0)
    base = np.column_stack([x0, x1, x2])
    if degree == 1:
        return base
    if degree == 2:
        quad = np.column_stack(
            [
                x0 * x0,
                x1 * x1,
                x2 * x2,
                x0 * x1,
                x0 * x2,
                x1 * x2,
            ]
        )
        return np.hstack([base, quad])
    raise ValueError("degree yalnızca 1 veya 2 olabilir.")


def feature_names(degree: int) -> tuple[str, ...]:
    if degree == 1:
        return FEATURE_NAMES_DEG1
    if degree == 2:
        return FEATURE_NAMES_DEG2
    raise ValueError("degree yalnızca 1 veya 2 olabilir.")


class StandardScaler:
    """Yalnızca eğitim verisinden ortalama ve standart sapma öğrenen ölçekleyici."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.std_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler henüz fit edilmedi.")
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class GDRegressor:
    """Sıfırdan NumPy doğrusal regresyon modeli (GD / Momentum / Adam + L2 + Early Stopping).

    Kayıp fonksiyonu: L = 0.5 * MSE + 0.5 * l2 * ||w||^2  (bias cezalandırılmaz)
    """

    def __init__(
        self,
        lr: float = 0.05,
        epochs: int = 3000,
        l2: float = 1e-3,
        optimizer: str = "Adam",
        batch_size: int | None = None,
        lr_decay: float = 1e-3,
        patience: int = 100,
        degree: int = 1,
        use_scaler: bool = True,
        early_stopping: bool = True,
        seed: int = 42,
    ) -> None:
        if optimizer not in {"GD", "Momentum", "Adam"}:
            raise ValueError(f"Desteklenmeyen optimizer: {optimizer}")
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.l2 = float(l2)
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.lr_decay = float(lr_decay)
        self.patience = int(patience)
        self.degree = int(degree)
        self.use_scaler = bool(use_scaler)
        self.early_stopping = bool(early_stopping)
        self.seed = int(seed)

        self.scaler = StandardScaler()
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.best_epoch_: int = 0
        self.stopped_early_: bool = False
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    def _loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        err = X @ w + b - y
        if not np.all(np.isfinite(err)):
            return float("inf")
        mse = float(np.mean(err * err))
        reg = 0.5 * self.l2 * float(np.dot(w, w))
        return 0.5 * mse + reg

    def _data_loss(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
        err = X @ w + b - y
        if not np.all(np.isfinite(err)):
            return float("inf")
        return 0.5 * float(np.mean(err * err))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "GDRegressor":
        rng = np.random.default_rng(self.seed)
        Xtr_raw = np.asarray(X_train, dtype=float)
        ytr = np.asarray(y_train, dtype=float)

        if self.use_scaler:
            Xtr = self.scaler.fit_transform(Xtr_raw)
            Xva = self.scaler.transform(X_val) if X_val is not None and len(X_val) > 0 else None
        else:
            Xtr = Xtr_raw.copy()
            Xva = np.asarray(X_val, dtype=float) if X_val is not None and len(X_val) > 0 else None

        yva = np.asarray(y_val, dtype=float) if y_val is not None and len(y_val) > 0 else None
        has_val = Xva is not None and yva is not None

        n_samples, n_features = Xtr.shape
        w = np.zeros(n_features, dtype=float)
        b = float(np.mean(ytr)) if self.use_scaler else 0.0

        # Optimizer durumları
        v_w = np.zeros(n_features, dtype=float)
        v_b = 0.0
        m_w = np.zeros(n_features, dtype=float)
        m_b = 0.0
        s_w = np.zeros(n_features, dtype=float)
        s_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        momentum = 0.9
        step = 0

        best_loss = float("inf")
        best_w = w.copy()
        best_b = b
        best_epoch = 0
        no_improve = 0
        min_delta = 1e-9

        train_hist: list[float] = []
        val_hist: list[float] = []

        use_minibatch = self.batch_size is not None and 0 < self.batch_size < n_samples

        for epoch in range(self.epochs):
            lr_t = self.lr / (1.0 + self.lr_decay * epoch)

            if use_minibatch:
                perm = rng.permutation(n_samples)
                batches = [
                    perm[i : i + self.batch_size]
                    for i in range(0, n_samples, self.batch_size)
                ]
            else:
                batches = [np.arange(n_samples)]

            diverged = False
            for idx in batches:
                Xb = Xtr[idx]
                yb = ytr[idx]
                nb = float(len(idx))
                err = Xb @ w + b - yb
                if not np.all(np.isfinite(err)) or np.max(np.abs(err)) > 1e12:
                    diverged = True
                    break

                gw = (Xb.T @ err) / nb + self.l2 * w
                gb = float(np.mean(err))

                if self.optimizer == "GD":
                    w = w - lr_t * gw
                    b = b - lr_t * gb
                elif self.optimizer == "Momentum":
                    v_w = momentum * v_w - lr_t * gw
                    v_b = momentum * v_b - lr_t * gb
                    w = w + v_w
                    b = b + v_b
                else:  # Adam
                    step += 1
                    m_w = beta1 * m_w + (1.0 - beta1) * gw
                    m_b = beta1 * m_b + (1.0 - beta1) * gb
                    s_w = beta2 * s_w + (1.0 - beta2) * (gw * gw)
                    s_b = beta2 * s_b + (1.0 - beta2) * (gb * gb)
                    m_w_hat = m_w / (1.0 - beta1**step)
                    m_b_hat = m_b / (1.0 - beta1**step)
                    s_w_hat = s_w / (1.0 - beta2**step)
                    s_b_hat = s_b / (1.0 - beta2**step)
                    w = w - lr_t * m_w_hat / (np.sqrt(s_w_hat) + eps)
                    b = b - lr_t * m_b_hat / (np.sqrt(s_b_hat) + eps)

            tr_loss = self._loss(Xtr, ytr, w, b)
            va_loss = self._data_loss(Xva, yva, w, b) if has_val else tr_loss
            train_hist.append(tr_loss)
            val_hist.append(va_loss)

            if diverged or not np.isfinite(tr_loss):
                self.stopped_early_ = True
                break

            monitor = va_loss if has_val else tr_loss
            if monitor < best_loss - min_delta:
                best_loss = monitor
                best_w = w.copy()
                best_b = float(b)
                best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1

            if self.early_stopping and no_improve >= self.patience:
                self.stopped_early_ = True
                break

        if self.early_stopping and np.isfinite(best_loss):
            self.w_ = best_w
            self.b_ = best_b
            self.best_epoch_ = best_epoch
        else:
            self.w_ = w
            self.b_ = float(b)
            self.best_epoch_ = max(len(train_hist) - 1, 0)

        self.history_ = {"train_loss": train_hist, "val_loss": val_hist}
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w_ is None:
            raise RuntimeError("Model henüz eğitilmedi.")
        X_arr = np.asarray(X, dtype=float)
        X_in = self.scaler.transform(X_arr) if self.use_scaler else X_arr
        return X_in @ self.w_ + self.b_

    def predict_raw(self, V: np.ndarray | float, f: np.ndarray | float, d: np.ndarray | float) -> np.ndarray:
        """Doğrudan V, f, d girdilerinden log(T) tahmini döndürür."""
        X = build_features(V, f, d, degree=self.degree)
        return self.predict(X)

    def raw_coefficients(self) -> tuple[np.ndarray, float]:
        """Ölçeklemeyi geri alarak ham log-özellik uzayındaki (w_raw, b_raw) katsayılarını döndürür."""
        if self.w_ is None:
            raise RuntimeError("Model henüz eğitilmedi.")
        if self.use_scaler and self.scaler.mean_ is not None and self.scaler.std_ is not None:
            w_raw = self.w_ / self.scaler.std_
            b_raw = self.b_ - float(np.sum(self.w_ * self.scaler.mean_ / self.scaler.std_))
            return w_raw, float(b_raw)
        return self.w_.copy(), float(self.b_)


def ridge_closed_form(X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> tuple[np.ndarray, float]:
    """Ölçeklenmiş (veya ham) X üzerinde bias cezalandırmayan Ridge kapalı form çözümü.

    0.5 * (1/N) * ||X w + b - y||^2 + 0.5 * l2 * ||w||^2 denkleminin tam çözümü:
    (X^T X / N + l2 * I) w = X^T (y - mean(y)) / N  (merkezlenmiş X için).
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n_samples, n_features = X_arr.shape
    x_mean = np.mean(X_arr, axis=0)
    y_mean = float(np.mean(y_arr))
    Xc = X_arr - x_mean
    yc = y_arr - y_mean
    A = (Xc.T @ Xc) / float(n_samples) + float(l2) * np.eye(n_features)
    rhs = (Xc.T @ yc) / float(n_samples)
    w = np.linalg.solve(A, rhs)
    b = y_mean - float(x_mean @ w)
    return w, float(b)


def taylor_params_from_model(model: GDRegressor) -> dict[str, float] | None:
    """degree=1 modelin ham katsayılarından Taylor parametrelerini (n, C, a, b) çözer.

    ln(T) = beta0 + beta1*ln(V) + beta2*ln(f/f0) + beta3*ln(d/d0)
    -> n = -1/beta1, a = beta2/beta1, b = beta3/beta1, C = exp(beta0 * n)
    """
    if model.degree != 1 or model.w_ is None:
        return None
    w_raw, b_raw = model.raw_coefficients()
    beta1, beta2, beta3 = float(w_raw[0]), float(w_raw[1]), float(w_raw[2])
    if abs(beta1) < 1e-12 or not np.isfinite(beta1):
        return None
    n = -1.0 / beta1
    a = beta2 / beta1
    b = beta3 / beta1
    c_log = b_raw * n
    C = float(np.exp(np.clip(c_log, -50.0, 50.0)))
    return {"n": float(n), "C": C, "a": float(a), "b": float(b)}


def split_per_tool(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Her takım için veriyi ayrı ayrı train / val / test olarak böler."""
    rng = np.random.default_rng(int(seed))
    splits: dict[str, dict[str, pd.DataFrame]] = {}
    for tool_key in TOOL_KEYS:
        sub = df[df["tool"] == tool_key].reset_index(drop=True)
        n = len(sub)
        if n == 0:
            splits[tool_key] = {"train": sub, "val": sub, "test": sub}
            continue
        idx = rng.permutation(n)
        if n < 10:
            n_val = max(1, n // 5)
            n_test = max(1, n // 5)
            n_train = max(1, n - n_val - n_test)
        else:
            n_train = int(round(n * train_frac))
            n_val = int(round(n * val_frac))
            n_test = n - n_train - n_val
            if n_val < 1:
                n_val = 1
                n_train -= 1
            if n_test < 1:
                n_test = 1
                n_train -= 1

        tr_idx = idx[:n_train]
        va_idx = idx[n_train : n_train + n_val]
        te_idx = idx[n_train + n_val :]
        splits[tool_key] = {
            "train": sub.iloc[tr_idx].reset_index(drop=True),
            "val": sub.iloc[va_idx].reset_index(drop=True),
            "test": sub.iloc[te_idx].reset_index(drop=True),
        }
    return splits


def kfold_cv(
    df_tool: pd.DataFrame,
    degree: int = 1,
    l2: float = 1e-3,
    k: int = 5,
    lr: float = 0.05,
    epochs: int = 2000,
    patience: int = 120,
    seed: int = 42,
) -> tuple[float, float]:
    """Tam batch Adam ile k-katlı çapraz doğrulama (log-RMSE ortalama ve std)."""
    n = len(df_tool)
    if n < 4:
        return float("nan"), float("nan")
    k_eff = min(k, n)
    rng = np.random.default_rng(int(seed))
    idx = rng.permutation(n)
    folds = np.array_split(idx, k_eff)

    X_all = build_features(df_tool["V"].to_numpy(), df_tool["f"].to_numpy(), df_tool["d"].to_numpy(), degree=degree)
    y_all = np.log(df_tool["T"].to_numpy(dtype=float))

    scores: list[float] = []
    for i in range(k_eff):
        va_idx = folds[i]
        tr_idx = np.concatenate([folds[j] for j in range(k_eff) if j != i])
        model = GDRegressor(
            lr=lr,
            epochs=epochs,
            l2=l2,
            optimizer="Adam",
            batch_size=None,
            lr_decay=1e-3,
            patience=patience,
            degree=degree,
            use_scaler=True,
            early_stopping=True,
            seed=seed + i,
        )
        model.fit(X_all[tr_idx], y_all[tr_idx], X_all[va_idx], y_all[va_idx])
        pred = model.predict(X_all[va_idx])
        scores.append(rmse_fn(y_all[va_idx], pred))

    arr = np.asarray(scores, dtype=float)
    return float(np.mean(arr)), float(np.std(arr))


def auto_tune(
    df_tool: pd.DataFrame,
    k: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """degree in {1, 2} x l2 ızgarasını tarar; 1-SE kuralıyla sadelik (degree=1) tercih eder."""
    l2_grid = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    rows: list[dict[str, float | int]] = []
    for deg in (1, 2):
        for l2 in l2_grid:
            mean_rmse, std_rmse = kfold_cv(df_tool, degree=deg, l2=l2, k=k, seed=seed)
            rows.append(
                {
                    "degree": deg,
                    "l2": l2,
                    "cv_rmse_mean": mean_rmse,
                    "cv_rmse_std": std_rmse,
                    "cv_se": std_rmse / np.sqrt(max(k, 1)),
                }
            )
    results_df = pd.DataFrame(rows)
    best_deg1 = results_df[results_df["degree"] == 1].sort_values("cv_rmse_mean").iloc[0]
    best_deg2 = results_df[results_df["degree"] == 2].sort_values("cv_rmse_mean").iloc[0]

    # 1-SE kuralı: degree=2, degree=1'in (en iyi - 1*SE) sınırından daha iyi değilse degree=1 seç
    if float(best_deg2["cv_rmse_mean"]) >= float(best_deg1["cv_rmse_mean"] - best_deg1["cv_se"]):
        chosen = best_deg1
        rule_note = "1-SE kuralı: degree=2 anlamlı üstünlük sağlamadığı için daha sade olan degree=1 seçildi."
    else:
        chosen = best_deg2
        rule_note = "degree=2, degree=1'in 1-SE sınırının ötesinde daha düşük CV RMSE verdi."

    return {
        "best_degree": int(chosen["degree"]),
        "best_l2": float(chosen["l2"]),
        "best_cv_rmse": float(chosen["cv_rmse_mean"]),
        "rule_note": rule_note,
        "cv_table": results_df.sort_values("cv_rmse_mean").reset_index(drop=True),
    }


def learning_curve(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    degree: int = 1,
    l2: float = 1e-3,
    optimizer: str = "Adam",
    lr: float = 0.05,
    epochs: int = 2000,
    patience: int = 120,
    sizes: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0),
    seed: int = 42,
) -> pd.DataFrame:
    """Farklı eğitim kümesi oranları için train/val log-RMSE eğrisi üretir."""
    X_val = build_features(val_df["V"].to_numpy(), val_df["f"].to_numpy(), val_df["d"].to_numpy(), degree=degree)
    y_val = np.log(val_df["T"].to_numpy(dtype=float))
    n_total = len(train_df)
    rows: list[dict[str, float | int]] = []
    min_pts = 10 if degree == 2 else 5

    for frac in sizes:
        m = max(min(n_total, int(round(n_total * frac))), min(min_pts, n_total))
        sub = train_df.iloc[:m]
        X_tr = build_features(sub["V"].to_numpy(), sub["f"].to_numpy(), sub["d"].to_numpy(), degree=degree)
        y_tr = np.log(sub["T"].to_numpy(dtype=float))
        model = GDRegressor(
            lr=lr,
            epochs=epochs,
            l2=l2,
            optimizer=optimizer,
            batch_size=None,
            lr_decay=1e-3,
            patience=patience,
            degree=degree,
            use_scaler=True,
            early_stopping=True,
            seed=seed,
        )
        model.fit(X_tr, y_tr, X_val, y_val)
        rows.append(
            {
                "frac": float(frac),
                "n_train": int(m),
                "train_rmse": rmse_fn(y_tr, model.predict(X_tr)),
                "val_rmse": rmse_fn(y_val, model.predict(X_val)),
            }
        )
    return pd.DataFrame(rows)


def diagnose_fit(
    train_rmse: float,
    val_rmse: float,
    train_r2: float,
    noise_sigma: float = 0.15,
) -> dict[str, str]:
    """Fitting durumunu teşhis eder."""
    if not (np.isfinite(train_rmse) and np.isfinite(val_rmse)):
        return {
            "status": "Underfitting",
            "level": "error",
            "message": "Model sayısal olarak yakınsayamadı (NaN/Inf). Öğrenme oranını küçültmeyi veya ölçeklemeyi kontrol edin.",
        }

    if val_rmse > 1.3 * max(train_rmse, 1e-9) and (val_rmse - train_rmse) > 0.05:
        return {
            "status": "Overfitting riski",
            "level": "error",
            "message": (
                f"Doğrulama hatası ({val_rmse:.3f}), eğitim hatasından ({train_rmse:.3f}) belirgin biçimde yüksek. "
                "L2 cezasını (λ) artırmayı, degree=1 kullanmayı veya daha fazla veri eklemeyi deneyin."
            ),
        }

    sigma_ref = max(noise_sigma, 0.05)
    if (np.isfinite(train_r2) and train_r2 < 0.80) or train_rmse > 2.0 * sigma_ref:
        return {
            "status": "Underfitting",
            "level": "warning",
            "message": (
                f"Eğitim uyumu düşük (R²={train_r2:.3f}, RMSE={train_rmse:.3f}, referans σ={noise_sigma:.2f}). "
                "L2 cezasını azaltmayı, epoch/lr ayarlamayı veya degree=2 denemeyi düşünün."
            ),
        }

    return {
        "status": "Dengeli uyum",
        "level": "success",
        "message": (
            f"Eğitim ({train_rmse:.3f}) ve doğrulama ({val_rmse:.3f}) hataları birbirine yakın; "
            f"eğitim R²={train_r2:.3f} ile genelleme dengeli görünüyor."
        ),
    }


def gd_comparison(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    degree: int = 1,
    l2: float = 1e-3,
    epochs: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    """Ölçeklenmemiş düz GD ile iyileştirilmiş GD (Scaler + Adam + L2 + schedule + ES) karşılaştırması."""
    X_tr = build_features(train_df["V"].to_numpy(), train_df["f"].to_numpy(), train_df["d"].to_numpy(), degree=degree)
    y_tr = np.log(train_df["T"].to_numpy(dtype=float))
    X_va = build_features(val_df["V"].to_numpy(), val_df["f"].to_numpy(), val_df["d"].to_numpy(), degree=degree)
    y_va = np.log(val_df["T"].to_numpy(dtype=float))

    # Düz GD: ölçekleme yok, sabit küçük lr, regülarizasyon ve early stopping yok
    raw_lr = 0.01 if degree == 1 else 0.0005
    plain = GDRegressor(
        lr=raw_lr,
        epochs=epochs,
        l2=0.0,
        optimizer="GD",
        batch_size=None,
        lr_decay=0.0,
        patience=epochs,
        degree=degree,
        use_scaler=False,
        early_stopping=False,
        seed=seed,
    )
    plain.fit(X_tr, y_tr, X_va, y_va)

    # İyileştirilmiş GD: StandardScaler + Adam + lr schedule + L2 + early stopping
    improved = GDRegressor(
        lr=0.05,
        epochs=epochs,
        l2=l2,
        optimizer="Adam",
        batch_size=None,
        lr_decay=1e-3,
        patience=150,
        degree=degree,
        use_scaler=True,
        early_stopping=True,
        seed=seed,
    )
    improved.fit(X_tr, y_tr, X_va, y_va)

    return {
        "plain_lr": raw_lr,
        "plain_history": plain.history_,
        "plain_val_rmse": rmse_fn(y_va, np.clip(plain.predict(X_va), -50.0, 50.0)),
        "improved_history": improved.history_,
        "improved_val_rmse": rmse_fn(y_va, improved.predict(X_va)),
        "improved_best_epoch": improved.best_epoch_,
    }


def train_single_tool(
    df_tool_splits: dict[str, pd.DataFrame],
    optimizer: str = "Adam",
    lr: float = 0.05,
    epochs: int = 3000,
    l2: float = 1e-3,
    degree: int = 1,
    patience: int = 150,
    lr_decay: float = 1e-3,
    noise_sigma: float = 0.15,
    do_auto_tune: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Tek takım için eğitim, kapalı form doğrulaması, Taylor çıkarımı, metrikler ve teşhis."""
    tr_df = df_tool_splits["train"]
    va_df = df_tool_splits["val"]
    te_df = df_tool_splits["test"]

    tune_info = None
    eff_degree = int(degree)
    eff_l2 = float(l2)
    if do_auto_tune:
        tr_va = pd.concat([tr_df, va_df], ignore_index=True)
        tune_info = auto_tune(tr_va, k=5, seed=seed)
        eff_degree = int(tune_info["best_degree"])
        eff_l2 = float(tune_info["best_l2"])

    X_tr = build_features(tr_df["V"].to_numpy(), tr_df["f"].to_numpy(), tr_df["d"].to_numpy(), degree=eff_degree)
    y_tr = np.log(tr_df["T"].to_numpy(dtype=float))
    X_va = build_features(va_df["V"].to_numpy(), va_df["f"].to_numpy(), va_df["d"].to_numpy(), degree=eff_degree)
    y_va = np.log(va_df["T"].to_numpy(dtype=float))
    X_te = build_features(te_df["V"].to_numpy(), te_df["f"].to_numpy(), te_df["d"].to_numpy(), degree=eff_degree)
    y_te = np.log(te_df["T"].to_numpy(dtype=float))

    model = GDRegressor(
        lr=lr,
        epochs=epochs,
        l2=eff_l2,
        optimizer=optimizer,
        batch_size=None,
        lr_decay=lr_decay,
        patience=patience,
        degree=eff_degree,
        use_scaler=True,
        early_stopping=True,
        seed=seed,
    )
    model.fit(X_tr, y_tr, X_va, y_va)

    # Aynı ölçeklenmiş X üzerinde Ridge kapalı form karşılaştırması
    X_tr_scaled = model.scaler.transform(X_tr)
    w_cf, b_cf = ridge_closed_form(X_tr_scaled, y_tr, l2=eff_l2)
    cf_coef_diff = float(
        max(
            np.max(np.abs(model.w_ - w_cf)),
            abs(model.b_ - b_cf),
        )
    )

    m_tr = compute_log_and_linear_metrics(y_tr, model.predict(X_tr))
    m_va = compute_log_and_linear_metrics(y_va, model.predict(X_va))
    m_te = compute_log_and_linear_metrics(y_te, model.predict(X_te))

    diag = diagnose_fit(m_tr["rmse_log"], m_va["rmse_log"], m_tr["r2_log"], noise_sigma=noise_sigma)
    taylor_learned = taylor_params_from_model(model)

    lc = learning_curve(
        tr_df,
        va_df,
        degree=eff_degree,
        l2=eff_l2,
        optimizer=optimizer,
        lr=lr,
        epochs=min(epochs, 2000),
        patience=min(patience, 120),
        seed=seed,
    )
    comp = gd_comparison(
        tr_df,
        va_df,
        degree=eff_degree,
        l2=eff_l2,
        epochs=min(epochs, 1500),
        seed=seed,
    )

    return {
        "model": model,
        "degree": eff_degree,
        "l2": eff_l2,
        "splits": df_tool_splits,
        "metrics": {"train": m_tr, "val": m_va, "test": m_te},
        "closed_form": {
            "w_scaled": w_cf,
            "b_scaled": b_cf,
            "max_diff": cf_coef_diff,
            "feature_names": feature_names(eff_degree),
        },
        "taylor_learned": taylor_learned,
        "diagnosis": diag,
        "learning_curve": lc,
        "gd_comparison": comp,
        "auto_tune": tune_info,
    }


def train_all(
    df: pd.DataFrame,
    optimizer: str = "Adam",
    lr: float = 0.05,
    epochs: int = 3000,
    l2: float = 1e-3,
    degree: int = 1,
    patience: int = 150,
    lr_decay: float = 1e-3,
    noise_sigma: float = 0.15,
    do_auto_tune: bool = False,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Tüm takımlar için modelleri eğitir."""
    splits = split_per_tool(df, seed=seed)
    results: dict[str, dict[str, Any]] = {}
    for tool_key in TOOL_KEYS:
        results[tool_key] = train_single_tool(
            splits[tool_key],
            optimizer=optimizer,
            lr=lr,
            epochs=epochs,
            l2=l2,
            degree=degree,
            patience=patience,
            lr_decay=lr_decay,
            noise_sigma=noise_sigma,
            do_auto_tune=do_auto_tune,
            seed=seed,
        )
    return results
