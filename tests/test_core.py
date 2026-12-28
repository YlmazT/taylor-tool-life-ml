"""Çekirdek modül testleri (düz assert'ler; pytest gerektirmez)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_generator import generate_synthetic
from src.data_store import USER_CSV, append_measurement, data_signature
from src.regression import (
    GDRegressor,
    build_features,
    ridge_closed_form,
    split_per_tool,
    taylor_params_from_model,
    train_all,
)
from src.taylor import D0_REF, F0_REF, TOOLS, TOOL_KEYS, tool_life


def test_taylor_identity() -> None:
    t_val = tool_life("HSS", 70.0, F0_REF, D0_REF)
    assert abs(t_val - 1.0) < 1e-9, f"Beklenen 1.0, bulunan {t_val}"
    for key in TOOL_KEYS:
        spec = TOOLS[key]
        t_c = tool_life(spec, spec.C, F0_REF, D0_REF)
        assert abs(t_c - 1.0) < 1e-9, f"{key} için C hızında T=1 olmalı, bulunan {t_c}"


def test_noiseless_taylor_recovery() -> None:
    df0 = generate_synthetic(n_per_tool=150, noise_sigma=0.0, seed=7)
    results = train_all(
        df0,
        optimizer="Adam",
        lr=0.05,
        epochs=6000,
        l2=0.0,
        degree=1,
        patience=500,
        lr_decay=0.0,
        noise_sigma=0.0,
        seed=7,
    )
    for key in TOOL_KEYS:
        spec = TOOLS[key]
        learned = results[key]["taylor_learned"]
        assert learned is not None, f"{key} için Taylor parametreleri çözülemedi"
        for param_name, true_val in (("n", spec.n), ("a", spec.a), ("b", spec.b)):
            rel_err = abs(learned[param_name] - true_val) / true_val
            assert rel_err < 0.02, (
                f"{key} {param_name} hatası %2 üstünde: true={true_val}, learned={learned[param_name]:.6f} ({rel_err*100:.2f}%)"
            )


def test_gd_matches_closed_form() -> None:
    df = generate_synthetic(n_per_tool=120, noise_sigma=0.10, seed=11)
    splits = split_per_tool(df, seed=11)
    tr = splits["Karbür"]["train"]
    X_tr = build_features(tr["V"].to_numpy(), tr["f"].to_numpy(), tr["d"].to_numpy(), degree=1)
    y_tr = np.log(tr["T"].to_numpy(dtype=float))

    model = GDRegressor(
        lr=0.05,
        epochs=8000,
        l2=0.0,
        optimizer="Adam",
        batch_size=None,
        lr_decay=1e-3,
        patience=8000,
        degree=1,
        use_scaler=True,
        early_stopping=False,
        seed=11,
    )
    model.fit(X_tr, y_tr)
    X_scaled = model.scaler.transform(X_tr)
    w_cf, b_cf = ridge_closed_form(X_scaled, y_tr, l2=0.0)
    max_diff = max(float(np.max(np.abs(model.w_ - w_cf))), abs(float(model.b_ - b_cf)))
    assert max_diff < 1e-3, f"GD ile kapalı form farkı yüksek: {max_diff}"


def test_noisy_r2_and_diagnosis() -> None:
    df = generate_synthetic(n_per_tool=150, noise_sigma=0.15, seed=42)
    results = train_all(
        df,
        optimizer="Adam",
        lr=0.05,
        epochs=3000,
        l2=1e-3,
        degree=1,
        patience=150,
        noise_sigma=0.15,
        seed=42,
    )
    for key in TOOL_KEYS:
        test_r2 = results[key]["metrics"]["test"]["r2_log"]
        status = results[key]["diagnosis"]["status"]
        assert test_r2 > 0.85, f"{key} test R²(log) düşük: {test_r2:.4f}"
        assert status != "Overfitting riski", f"{key} beklenmeyen teşhis: {status}"


def test_append_changes_signature() -> None:
    backup = USER_CSV.with_suffix(".csv.bak")
    had_file = USER_CSV.exists()
    if had_file:
        shutil.copy2(USER_CSV, backup)
    try:
        sig_before = data_signature()
        append_measurement("Karbür", 240.0, 0.25, 2.5, 18.5, source="test")
        sig_after = data_signature()
        assert sig_after != sig_before, "append_measurement sonrası data_signature değişmedi"
    finally:
        if had_file and backup.exists():
            shutil.move(str(backup), str(USER_CSV))
        elif USER_CSV.exists():
            USER_CSV.unlink()


def main() -> None:
    test_taylor_identity()
    print("OK: test_taylor_identity")
    test_noiseless_taylor_recovery()
    print("OK: test_noiseless_taylor_recovery")
    test_gd_matches_closed_form()
    print("OK: test_gd_matches_closed_form")
    test_noisy_r2_and_diagnosis()
    print("OK: test_noisy_r2_and_diagnosis")
    test_append_changes_signature()
    print("OK: test_append_changes_signature")
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
