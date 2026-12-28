"""Literatür referans tablosu ve reddetme örneklemeli sentetik veri üretici."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.taylor import D0_REF, F0_REF, TOOLS, TOOL_KEYS, speed_for_life, tool_life

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LIT_CSV = DATA_DIR / "literature_reference.csv"

LITERATURE_ROWS: list[dict[str, object]] = [
    {
        "tool": "HSS",
        "workpiece": "Çelik (AISI 1045 vb.)",
        "n": 0.125,
        "C": 70.0,
        "n_min": 0.08,
        "n_max": 0.20,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2; Kalpakjian (n aralığı)",
        "note": "Modelde seçili; tipik genişletilmiş üsler a≈0.45–0.70, b≈0.10–0.30 (n>a>b genellemesi HSS'de hız duyarlılığı çok yüksek olduğu için ters sıralı olabilir).",
    },
    {
        "tool": "HSS",
        "workpiece": "Çelik dışı metaller (ör. dökme demir/alüminyum)",
        "n": 0.125,
        "C": 120.0,
        "n_min": 0.08,
        "n_max": 0.20,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2; Kalpakjian (n aralığı)",
        "note": "Referans karşılaştırma satırı (çelik dışı).",
    },
    {
        "tool": "Karbür (Sementit)",
        "workpiece": "Çelik (AISI 1045 vb.)",
        "n": 0.25,
        "C": 500.0,
        "n_min": 0.20,
        "n_max": 0.50,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2; Kalpakjian (n aralığı)",
        "note": "Modelde 'Karbür' olarak seçili; çelik tornalamada tipik a=0.40–0.60, b=0.10–0.20.",
    },
    {
        "tool": "Karbür (Sementit)",
        "workpiece": "Çelik dışı metaller",
        "n": 0.25,
        "C": 900.0,
        "n_min": 0.20,
        "n_max": 0.50,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2; Kalpakjian (n aralığı)",
        "note": "Referans karşılaştırma satırı (çelik dışı).",
    },
    {
        "tool": "Kaplamalı Karbür",
        "workpiece": "Çelik",
        "n": 0.25,
        "C": 700.0,
        "n_min": 0.40,
        "n_max": 0.60,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2; Kalpakjian (n aralığı)",
        "note": "Referans satırı: TiN/TiC/Al2O3 kaplama yüksek kesme hızına izin verir.",
    },
    {
        "tool": "Sermet",
        "workpiece": "Çelik",
        "n": 0.25,
        "C": 600.0,
        "n_min": 0.20,
        "n_max": 0.50,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2",
        "note": "Referans satırı: TiC/TiN esaslı sermet uçlar.",
    },
    {
        "tool": "Seramik (Al2O3)",
        "workpiece": "Çelik",
        "n": 0.60,
        "C": 3000.0,
        "n_min": 0.50,
        "n_max": 0.70,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Groover, Fundamentals of Modern Manufacturing, Tablo 23.2; Kalpakjian (n aralığı)",
        "note": "Modelde 'Seramik' olarak seçili; yüksek sıcaklık direnci, tipik a=0.25–0.50, b=0.05–0.20.",
    },
    {
        "tool": "Genişletilmiş Taylor Üsleri",
        "workpiece": "Çelik (karbür tornalama genellemesi)",
        "n": 0.25,
        "C": 500.0,
        "n_min": 0.20,
        "n_max": 0.50,
        "f_ref": F0_REF,
        "d_ref": D0_REF,
        "source": "Literatür genel özeti (ISO 3685 / tornalama deneyleri)",
        "note": "Genel aralık: karbürde a≈0.4–0.6, b≈0.1–0.2; kesme hızı etkisi > ilerleme > talaş derinliği.",
    },
]

ANCHOR_LIVES: tuple[float, ...] = (5.0, 15.0, 30.0, 60.0)


def literature_table(write_if_missing: bool = True) -> pd.DataFrame:
    """Literatür referans tablosunu döndürür; gerekirse CSV'ye yazar."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if LIT_CSV.exists():
        return pd.read_csv(LIT_CSV)
    df = pd.DataFrame(LITERATURE_ROWS)
    if write_if_missing:
        df.to_csv(LIT_CSV, index=False, encoding="utf-8")
    return df


def _log_uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(low), np.log(high), size=size))


def generate_synthetic(
    n_per_tool: int = 150,
    noise_sigma: float = 0.15,
    outlier_frac: float = 0.0,
    seed: int = 42,
    t_min: float = 1.0,
    t_max: float = 480.0,
    include_anchors: bool = True,
) -> pd.DataFrame:
    """Her takım için reddetme örneklemeli sentetik veri + literatür anchor noktaları üretir.

    HSS gibi düşük n değerlerinde (1/n = 8) aşırı T patlamalarını önlemek için
    yalnızca t_min <= T_true <= t_max aralığındaki örnekler kabul edilir.
    """
    if n_per_tool <= 0:
        raise ValueError("n_per_tool pozitif olmalıdır.")
    if noise_sigma < 0:
        raise ValueError("noise_sigma negatif olamaz.")
    if not (0.0 <= outlier_frac <= 0.5):
        raise ValueError("outlier_frac 0 ile 0.5 arasında olmalıdır.")

    rng = np.random.default_rng(int(seed))
    frames: list[pd.DataFrame] = []

    for tool_key in TOOL_KEYS:
        spec = TOOLS[tool_key]
        v_kept: list[np.ndarray] = []
        f_kept: list[np.ndarray] = []
        d_kept: list[np.ndarray] = []
        t_true_kept: list[np.ndarray] = []

        total_kept = 0
        attempts = 0
        max_attempts = 200
        batch_size = max(n_per_tool * 6, 500)

        while total_kept < n_per_tool and attempts < max_attempts:
            attempts += 1
            v_cand = _log_uniform(rng, spec.v_range[0], spec.v_range[1], batch_size)
            f_cand = _log_uniform(rng, spec.f_range[0], spec.f_range[1], batch_size)
            d_cand = _log_uniform(rng, spec.d_range[0], spec.d_range[1], batch_size)
            t_cand = np.asarray(tool_life(spec, v_cand, f_cand, d_cand), dtype=float)
            mask = np.isfinite(t_cand) & (t_cand >= t_min) & (t_cand <= t_max)
            if np.any(mask):
                v_kept.append(v_cand[mask])
                f_kept.append(f_cand[mask])
                d_kept.append(d_cand[mask])
                t_true_kept.append(t_cand[mask])
                total_kept += int(np.sum(mask))

        if total_kept < n_per_tool:
            raise RuntimeError(
                f"{tool_key} için reddetme örneklemesi {max_attempts} denemede "
                f"yalnızca {total_kept}/{n_per_tool} geçerli nokta üretebildi."
            )

        v_arr = np.concatenate(v_kept)[:n_per_tool]
        f_arr = np.concatenate(f_kept)[:n_per_tool]
        d_arr = np.concatenate(d_kept)[:n_per_tool]
        t_true = np.concatenate(t_true_kept)[:n_per_tool]

        if noise_sigma > 0.0:
            t_obs = t_true * np.exp(rng.normal(0.0, noise_sigma, size=n_per_tool))
        else:
            t_obs = t_true.copy()

        n_outliers = int(round(n_per_tool * outlier_frac))
        if n_outliers > 0:
            out_idx = rng.choice(n_per_tool, size=n_outliers, replace=False)
            multipliers = rng.choice(np.array([0.5, 2.0]), size=n_outliers)
            t_obs = t_obs.copy()
            t_obs[out_idx] = t_obs[out_idx] * multipliers

        df_tool = pd.DataFrame(
            {
                "tool": tool_key,
                "V": np.round(v_arr, 4),
                "f": np.round(f_arr, 5),
                "d": np.round(d_arr, 4),
                "T": np.round(np.maximum(t_obs, 1e-3), 4),
                "source": "sentetik",
            }
        )
        frames.append(df_tool)

        if include_anchors:
            anchor_rows = []
            for t_val in ANCHOR_LIVES:
                v_val = float(speed_for_life(spec, t_val, F0_REF, D0_REF))
                anchor_rows.append(
                    {
                        "tool": tool_key,
                        "V": round(v_val, 4),
                        "f": F0_REF,
                        "d": D0_REF,
                        "T": float(t_val),
                        "source": "literatür_anchor",
                    }
                )
            frames.append(pd.DataFrame(anchor_rows))

    result = pd.concat(frames, ignore_index=True)
    return result


def simulate_sensor_point(
    tool_key: str | None = None,
    noise_sigma: float = 0.12,
    seed: int | None = None,
    t_min: float = 1.0,
    t_max: float = 480.0,
) -> dict[str, object]:
    """Canlı sensör simülasyonu için tek bir gürültülü ölçüm üretir."""
    rng = np.random.default_rng(seed)
    chosen = tool_key if tool_key in TOOLS else str(rng.choice(TOOL_KEYS))
    spec = TOOLS[chosen]

    for _ in range(200):
        v = float(np.exp(rng.uniform(np.log(spec.v_range[0]), np.log(spec.v_range[1]))))
        f = float(np.exp(rng.uniform(np.log(spec.f_range[0]), np.log(spec.f_range[1]))))
        d = float(np.exp(rng.uniform(np.log(spec.d_range[0]), np.log(spec.d_range[1]))))
        t_true = float(tool_life(spec, v, f, d))
        if np.isfinite(t_true) and t_min <= t_true <= t_max:
            t_obs = float(t_true * np.exp(rng.normal(0.0, noise_sigma)))
            return {
                "tool": chosen,
                "V": round(v, 3),
                "f": round(f, 4),
                "d": round(d, 3),
                "T": round(max(t_obs, 0.1), 3),
                "source": "sensör_sim",
            }
    raise RuntimeError(f"{chosen} için geçerli sensör ölçümü üretilemedi.")
