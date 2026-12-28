"""Genişletilmiş Taylor takım ömrü teorisi ve ekonomik kesme ömrü hesapları."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Union
import numpy as np

# Groover referans koşulları (metrik)
F0_REF: float = 0.25  # mm/dev
D0_REF: float = 2.50  # mm
WORKPIECE_DEFAULT: str = "Çelik (ör. AISI 1045 orta karbonlu çelik)"


@dataclass(frozen=True)
class ToolSpec:
    key: str
    display_name: str
    iso_note: str
    workpiece: str
    n: float
    C: float
    a: float
    b: float
    v_range: tuple[float, float]
    f_range: tuple[float, float]
    d_range: tuple[float, float]
    color: str
    n_lit_range: tuple[float, float]
    a_lit_range: tuple[float, float]
    b_lit_range: tuple[float, float]


TOOLS: dict[str, ToolSpec] = {
    "HSS": ToolSpec(
        key="HSS",
        display_name="HSS (Yüksek Hız Çeliği, M2)",
        iso_note="Yüksek hız çeliği, tok ve darbe dayanımlı",
        workpiece=WORKPIECE_DEFAULT,
        n=0.125,
        C=70.0,
        a=0.60,
        b=0.20,
        v_range=(30.0, 65.0),
        f_range=(0.10, 0.40),
        d_range=(0.50, 4.00),
        color="#1f77b4",
        n_lit_range=(0.08, 0.20),
        a_lit_range=(0.45, 0.70),
        b_lit_range=(0.10, 0.30),
    ),
    "Karbür": ToolSpec(
        key="Karbür",
        display_name="Karbür (Sementit Karbür WC-Co, ISO P)",
        iso_note="Kaplamasız sementit karbür uç (genel amaçlı çelik tornalama)",
        workpiece=WORKPIECE_DEFAULT,
        n=0.25,
        C=500.0,
        a=0.45,
        b=0.15,
        v_range=(150.0, 350.0),
        f_range=(0.10, 0.50),
        d_range=(0.50, 5.00),
        color="#ff7f0e",
        n_lit_range=(0.20, 0.50),
        a_lit_range=(0.40, 0.60),
        b_lit_range=(0.10, 0.20),
    ),
    "Seramik": ToolSpec(
        key="Seramik",
        display_name="Seramik (Al2O3 Esaslı)",
        iso_note="Yüksek sıcak sertlik, yüksek hızlı finisaj/yarı finisaj",
        workpiece=WORKPIECE_DEFAULT,
        n=0.60,
        C=3000.0,
        a=0.35,
        b=0.10,
        v_range=(300.0, 900.0),
        f_range=(0.05, 0.30),
        d_range=(0.20, 2.50),
        color="#2ca02c",
        n_lit_range=(0.40, 0.70),
        a_lit_range=(0.25, 0.50),
        b_lit_range=(0.05, 0.20),
    ),
}

TOOL_KEYS: tuple[str, ...] = tuple(TOOLS.keys())

ParamsLike = Union[str, ToolSpec, Mapping[str, float]]


def resolve_params(tool_or_params: ParamsLike) -> dict[str, float]:
    """Takım adı, ToolSpec veya sözlükten {n, C, a, b} parametrelerini çıkarır."""
    if isinstance(tool_or_params, str):
        spec = TOOLS[tool_or_params]
        return {"n": spec.n, "C": spec.C, "a": spec.a, "b": spec.b}
    if isinstance(tool_or_params, ToolSpec):
        return {
            "n": tool_or_params.n,
            "C": tool_or_params.C,
            "a": tool_or_params.a,
            "b": tool_or_params.b,
        }
    return {
        "n": float(tool_or_params["n"]),
        "C": float(tool_or_params["C"]),
        "a": float(tool_or_params["a"]),
        "b": float(tool_or_params["b"]),
    }


def tool_life(
    tool_or_params: ParamsLike,
    V: Union[float, np.ndarray],
    f: Union[float, np.ndarray],
    d: Union[float, np.ndarray],
    f0: float = F0_REF,
    d0: float = D0_REF,
) -> Union[float, np.ndarray]:
    """Genişletilmiş normalize Taylor denkleminden takım ömrünü (dak) hesaplar.

    V * T^n * (f / f0)^a * (d / d0)^b = C
    T = (C / (V * (f / f0)^a * (d / d0)^b))^(1 / n)
    """
    p = resolve_params(tool_or_params)
    n, C, a, b = p["n"], p["C"], p["a"], p["b"]
    V_arr = np.asarray(V, dtype=float)
    f_arr = np.asarray(f, dtype=float)
    d_arr = np.asarray(d, dtype=float)

    if np.any(V_arr <= 0) or np.any(f_arr <= 0) or np.any(d_arr <= 0):
        raise ValueError("V, f ve d değerleri pozitif olmalıdır.")
    if n <= 0 or C <= 0:
        raise ValueError("Taylor parametreleri n ve C pozitif olmalıdır.")

    # Taşmayı önlemek için log uzayında hesaplama
    log_T = (
        np.log(C)
        - np.log(V_arr)
        - a * np.log(f_arr / f0)
        - b * np.log(d_arr / d0)
    ) / n
    log_T = np.clip(log_T, -700.0, 700.0)
    T = np.exp(log_T)
    if np.ndim(T) == 0:
        return float(T)
    return T


def speed_for_life(
    tool_or_params: ParamsLike,
    T: Union[float, np.ndarray],
    f: Union[float, np.ndarray],
    d: Union[float, np.ndarray],
    f0: float = F0_REF,
    d0: float = D0_REF,
) -> Union[float, np.ndarray]:
    """Hedef takım ömrü T (dak) için gerekli kesme hızını V (m/dak) hesaplar."""
    p = resolve_params(tool_or_params)
    n, C, a, b = p["n"], p["C"], p["a"], p["b"]
    T_arr = np.asarray(T, dtype=float)
    f_arr = np.asarray(f, dtype=float)
    d_arr = np.asarray(d, dtype=float)

    if np.any(T_arr <= 0) or np.any(f_arr <= 0) or np.any(d_arr <= 0):
        raise ValueError("T, f ve d değerleri pozitif olmalıdır.")

    V = C / (np.power(T_arr, n) * np.power(f_arr / f0, a) * np.power(d_arr / d0, b))
    if np.ndim(V) == 0:
        return float(V)
    return V


def economic_life(
    params: ParamsLike,
    Tct: float,
    Ct: float,
    Co: float,
    f: float = F0_REF,
    d: float = D0_REF,
) -> dict[str, float]:
    """Gilbert minimum maliyet ve maksimum üretim hızı kriterlerine göre optimum ömür ve hız.

    Parametreler:
      Tct: Takım değiştirme süresi (dak)
      Ct: Kesici kenar/takım başına maliyet (para birimi)
      Co: Makine + operatör birim zaman maliyeti (para birimi / dak)
    """
    p = resolve_params(params)
    n = p["n"]
    if n <= 0 or n >= 1:
        raise ValueError("Gilbert optimum hesabı için 0 < n < 1 olmalıdır.")
    if Tct < 0 or Ct < 0 or Co <= 0:
        raise ValueError("Tct >= 0, Ct >= 0 ve Co > 0 olmalıdır.")

    factor = (1.0 / n) - 1.0
    T_min_cost = factor * (Tct + Ct / Co)
    T_max_prod = factor * Tct

    V_min_cost = float(speed_for_life(p, T_min_cost, f, d)) if T_min_cost > 0 else float("nan")
    V_max_prod = float(speed_for_life(p, T_max_prod, f, d)) if T_max_prod > 0 else float("nan")

    return {
        "T_min_cost": float(T_min_cost),
        "V_min_cost": V_min_cost,
        "T_max_prod": float(T_max_prod),
        "V_max_prod": V_max_prod,
    }
