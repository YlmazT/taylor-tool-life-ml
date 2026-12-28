"""CSV tabanlı veri deposu: sentetik veri + kullanıcı ölçümleri + dosya imzası."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.data_generator import DATA_DIR, generate_synthetic, literature_table
from src.taylor import TOOL_KEYS

SYNTH_CSV = DATA_DIR / "synthetic_dataset.csv"
USER_CSV = DATA_DIR / "user_measurements.csv"
REQUIRED_COLS: tuple[str, ...] = ("tool", "V", "f", "d", "T")
ALL_COLS: tuple[str, ...] = ("tool", "V", "f", "d", "T", "source")


def _ensure_files() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    literature_table(write_if_missing=True)
    if not SYNTH_CSV.exists():
        df_syn = generate_synthetic()
        df_syn.to_csv(SYNTH_CSV, index=False, encoding="utf-8")
    if not USER_CSV.exists():
        empty = pd.DataFrame(columns=list(ALL_COLS))
        empty.to_csv(USER_CSV, index=False, encoding="utf-8")


def _read_csv_safe(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=list(ALL_COLS))
    df = pd.read_csv(path)
    if len(df) == 0:
        return pd.DataFrame(columns=list(ALL_COLS))
    return df


def load_all() -> pd.DataFrame:
    """Sentetik ve kullanıcı CSV dosyalarını birleştirip döndürür."""
    _ensure_files()
    df_syn = _read_csv_safe(SYNTH_CSV)
    df_usr = _read_csv_safe(USER_CSV)
    if len(df_usr) == 0:
        return df_syn.reset_index(drop=True)
    if len(df_syn) == 0:
        return df_usr.reset_index(drop=True)
    return pd.concat([df_syn, df_usr], ignore_index=True)


def append_measurement(
    tool: str,
    V: float,
    f: float,
    d: float,
    T: float,
    source: str = "kullanıcı",
) -> pd.DataFrame:
    """Kullanıcı CSV'sine tek bir ölçüm ekler; V, f, d, T > 0 zorunludur."""
    _ensure_files()
    if tool not in TOOL_KEYS:
        raise ValueError(f"Geçersiz takım: {tool}. Beklenenler: {TOOL_KEYS}")
    vals = {"V": float(V), "f": float(f), "d": float(d), "T": float(T)}
    for k, v in vals.items():
        if not (v > 0.0):
            raise ValueError(f"{k} pozitif olmalıdır (girilen: {v}).")

    row = pd.DataFrame(
        [
            {
                "tool": tool,
                "V": vals["V"],
                "f": vals["f"],
                "d": vals["d"],
                "T": vals["T"],
                "source": str(source),
            }
        ]
    )
    existing = _read_csv_safe(USER_CSV)
    updated = pd.concat([existing, row], ignore_index=True) if len(existing) > 0 else row
    updated.to_csv(USER_CSV, index=False, encoding="utf-8")
    return updated


def import_csv(df: pd.DataFrame, default_source: str = "kullanıcı_csv") -> int:
    """Yüklenen DataFrame'i doğrular ve kullanıcı CSV'sine ekler. Eklenen satır sayısını döndürür."""
    _ensure_files()
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Eksik sütun(lar): {', '.join(missing)}")

    work = df.copy()
    work["tool"] = work["tool"].astype(str).str.strip()
    invalid_tools = sorted(set(work["tool"]) - set(TOOL_KEYS))
    if invalid_tools:
        raise ValueError(f"Geçersiz takım adı: {', '.join(invalid_tools)}. Beklenen: {', '.join(TOOL_KEYS)}")

    for col in ("V", "f", "d", "T"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
        if work[col].isna().any():
            raise ValueError(f"'{col}' sütununda sayısal olmayan veya boş değer var.")
        if (work[col] <= 0).any():
            raise ValueError(f"'{col}' sütunundaki tüm değerler pozitif olmalıdır.")

    if "source" not in work.columns:
        work["source"] = default_source
    else:
        work["source"] = work["source"].fillna(default_source).astype(str)

    work = work[list(ALL_COLS)]
    existing = _read_csv_safe(USER_CSV)
    updated = pd.concat([existing, work], ignore_index=True) if len(existing) > 0 else work
    updated.to_csv(USER_CSV, index=False, encoding="utf-8")
    return int(len(work))


def reset_user_data() -> None:
    """Kullanıcı ölçümlerini sıfırlar (yalnızca başlık satırı kalır)."""
    _ensure_files()
    empty = pd.DataFrame(columns=list(ALL_COLS))
    empty.to_csv(USER_CSV, index=False, encoding="utf-8")


def regenerate_synthetic(
    n_per_tool: int = 150,
    noise_sigma: float = 0.15,
    outlier_frac: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Sentetik veri dosyasını yeni ayarlarla yeniden üretir."""
    _ensure_files()
    df_syn = generate_synthetic(
        n_per_tool=n_per_tool,
        noise_sigma=noise_sigma,
        outlier_frac=outlier_frac,
        seed=seed,
    )
    df_syn.to_csv(SYNTH_CSV, index=False, encoding="utf-8")
    return df_syn


def data_signature() -> tuple[tuple[str, int, int], ...]:
    """Cache geçersizleme ve canlı yenileme için dosya imza tuple'ı."""
    _ensure_files()
    sig: list[tuple[str, int, int]] = []
    for p in (SYNTH_CSV, USER_CSV):
        if p.exists():
            st = p.stat()
            sig.append((p.name, int(st.st_mtime_ns), int(st.st_size)))
        else:
            sig.append((p.name, 0, 0))
    return tuple(sig)
