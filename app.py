"""Kesici Takım Ömrü Tahmini - Taylor Teoremi & Gradient Descent Analitik Platformu."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_generator import literature_table, simulate_sensor_point
from src.data_store import (
    USER_CSV,
    append_measurement,
    data_signature,
    import_csv,
    load_all,
    regenerate_synthetic,
    reset_user_data,
)
from src.metrics import compute_log_and_linear_metrics
from src.regression import train_all
from src.taylor import (
    D0_REF,
    F0_REF,
    TOOLS,
    TOOL_KEYS,
    WORKPIECE_DEFAULT,
    economic_life,
    speed_for_life,
    tool_life,
)
from src.ui_theme import (
    PALETTE,
    SOURCE_LABELS,
    SPLIT_LABELS,
    TOOL_COLORS,
    apply_3d_theme,
    apply_plotly_theme,
    highlight_deviation_dark,
    inject_custom_css,
    render_doc_note,
    render_formula_header,
    render_gilbert_card,
    render_hero,
    render_kpi_card,
    render_pipeline_steps,
    render_section_header,
    render_status_banner,
    render_tool_spec_card,
)

st.set_page_config(
    page_title="Taylor Tool Life ML | Kesici Takım Ömrü Analitiği",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()


@st.cache_data(show_spinner="Modeller Gradient Descent ile eğitiliyor...")
def cached_train_all(
    sig: tuple[tuple[str, int, int], ...],
    optimizer: str,
    lr: float,
    epochs: int,
    l2: float,
    degree: int,
    patience: int,
    noise_sigma: float,
    do_auto_tune: bool,
    seed: int,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    _ = sig  # cache anahtarı
    df = load_all()
    results = train_all(
        df,
        optimizer=optimizer,
        lr=lr,
        epochs=epochs,
        l2=l2,
        degree=degree,
        patience=patience,
        noise_sigma=noise_sigma,
        do_auto_tune=do_auto_tune,
        seed=seed,
    )
    return df, results


def _safe_pct_diff(value: float, ref: float) -> float:
    if not (np.isfinite(value) and np.isfinite(ref)) or abs(ref) < 1e-12:
        return float("nan")
    return (value - ref) / ref * 100.0


def _source_label(src: str) -> str:
    return SOURCE_LABELS.get(str(src), str(src))


def _solve_model_speed_for_life(
    model: Any,
    target_T: float,
    f_val: float,
    d_val: float,
    v_min: float,
    v_max: float,
) -> float:
    """Hedef T için ML modelinde V değerini log-uzayında arar (degree 1 ve 2 uyumlu)."""
    target_log_t = float(np.log(max(target_T, 1e-6)))
    lo_log = float(np.log(max(v_min * 0.2, 1.0)))
    hi_log = float(np.log(max(v_max * 5.0, 2.0)))
    v_grid = np.exp(np.linspace(lo_log, hi_log, 600))
    pred_log_t = model.predict_raw(v_grid, np.full_like(v_grid, f_val), np.full_like(v_grid, d_val))
    err = pred_log_t - target_log_t
    signs = np.sign(err)
    cross = np.where(signs[:-1] * signs[1:] <= 0)[0]
    if len(cross) > 0:
        i = int(cross[0])
        a, b = float(np.log(v_grid[i])), float(np.log(v_grid[i + 1]))
        ea = float(err[i])
        for _ in range(40):
            mid = 0.5 * (a + b)
            em = float(model.predict_raw(np.exp(mid), f_val, d_val)[0]) - target_log_t
            if ea * em <= 0:
                b = mid
            else:
                a = mid
                ea = em
        return float(np.exp(0.5 * (a + b)))
    idx = int(np.argmin(np.abs(err)))
    return float(v_grid[idx])


def _nearest_points(df_tool: pd.DataFrame, V: float, f: float, d: float, k: int = 3) -> pd.DataFrame:
    if len(df_tool) == 0:
        return df_tool
    lv = np.log(df_tool["V"].to_numpy(dtype=float))
    lf = np.log(df_tool["f"].to_numpy(dtype=float) / F0_REF)
    ld = np.log(df_tool["d"].to_numpy(dtype=float) / D0_REF)
    mat = np.column_stack([lv, lf, ld])
    std = np.std(mat, axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    q = np.array([np.log(V), np.log(f / F0_REF), np.log(d / D0_REF)], dtype=float)
    dists = np.linalg.norm((mat - q) / std, axis=1)
    order = np.argsort(dists)[:k]
    out = df_tool.iloc[order].copy()
    out["log_uzaklık"] = np.round(dists[order], 4)
    return out.reset_index(drop=True)


def _build_predictions_table(df_all: pd.DataFrame, results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for key in TOOL_KEYS:
        sub = df_all[df_all["tool"] == key].copy()
        if len(sub) == 0:
            continue
        spec = TOOLS[key]
        model = results[key]["model"]
        t_theo = np.asarray(tool_life(spec, sub["V"].to_numpy(), sub["f"].to_numpy(), sub["d"].to_numpy()), dtype=float)
        t_pred_log = np.clip(model.predict_raw(sub["V"].to_numpy(), sub["f"].to_numpy(), sub["d"].to_numpy()), -50.0, 50.0)
        t_model = np.exp(t_pred_log)
        t_data = sub["T"].to_numpy(dtype=float)
        sub["T_veri"] = t_data
        sub["T_teori"] = t_theo
        sub["T_model"] = t_model
        sub["sapma_model_%"] = (t_model - t_data) / t_data * 100.0
        sub["sapma_teori_%"] = (t_theo - t_data) / t_data * 100.0
        sub["model_vs_teori_%"] = (t_model - t_theo) / t_theo * 100.0
        parts.append(sub)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _init_session_state() -> None:
    if "sig" not in st.session_state:
        st.session_state["sig"] = data_signature()
    if "last_updated" not in st.session_state:
        st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
    if "synth_noise_sigma" not in st.session_state:
        st.session_state["synth_noise_sigma"] = 0.15


def main() -> None:
    _init_session_state()

    # ---------------- SIDEBAR ----------------
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand">Taylor Tool Life ML</div>'
            '<div class="sidebar-sub">Kesme Parametreleri &amp; Model Kontrolü</div>',
            unsafe_allow_html=True,
        )

        selected_tool = st.selectbox(
            "Kesici Takım Malzemesi",
            options=list(TOOL_KEYS),
            format_func=lambda k: TOOLS[k].display_name,
        )
        spec = TOOLS[selected_tool]
        render_tool_spec_card(spec)

        st.markdown("**Kesme Parametreleri**")
        v_default = float(np.round(0.5 * (spec.v_range[0] + spec.v_range[1]), 1))
        f_default = float(np.clip(F0_REF, spec.f_range[0], spec.f_range[1]))
        d_default = float(np.clip(D0_REF, spec.d_range[0], spec.d_range[1]))

        V_in = st.slider(
            "Kesme hızı V (m/dak)",
            min_value=float(spec.v_range[0]),
            max_value=float(spec.v_range[1]),
            value=v_default,
            step=0.5 if spec.v_range[1] < 100 else 2.0,
            key=f"slider_V_{selected_tool}",
        )
        f_in = st.slider(
            "İlerleme f (mm/dev)",
            min_value=float(spec.f_range[0]),
            max_value=float(spec.f_range[1]),
            value=f_default,
            step=0.01,
            key=f"slider_f_{selected_tool}",
        )
        d_in = st.slider(
            "Talaş derinliği d (mm)",
            min_value=float(spec.d_range[0]),
            max_value=float(spec.d_range[1]),
            value=d_default,
            step=0.05,
            key=f"slider_d_{selected_tool}",
        )

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

        with st.expander("Model & Gradient Descent", expanded=False):
            do_auto_tune = st.checkbox(
                "Otomatik ayarla (5-katlı CV + 1-SE)",
                value=False,
                help="degree ∈ {1, 2} ve L2 ızgarasını tarayarak en dengeli modeli seçer.",
            )
            optimizer = st.selectbox("Optimizatör", ["Adam", "Momentum", "GD"], index=0)
            lr = st.number_input("Öğrenme oranı (lr)", min_value=1e-4, max_value=0.5, value=0.05, format="%.4f")
            epochs = st.slider("Maksimum epoch", min_value=200, max_value=8000, value=3000, step=200)
            l2_exp = st.select_slider(
                "L2 ceza katsayısı (λ)",
                options=[0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0],
                value=1e-3,
                disabled=do_auto_tune,
            )
            degree = st.radio(
                "Polinom derecesi",
                options=[1, 2],
                index=0,
                horizontal=True,
                disabled=do_auto_tune,
                help="degree=1 doğrudan Taylor denklemini temsil eder; degree=2 kare ve etkileşim terimleri ekler.",
            )
            patience = st.slider("Early stopping sabrı", min_value=20, max_value=500, value=150, step=10)

        with st.expander("Sentetik Veri Havuzu", expanded=False):
            n_per_tool = st.slider("Takım başına nokta sayısı", min_value=50, max_value=400, value=150, step=25)
            noise_sigma = st.slider("Gürültü σ (log ölçeği)", min_value=0.0, max_value=0.5, value=0.15, step=0.01)
            outlier_frac = st.slider("Aykırı değer oranı", min_value=0.0, max_value=0.25, value=0.0, step=0.01)
            seed = int(st.number_input("Rastgelelik tohumu (seed)", min_value=0, max_value=99999, value=42, step=1))
            if st.button("Sentetik veriyi yeniden üret", width="stretch"):
                regenerate_synthetic(
                    n_per_tool=n_per_tool,
                    noise_sigma=noise_sigma,
                    outlier_frac=outlier_frac,
                    seed=seed,
                )
                st.session_state["synth_noise_sigma"] = noise_sigma
                st.session_state["sig"] = data_signature()
                st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
                st.rerun()

        with st.expander("Canlı Yenileme & Sensör", expanded=False):
            has_fragment = hasattr(st, "fragment")
            live_mode = st.toggle(
                "Canlı mod (3 sn'de bir kontrol)",
                value=False,
                help="Veri dosyaları değiştiğinde modelleri ve grafikleri otomatik yeniler.",
            )
            sensor_sim = st.toggle(
                "Sensör simülasyonu",
                value=False,
                disabled=not live_mode,
                help="Canlı mod açıkken her tikte rastgele bir takım için yeni gürültülü ölçüm ekler.",
            )
            if not has_fragment:
                st.caption("Bu Streamlit sürümünde `st.fragment` yok; manuel yenileme kullanın.")
                if st.button("Manuel yenile", width="stretch"):
                    st.session_state["sig"] = data_signature()
                    st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
                    st.rerun()

        status_placeholder = st.empty()

    # Veri imzası ve eğitim
    current_sig = data_signature()
    if current_sig != st.session_state["sig"]:
        st.session_state["sig"] = current_sig
        st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")

    df_all, results = cached_train_all(
        current_sig,
        optimizer=optimizer,
        lr=float(lr),
        epochs=int(epochs),
        l2=float(l2_exp),
        degree=int(degree),
        patience=int(patience),
        noise_sigma=float(st.session_state["synth_noise_sigma"]),
        do_auto_tune=bool(do_auto_tune),
        seed=int(seed),
    )

    tool_res = results[selected_tool]
    model = tool_res["model"]
    df_tool = df_all[df_all["tool"] == selected_tool].reset_index(drop=True)
    pred_df = _build_predictions_table(df_all, results)

    # Sidebar durum kutusu
    with status_placeholder.container():
        st.markdown(
            '<div class="sidebar-status">'
            f'Toplam Gözlem : {len(df_all)}<br>'
            f'Aktif Takım   : {selected_tool} ({len(df_tool)})<br>'
            f'Son Güncelleme: {st.session_state["last_updated"]}'
            '</div>',
            unsafe_allow_html=True,
        )

    # Hero Banner
    render_hero(
        tool_name=spec.display_name,
        workpiece=WORKPIECE_DEFAULT,
        optimizer=optimizer,
        degree=int(tool_res["degree"]),
        total_points=len(df_all),
        live_on=bool(live_mode),
    )

    # Canlı yenileme watcher fragment'i
    if has_fragment and live_mode:
        @st.fragment(run_every=3)
        def _live_watcher() -> None:
            if sensor_sim:
                pt = simulate_sensor_point(noise_sigma=0.12)
                append_measurement(
                    tool=str(pt["tool"]),
                    V=float(pt["V"]),
                    f=float(pt["f"]),
                    d=float(pt["d"]),
                    T=float(pt["T"]),
                    source=str(pt["source"]),
                )
            new_sig = data_signature()
            if new_sig != st.session_state.get("sig"):
                st.session_state["sig"] = new_sig
                st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
                st.rerun(scope="app")

        _live_watcher()

    # ---------------- SEKMELER ----------------
    tabs = st.tabs(
        [
            "Genel Bakış & Tahmin",
            "Model & Gradient Descent",
            "Sapma Analizi",
            "Doğruluk Paneli",
            "3B Parametre Yüzeyi",
            "Veri Havuzu",
            "Matematiksel Teori",
        ]
    )

    # ========== 1. GENEL BAKIŞ & TAHMİN ==========
    with tabs[0]:
        t_theo = float(tool_life(spec, V_in, f_in, d_in))
        t_model = float(np.exp(np.clip(model.predict_raw(V_in, f_in, d_in)[0], -50.0, 50.0)))
        diff_pct = _safe_pct_diff(t_model, t_theo)
        test_m = tool_res["metrics"]["test"]
        abs_diff = abs(diff_pct) if np.isfinite(diff_pct) else 999.0
        diff_tone = "good" if abs_diff <= 10.0 else ("warn" if abs_diff <= 20.0 else "bad")
        r2_tone = "good" if test_m["r2_log"] >= 0.85 else ("warn" if test_m["r2_log"] >= 0.70 else "bad")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                "Taylor Teorisi Ömrü",
                f"{t_theo:.2f} dak",
                subtext=f"V={V_in:g} · f={f_in:.2f} · d={d_in:.2f}",
                accent=TOOL_COLORS.get(selected_tool, PALETTE["primary"]),
                badge_text="ANALİTİK",
                badge_tone="neutral",
            )
        with c2:
            render_kpi_card(
                "ML Model Tahmini",
                f"{t_model:.2f} dak",
                subtext="Gradient Descent regresyon",
                accent=PALETTE["primary"],
                badge_text=f"{diff_pct:+.2f}% teoriye göre",
                badge_tone=diff_tone,
            )
        with c3:
            render_kpi_card(
                "Model − Teori Farkı",
                f"{t_model - t_theo:+.2f} dak",
                subtext="Mutlak süre sapması",
                accent=PALETTE["purple"],
                badge_text=f"|Δ| = {abs(t_model - t_theo):.2f} dak",
                badge_tone=diff_tone,
            )
        with c4:
            render_kpi_card(
                "Model Test R² (log)",
                f"{test_m['r2_log']:.4f}",
                subtext=f"Test gözlem sayısı: {len(tool_res['splits']['test'])}",
                accent=PALETTE["success"],
                badge_text=f"Doğruluk {test_m['accuracy_pct']:.1f}%",
                badge_tone=r2_tone,
            )

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

        col_inv, col_eco = st.columns(2)
        with col_inv:
            with st.container(border=True):
                render_section_header(
                    "Ters Hesaplama (T → V)",
                    "Hedeflenen takım ömrüne ulaşmak için gereken kesme hızı",
                )
                target_T = st.number_input(
                    "Hedef takım ömrü T (dak)",
                    min_value=1.0,
                    max_value=480.0,
                    value=30.0,
                    step=1.0,
                )
                v_theo_inv = float(speed_for_life(spec, target_T, f_in, d_in))
                v_model_inv = _solve_model_speed_for_life(
                    model, target_T, f_in, d_in, spec.v_range[0], spec.v_range[1]
                )
                v_delta = _safe_pct_diff(v_model_inv, v_theo_inv)
                v_tone = "good" if abs(v_delta) <= 10.0 else ("warn" if abs(v_delta) <= 20.0 else "bad")
                ic1, ic2 = st.columns(2)
                with ic1:
                    render_kpi_card(
                        "Teori Gerekli V",
                        f"{v_theo_inv:.1f} m/dak",
                        subtext=f"Hedef T = {target_T:.0f} dak",
                        accent=PALETTE["warning"],
                    )
                with ic2:
                    render_kpi_card(
                        "Model Önerisi V",
                        f"{v_model_inv:.1f} m/dak",
                        subtext="Sayısal log-arama",
                        accent=PALETTE["primary"],
                        badge_text=f"{v_delta:+.2f}%",
                        badge_tone=v_tone,
                    )

        with col_eco:
            with st.container(border=True):
                render_section_header(
                    "Gilbert Ekonomik Optimum",
                    "Minimum birim maliyet ve maksimum üretim hızı noktaları",
                )
                ec_in1, ec_in2, ec_in3 = st.columns(3)
                Tct = ec_in1.number_input("Değişim Tct (dak)", min_value=0.1, max_value=30.0, value=2.0, step=0.5)
                Ct = ec_in2.number_input("Takım Ct (₺)", min_value=1.0, max_value=5000.0, value=150.0, step=10.0)
                Co = ec_in3.number_input("İşletme Co (₺/dak)", min_value=0.1, max_value=500.0, value=10.0, step=1.0)
                eco_theo = economic_life(spec, Tct, Ct, Co, f=f_in, d=d_in)
                render_gilbert_card(
                    f"Literatür Referansı ({spec.key})",
                    spec.n,
                    eco_theo,
                    accent=TOOL_COLORS.get(spec.key, PALETTE["primary"]),
                )
                learned_eco = tool_res["taylor_learned"]
                if learned_eco and 0.0 < learned_eco["n"] < 1.0:
                    eco_mod = economic_life(learned_eco, Tct, Ct, Co, f=f_in, d=d_in)
                    render_gilbert_card(
                        "Öğrenilen ML Modeli",
                        learned_eco["n"],
                        eco_mod,
                        accent=PALETTE["purple"],
                    )
                else:
                    st.caption("Öğrenilen n değeri (0, 1) aralığı dışında veya degree=2 seçili olduğu için literatür değeri gösterildi.")

        with st.container(border=True):
            render_section_header(
                "3 Kesici Takımın Log–Log T–V Taylor Eğrileri",
                f"Seçili ilerleme (f = {f_in:.2f} mm/dev) ve talaş derinliği (d = {d_in:.2f} mm) için karşılaştırma",
            )
            fig_tv = go.Figure()
            for key in TOOL_KEYS:
                sp = TOOLS[key]
                color = TOOL_COLORS.get(key, sp.color)
                t_line = np.logspace(np.log10(1.0), np.log10(240.0), 90)
                v_line = np.asarray(speed_for_life(sp, t_line, f_in, d_in), dtype=float)
                is_sel = key == selected_tool
                fig_tv.add_trace(
                    go.Scatter(
                        x=t_line,
                        y=v_line,
                        mode="lines",
                        name=f"{key} (n={sp.n}, C={sp.C:g})",
                        line=dict(color=color, width=3.5 if is_sel else 1.8),
                        opacity=1.0 if is_sel else 0.72,
                    )
                )
                if is_sel:
                    fig_tv.add_trace(
                        go.Scatter(
                            x=[t_theo],
                            y=[V_in],
                            mode="markers",
                            name=f"Aktif Çalışma Noktası ({key})",
                            marker=dict(
                                color=color,
                                size=14,
                                symbol="star",
                                line=dict(color="#F8FAFC", width=1.4),
                            ),
                        )
                    )
            fig_tv.update_layout(
                xaxis_title="Takım Ömrü T (dak) — Log Ölçek",
                yaxis_title="Kesme Hızı V (m/dak) — Log Ölçek",
                xaxis_type="log",
                yaxis_type="log",
            )
            apply_plotly_theme(fig_tv, height=400)
            fig_tv.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_tv, width="stretch")

        with st.container(border=True):
            render_section_header(
                "En Yakın 3 Referans Gözlem",
                "Normalize log-uzaklığa göre aktif kesme noktasına en yakın veri havuzu kayıtları",
            )
            nearest = _nearest_points(df_tool, V_in, f_in, d_in, k=3)
            if len(nearest) > 0:
                n_pred = np.exp(
                    np.clip(
                        model.predict_raw(
                            nearest["V"].to_numpy(),
                            nearest["f"].to_numpy(),
                            nearest["d"].to_numpy(),
                        ),
                        -50.0,
                        50.0,
                    )
                )
                n_theo = np.asarray(
                    tool_life(spec, nearest["V"].to_numpy(), nearest["f"].to_numpy(), nearest["d"].to_numpy()),
                    dtype=float,
                )
                near_disp = pd.DataFrame(
                    {
                        "Kaynak": nearest["source"].map(_source_label),
                        "V (m/dak)": nearest["V"],
                        "f (mm/dev)": nearest["f"],
                        "d (mm)": nearest["d"],
                        "Ölçülen T (dak)": nearest["T"],
                        "Model T (dak)": n_pred,
                        "Teori T (dak)": n_theo,
                        "Model Sapması (%)": (n_pred - nearest["T"]) / nearest["T"] * 100.0,
                        "Log Uzaklık": nearest["log_uzaklık"],
                    }
                )
                st.dataframe(
                    near_disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "V (m/dak)": st.column_config.NumberColumn(format="%.2f"),
                        "f (mm/dev)": st.column_config.NumberColumn(format="%.3f"),
                        "d (mm)": st.column_config.NumberColumn(format="%.2f"),
                        "Ölçülen T (dak)": st.column_config.NumberColumn(format="%.2f"),
                        "Model T (dak)": st.column_config.NumberColumn(format="%.2f"),
                        "Teori T (dak)": st.column_config.NumberColumn(format="%.2f"),
                        "Model Sapması (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        "Log Uzaklık": st.column_config.NumberColumn(format="%.4f"),
                    },
                )
            else:
                st.warning("Bu takım için veri noktası bulunamadı.")

    # ========== 2. MODEL & GRADIENT DESCENT ==========
    with tabs[1]:
        diag = tool_res["diagnosis"]
        render_status_banner(diag["status"], diag["level"], diag["message"])

        if tool_res["auto_tune"] is not None:
            render_doc_note(
                "Otomatik Hiperparametre Seçimi (5-Katlı CV + 1-SE Kuralı)",
                f"Seçilen yapı: <strong>degree = {tool_res['degree']}</strong>, "
                f"<strong>λ = {tool_res['l2']:g}</strong>, "
                f"<strong>CV RMSE = {tool_res['auto_tune']['best_cv_rmse']:.4f}</strong>. "
                f"{tool_res['auto_tune']['rule_note']}",
            )
            st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        g1, g2 = st.columns(2)
        with g1:
            with st.container(border=True):
                render_section_header(
                    "Eğitim ve Doğrulama Kayıp Eğrisi",
                    f"Optimizatör: {optimizer} · En iyi epoch: {model.best_epoch_}",
                )
                hist = model.history_
                ep_axis = list(range(len(hist["train_loss"])))
                fig_loss = go.Figure()
                fig_loss.add_trace(
                    go.Scatter(
                        x=ep_axis,
                        y=hist["train_loss"],
                        name="Eğitim Kaybı (Train)",
                        mode="lines",
                        line=dict(color=PALETTE["primary"], width=2.2),
                    )
                )
                fig_loss.add_trace(
                    go.Scatter(
                        x=ep_axis,
                        y=hist["val_loss"],
                        name="Doğrulama Kaybı (Val)",
                        mode="lines",
                        line=dict(color=PALETTE["warning"], width=2.2),
                    )
                )
                best_ep = model.best_epoch_
                if 0 <= best_ep < len(hist["val_loss"]):
                    fig_loss.add_trace(
                        go.Scatter(
                            x=[best_ep],
                            y=[hist["val_loss"][best_ep]],
                            mode="markers+text",
                            name=f"Early-stop ({best_ep})",
                            text=[f"En iyi: {best_ep}"],
                            textposition="top center",
                            textfont=dict(color="#FDA4AF", size=11),
                            marker=dict(color=PALETTE["danger"], size=10, symbol="diamond"),
                        )
                    )
                fig_loss.update_layout(xaxis_title="Epoch", yaxis_title="Kayıp (0.5·MSE + L2)")
                apply_plotly_theme(fig_loss, height=350)
                fig_loss.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                st.plotly_chart(fig_loss, width="stretch")

        with g2:
            with st.container(border=True):
                comp = tool_res["gd_comparison"]
                render_section_header(
                    "Düz GD vs İyileştirilmiş GD Yakınsama",
                    f"Val RMSE — Düz: {comp['plain_val_rmse']:.4f} | İyileştirilmiş: {comp['improved_val_rmse']:.4f}",
                )
                fig_cmp = go.Figure()
                p_loss = [v if np.isfinite(v) else None for v in comp["plain_history"]["val_loss"]]
                i_loss = [v if np.isfinite(v) else None for v in comp["improved_history"]["val_loss"]]
                fig_cmp.add_trace(
                    go.Scatter(
                        x=list(range(len(p_loss))),
                        y=p_loss,
                        name=f"Düz GD (ölçeksiz, lr={comp['plain_lr']})",
                        line=dict(color=PALETTE["danger"], dash="dash", width=2),
                    )
                )
                fig_cmp.add_trace(
                    go.Scatter(
                        x=list(range(len(i_loss))),
                        y=i_loss,
                        name="İyileştirilmiş (Scaler+Adam+L2+ES)",
                        line=dict(color=PALETTE["success"], width=2.5),
                    )
                )
                fig_cmp.update_layout(
                    xaxis_title="Epoch",
                    yaxis_title="Doğrulama Kaybı (log)",
                    yaxis_type="log",
                )
                apply_plotly_theme(fig_cmp, height=350)
                fig_cmp.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                st.plotly_chart(fig_cmp, width="stretch")

        t1, t2 = st.columns(2)
        with t1:
            with st.container(border=True):
                cf = tool_res["closed_form"]
                render_section_header(
                    "GD vs Kapalı Form (Ridge) Katsayıları",
                    f"Maksimum mutlak fark: {cf['max_diff']:.2e}",
                )
                coef_rows = []
                for name, wg, wc in zip(cf["feature_names"], model.w_, cf["w_scaled"]):
                    coef_rows.append(
                        {"Özellik": name, "GD": wg, "Kapalı Form": wc, "|Fark|": abs(wg - wc)}
                    )
                coef_rows.append(
                    {
                        "Özellik": "bias (b)",
                        "GD": model.b_,
                        "Kapalı Form": cf["b_scaled"],
                        "|Fark|": abs(model.b_ - cf["b_scaled"]),
                    }
                )
                st.dataframe(
                    pd.DataFrame(coef_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "GD": st.column_config.NumberColumn(format="%.5f"),
                        "Kapalı Form": st.column_config.NumberColumn(format="%.5f"),
                        "|Fark|": st.column_config.NumberColumn(format="%.2e"),
                    },
                )

        with t2:
            with st.container(border=True):
                render_section_header(
                    "Öğrenilen Taylor Sabitleri vs Literatür",
                    f"{spec.key} malzemesi için ham katsayılardan geri çözülen parametreler",
                )
                learned = tool_res["taylor_learned"]
                if learned is not None:
                    p_rows = []
                    for p_key, true_val in (("n", spec.n), ("C", spec.C), ("a", spec.a), ("b", spec.b)):
                        lv = learned[p_key]
                        p_rows.append(
                            {
                                "Parametre": p_key,
                                "Literatür": true_val,
                                "Öğrenilen (GD)": lv,
                                "Fark (%)": _safe_pct_diff(lv, true_val),
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(p_rows),
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "Literatür": st.column_config.NumberColumn(format="%.4f"),
                            "Öğrenilen (GD)": st.column_config.NumberColumn(format="%.4f"),
                            "Fark (%)": st.column_config.NumberColumn(format="%+.2f%%"),
                        },
                    )
                else:
                    st.info("degree=2 seçili olduğu için katsayılar doğrudan (n, C, a, b) olarak çözülmez.")

        with st.container(border=True):
            render_section_header(
                "Öğrenme Eğrisi (Learning Curve)",
                "Eğitim veri miktarı arttıkça bias–variance dengesinin değişimi",
            )
            lc_df = tool_res["learning_curve"]
            fig_lc = go.Figure()
            fig_lc.add_trace(
                go.Scatter(
                    x=lc_df["n_train"],
                    y=lc_df["train_rmse"],
                    mode="lines+markers",
                    name="Eğitim RMSE (log)",
                    line=dict(color=PALETTE["primary"], width=2.4),
                    marker=dict(size=7),
                )
            )
            fig_lc.add_trace(
                go.Scatter(
                    x=lc_df["n_train"],
                    y=lc_df["val_rmse"],
                    mode="lines+markers",
                    name="Doğrulama RMSE (log)",
                    line=dict(color=PALETTE["warning"], width=2.4),
                    marker=dict(size=7),
                )
            )
            fig_lc.update_layout(xaxis_title="Eğitim Gözlemi Sayısı", yaxis_title="RMSE (ln T)")
            apply_plotly_theme(fig_lc, height=320)
            fig_lc.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
            st.plotly_chart(fig_lc, width="stretch")

        if tool_res["auto_tune"] is not None:
            with st.container(border=True):
                render_section_header(
                    "5-Katlı Çapraz Doğrulama (CV) Sonuç Tablosu",
                    "degree × λ ızgarası için ortalama doğrulama hatası sıralaması",
                )
                cv_disp = tool_res["auto_tune"]["cv_table"].rename(
                    columns={
                        "degree": "Derece",
                        "l2": "L2 (λ)",
                        "cv_rmse_mean": "CV RMSE Ort.",
                        "cv_rmse_std": "CV RMSE Std.",
                        "cv_se": "Standart Hata (SE)",
                    }
                )
                st.dataframe(
                    cv_disp,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "L2 (λ)": st.column_config.NumberColumn(format="%.4g"),
                        "CV RMSE Ort.": st.column_config.NumberColumn(format="%.4f"),
                        "CV RMSE Std.": st.column_config.NumberColumn(format="%.4f"),
                        "Standart Hata (SE)": st.column_config.NumberColumn(format="%.4f"),
                    },
                )

    # ========== 3. SAPMA ANALİZİ ==========
    with tabs[2]:
        tool_pred = pred_df[pred_df["tool"] == selected_tool].reset_index(drop=True)
        if len(tool_pred) == 0:
            st.warning("Sapma analizi için veri bulunamadı.")
        else:
            over20 = int(np.sum(np.abs(tool_pred["sapma_model_%"]) > 20.0))
            over20_pct = over20 / len(tool_pred) * 100.0
            mad_model = float(np.mean(np.abs(tool_pred["sapma_model_%"])))
            mad_theo = float(np.mean(np.abs(tool_pred["sapma_teori_%"])))

            sc1, sc2, sc3, sc4 = st.columns(4)
            with sc1:
                render_kpi_card("Toplam Gözlem", f"{len(tool_pred)}", subtext=f"{selected_tool} takımı", accent=PALETTE["primary"])
            with sc2:
                render_kpi_card(
                    "Model Ort. Mutlak Sapma",
                    f"{mad_model:.2f}%",
                    subtext="Veriye göre ortalama |hata|",
                    accent=PALETTE["success"],
                    badge_text="İYİ" if mad_model <= 15 else "ORTA",
                    badge_tone="good" if mad_model <= 15 else "warn",
                )
            with sc3:
                render_kpi_card(
                    "Teori Ort. Mutlak Sapma",
                    f"{mad_theo:.2f}%",
                    subtext="Literatür Taylor referansı",
                    accent=PALETTE["warning"],
                )
            with sc4:
                render_kpi_card(
                    "|Sapma| > %20 Gözlem",
                    f"{over20} ({over20_pct:.1f}%)",
                    subtext="Eşik dışı yüksek sapma",
                    accent=PALETTE["danger"],
                    badge_text="DİKKAT" if over20_pct > 20 else "KONTROLDE",
                    badge_tone="bad" if over20_pct > 20 else "good",
                )

            p1, p2 = st.columns(2)
            with p1:
                with st.container(border=True):
                    render_section_header(
                        "Sapma Dağılımı Histogramı",
                        "±%20 referans eşikleri ile model ve teori hata dağılımı",
                    )
                    fig_hist = go.Figure()
                    fig_hist.add_trace(
                        go.Histogram(
                            x=tool_pred["sapma_model_%"],
                            nbinsx=28,
                            name="Model − Veri (%)",
                            opacity=0.78,
                            marker_color=PALETTE["primary"],
                        )
                    )
                    fig_hist.add_trace(
                        go.Histogram(
                            x=tool_pred["sapma_teori_%"],
                            nbinsx=28,
                            name="Teori − Veri (%)",
                            opacity=0.50,
                            marker_color=PALETTE["warning"],
                        )
                    )
                    fig_hist.add_vline(x=-20, line_dash="dot", line_color=PALETTE["danger"], line_width=1.5)
                    fig_hist.add_vline(x=20, line_dash="dot", line_color=PALETTE["danger"], line_width=1.5)
                    fig_hist.update_layout(barmode="overlay", xaxis_title="Sapma (%)", yaxis_title="Frekans")
                    apply_plotly_theme(fig_hist, height=370)
                    fig_hist.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                    st.plotly_chart(fig_hist, width="stretch")

            with p2:
                with st.container(border=True):
                    render_section_header(
                        "Log–Log Parity Grafiği (±%20 Bant)",
                        "Kusursuz y = x çizgisine yakınlık ve veri kaynağı dağılımı",
                    )
                    min_t = float(max(min(tool_pred["T_veri"].min(), tool_pred["T_model"].min()) * 0.8, 0.1))
                    max_t = float(max(tool_pred["T_veri"].max(), tool_pred["T_model"].max()) * 1.2)
                    ref_x = np.logspace(np.log10(min_t), np.log10(max_t), 50)
                    fig_par = go.Figure()
                    fig_par.add_trace(
                        go.Scatter(
                            x=np.concatenate([ref_x, ref_x[::-1]]),
                            y=np.concatenate([ref_x * 1.2, ref_x[::-1] * 0.8]),
                            fill="toself",
                            fillcolor="rgba(16, 185, 129, 0.14)",
                            line=dict(color="rgba(16,185,129,0)"),
                            name="±%20 Bant",
                            hoverinfo="skip",
                        )
                    )
                    fig_par.add_trace(
                        go.Scatter(
                            x=ref_x,
                            y=ref_x,
                            mode="lines",
                            name="y = x",
                            line=dict(color="#E2E8F0", dash="dash", width=1.6),
                        )
                    )
                    src_palette = {
                        "sentetik": PALETTE["primary"],
                        "literatür_anchor": PALETTE["warning"],
                        "kullanıcı": PALETTE["purple"],
                        "kullanıcı_csv": "#22D3EE",
                        "sensör_sim": PALETTE["danger"],
                    }
                    for src_name, grp in tool_pred.groupby("source"):
                        fig_par.add_trace(
                            go.Scatter(
                                x=grp["T_veri"],
                                y=grp["T_model"],
                                mode="markers",
                                name=_source_label(str(src_name)),
                                marker=dict(
                                    size=7,
                                    opacity=0.88,
                                    color=src_palette.get(str(src_name), PALETTE["primary"]),
                                    line=dict(color="#0B1120", width=0.6),
                                ),
                            )
                        )
                    fig_par.update_layout(
                        xaxis_title="Ölçülen / Veri T (dak)",
                        yaxis_title="Model Tahmini T (dak)",
                        xaxis_type="log",
                        yaxis_type="log",
                    )
                    apply_plotly_theme(fig_par, height=370)
                    fig_par.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
                    st.plotly_chart(fig_par, width="stretch")

            with st.container(border=True):
                h_l, h_r = st.columns([2.2, 1.0])
                with h_l:
                    render_section_header(
                        "Nokta Bazında Sapma Tablosu",
                        "|sapma| > %20 olan gözlemler kırmızı tonla vurgulanır",
                    )
                only_outliers = h_r.toggle("Yalnızca |sapma| > %20 olanlar", value=False)

                disp = pd.DataFrame(
                    {
                        "Takım": tool_pred["tool"],
                        "Kaynak": tool_pred["source"].map(_source_label),
                        "V (m/dak)": tool_pred["V"],
                        "f (mm/dev)": tool_pred["f"],
                        "d (mm)": tool_pred["d"],
                        "Veri T (dak)": tool_pred["T_veri"],
                        "Teori T (dak)": tool_pred["T_teori"],
                        "Model T (dak)": tool_pred["T_model"],
                        "Model Sapma (%)": tool_pred["sapma_model_%"],
                        "Teori Sapma (%)": tool_pred["sapma_teori_%"],
                    }
                )
                if only_outliers:
                    disp = disp[
                        (disp["Model Sapma (%)"].abs() > 20.0) | (disp["Teori Sapma (%)"].abs() > 20.0)
                    ].reset_index(drop=True)

                styled = (
                    disp.style.format(
                        {
                            "V (m/dak)": "{:.2f}",
                            "f (mm/dev)": "{:.3f}",
                            "d (mm)": "{:.2f}",
                            "Veri T (dak)": "{:.2f}",
                            "Teori T (dak)": "{:.2f}",
                            "Model T (dak)": "{:.2f}",
                            "Model Sapma (%)": "{:+.2f}%",
                            "Teori Sapma (%)": "{:+.2f}%",
                        }
                    ).map(highlight_deviation_dark, subset=["Model Sapma (%)", "Teori Sapma (%)"])
                )
                st.dataframe(styled, width="stretch", height=380, hide_index=True)

    # ========== 4. DOĞRULUK PANELİ ==========
    with tabs[3]:
        all_test_y, all_test_model, all_test_theo = [], [], []
        metric_rows = []
        cmp_rows = []
        for key in TOOL_KEYS:
            res_k = results[key]
            te_df = res_k["splits"]["test"]
            if len(te_df) == 0:
                continue
            yk = np.log(te_df["T"].to_numpy(dtype=float))
            pk = np.clip(
                res_k["model"].predict_raw(te_df["V"].to_numpy(), te_df["f"].to_numpy(), te_df["d"].to_numpy()),
                -50.0,
                50.0,
            )
            tk = np.log(
                np.asarray(
                    tool_life(TOOLS[key], te_df["V"].to_numpy(), te_df["f"].to_numpy(), te_df["d"].to_numpy()),
                    dtype=float,
                )
            )
            all_test_y.append(yk)
            all_test_model.append(pk)
            all_test_theo.append(tk)

            for split_name in ("train", "val", "test"):
                m = res_k["metrics"][split_name]
                metric_rows.append(
                    {
                        "Takım": key,
                        "Küme": SPLIT_LABELS.get(split_name, split_name),
                        "N": len(res_k["splits"][split_name]),
                        "R² (log)": m["r2_log"],
                        "R² (T)": m["r2_T"],
                        "RMSE (log)": m["rmse_log"],
                        "RMSE (dak)": m["rmse_T"],
                        "MAE (dak)": m["mae_T"],
                        "MAPE (%)": m["mape_T"],
                        "±%15 İçi (%)": m["within_15_pct"],
                        "Doğruluk (%)": m["accuracy_pct"],
                    }
                )
            m_mod = compute_log_and_linear_metrics(yk, pk)
            m_th = compute_log_and_linear_metrics(yk, tk)
            cmp_rows.append(
                {
                    "Takım": key,
                    "Model Doğruluk (%)": m_mod["accuracy_pct"],
                    "Teori Doğruluk (%)": m_th["accuracy_pct"],
                    "Model R² (log)": m_mod["r2_log"],
                    "Teori R² (log)": m_th["r2_log"],
                    "Model ±%15 (%)": m_mod["within_15_pct"],
                    "Teori ±%15 (%)": m_th["within_15_pct"],
                }
            )

        if all_test_y:
            y_all_log = np.concatenate(all_test_y)
            p_all_log = np.concatenate(all_test_model)
            t_all_log = np.concatenate(all_test_theo)
            overall_mod = compute_log_and_linear_metrics(y_all_log, p_all_log)
            overall_theo = compute_log_and_linear_metrics(y_all_log, t_all_log)

            a1, a2, a3, a4 = st.columns(4)
            with a1:
                acc_delta = overall_mod["accuracy_pct"] - overall_theo["accuracy_pct"]
                render_kpi_card(
                    "Genel Test Doğruluğu",
                    f"{overall_mod['accuracy_pct']:.1f}%",
                    subtext="100 − MAPE (tüm takımlar)",
                    accent=PALETTE["success"],
                    badge_text=f"{acc_delta:+.1f}% vs teori",
                    badge_tone="good" if acc_delta >= -1.0 else "warn",
                )
            with a2:
                render_kpi_card(
                    "Genel Test R² (log)",
                    f"{overall_mod['r2_log']:.4f}",
                    subtext=f"Teori R²: {overall_theo['r2_log']:.4f}",
                    accent=PALETTE["primary"],
                    badge_text="YÜKSEK" if overall_mod["r2_log"] >= 0.85 else "ORTA",
                    badge_tone="good" if overall_mod["r2_log"] >= 0.85 else "warn",
                )
            with a3:
                render_kpi_card(
                    "±%15 Bant İçi Oranı",
                    f"{overall_mod['within_15_pct']:.1f}%",
                    subtext=f"Test kümesi: {len(y_all_log)} gözlem",
                    accent=PALETTE["purple"],
                )
            with a4:
                render_kpi_card(
                    "Genel Test MAPE",
                    f"{overall_mod['mape_T']:.2f}%",
                    subtext=f"Teori MAPE: {overall_theo['mape_T']:.2f}%",
                    accent=PALETTE["warning"],
                )

            with st.container(border=True):
                render_section_header(
                    "Performans Göstergeleri (Test Kümesi)",
                    "Üç kesici takımın birleşik test kümesindeki doğruluk ve açıklanan varyans",
                )
                fig_g = make_subplots(
                    rows=1,
                    cols=2,
                    specs=[[{"type": "indicator"}, {"type": "indicator"}]],
                )
                fig_g.add_trace(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=overall_mod["accuracy_pct"],
                        delta={"reference": overall_theo["accuracy_pct"], "suffix": "% (vs teori)"},
                        title={"text": "Genel Doğruluk Oranı (%)", "font": {"color": "#E2E8F0", "size": 14}},
                        number={"font": {"color": "#F8FAFC", "family": "JetBrains Mono, monospace"}, "suffix": "%"},
                        gauge={
                            "axis": {"range": [0, 100], "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8"}},
                            "bar": {"color": PALETTE["success"]},
                            "bgcolor": "rgba(15, 23, 42, 0.7)",
                            "borderwidth": 1,
                            "bordercolor": "rgba(148, 163, 184, 0.2)",
                            "steps": [
                                {"range": [0, 60], "color": "rgba(244, 63, 94, 0.20)"},
                                {"range": [60, 80], "color": "rgba(245, 158, 11, 0.20)"},
                                {"range": [80, 100], "color": "rgba(16, 185, 129, 0.22)"},
                            ],
                        },
                    ),
                    row=1,
                    col=1,
                )
                fig_g.add_trace(
                    go.Indicator(
                        mode="gauge+number+delta",
                        value=max(overall_mod["r2_log"], 0.0),
                        delta={"reference": overall_theo["r2_log"]},
                        title={"text": "Genel R² (log ölçek)", "font": {"color": "#E2E8F0", "size": 14}},
                        number={"valueformat": ".4f", "font": {"color": "#F8FAFC", "family": "JetBrains Mono, monospace"}},
                        gauge={
                            "axis": {"range": [0, 1], "tickcolor": "#64748B", "tickfont": {"color": "#94A3B8"}},
                            "bar": {"color": PALETTE["primary"]},
                            "bgcolor": "rgba(15, 23, 42, 0.7)",
                            "borderwidth": 1,
                            "bordercolor": "rgba(148, 163, 184, 0.2)",
                            "steps": [
                                {"range": [0, 0.70], "color": "rgba(244, 63, 94, 0.20)"},
                                {"range": [0.70, 0.85], "color": "rgba(245, 158, 11, 0.20)"},
                                {"range": [0.85, 1.00], "color": "rgba(56, 189, 248, 0.22)"},
                            ],
                        },
                    ),
                    row=1,
                    col=2,
                )
                apply_plotly_theme(fig_g, height=295)
                fig_g.update_layout(margin=dict(l=30, r=30, t=42, b=16))
                st.plotly_chart(fig_g, width="stretch")

            with st.container(border=True):
                render_section_header(
                    "Model–Veri vs Teori–Veri Doğruluk Karşılaştırması",
                    "Takım bazında test kümesi doğruluk oranı ve ±%15 bant içi başarısı",
                )
                st.dataframe(
                    pd.DataFrame(cmp_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Model Doğruluk (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                        "Teori Doğruluk (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                        "Model R² (log)": st.column_config.NumberColumn(format="%.4f"),
                        "Teori R² (log)": st.column_config.NumberColumn(format="%.4f"),
                        "Model ±%15 (%)": st.column_config.NumberColumn(format="%.1f%%"),
                        "Teori ±%15 (%)": st.column_config.NumberColumn(format="%.1f%%"),
                    },
                )

            with st.container(border=True):
                render_section_header(
                    "Takım ve Küme Bazında Detaylı Metrikler",
                    "Eğitim, Doğrulama ve Test kümelerinin tüm hata ve uyum istatistikleri",
                )
                st.dataframe(
                    pd.DataFrame(metric_rows),
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "R² (log)": st.column_config.NumberColumn(format="%.4f"),
                        "R² (T)": st.column_config.NumberColumn(format="%.4f"),
                        "RMSE (log)": st.column_config.NumberColumn(format="%.4f"),
                        "RMSE (dak)": st.column_config.NumberColumn(format="%.2f"),
                        "MAE (dak)": st.column_config.NumberColumn(format="%.2f"),
                        "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                        "±%15 İçi (%)": st.column_config.NumberColumn(format="%.1f%%"),
                        "Doğruluk (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                    },
                )
        else:
            st.warning("Test kümesi bulunamadı.")

    # ========== 5. 3B PARAMETRE YÜZEYİ ==========
    with tabs[4]:
        with st.container(border=True):
            ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.2, 1.5, 1.0, 1.0])
            axis_pair = ctrl1.selectbox("Eksen Çifti", ["(V, f)", "(V, d)", "(f, d)"], index=0)
            show_theory = ctrl3.checkbox("Teori yüzeyini göster", value=True)
            use_log_z = ctrl4.checkbox("Z ekseni: log10(T)", value=True)

            if axis_pair == "(V, f)":
                fixed_name, x_name, y_name = "d", "V (m/dak)", "f (mm/dev)"
                fixed_val = ctrl2.slider("Sabit d (mm)", float(spec.d_range[0]), float(spec.d_range[1]), float(d_in), 0.05)
                xs = np.linspace(spec.v_range[0], spec.v_range[1], 50)
                ys = np.linspace(spec.f_range[0], spec.f_range[1], 50)
                XX, YY = np.meshgrid(xs, ys)
                VV, FF, DD = XX, YY, np.full_like(XX, fixed_val)
            elif axis_pair == "(V, d)":
                fixed_name, x_name, y_name = "f", "V (m/dak)", "d (mm)"
                fixed_val = ctrl2.slider("Sabit f (mm/dev)", float(spec.f_range[0]), float(spec.f_range[1]), float(f_in), 0.01)
                xs = np.linspace(spec.v_range[0], spec.v_range[1], 50)
                ys = np.linspace(spec.d_range[0], spec.d_range[1], 50)
                XX, YY = np.meshgrid(xs, ys)
                VV, FF, DD = XX, np.full_like(XX, fixed_val), YY
            else:
                fixed_name, x_name, y_name = "V", "f (mm/dev)", "d (mm)"
                fixed_val = ctrl2.slider("Sabit V (m/dak)", float(spec.v_range[0]), float(spec.v_range[1]), float(V_in), 1.0)
                xs = np.linspace(spec.f_range[0], spec.f_range[1], 50)
                ys = np.linspace(spec.d_range[0], spec.d_range[1], 50)
                XX, YY = np.meshgrid(xs, ys)
                VV, FF, DD = np.full_like(XX, fixed_val), XX, YY

        t_cap = 3.0 * float(df_tool["T"].max()) if len(df_tool) > 0 else 1000.0
        z_model_lin = np.exp(
            np.clip(model.predict_raw(VV.ravel(), FF.ravel(), DD.ravel()), -50.0, 50.0)
        ).reshape(XX.shape)
        z_theo_lin = np.asarray(tool_life(spec, VV, FF, DD), dtype=float)

        z_model_clipped = np.where((z_model_lin > 0) & (z_model_lin <= t_cap), z_model_lin, np.nan)
        z_theo_clipped = np.where((z_theo_lin > 0) & (z_theo_lin <= t_cap), z_theo_lin, np.nan)

        z_model = np.log10(z_model_clipped) if use_log_z else z_model_clipped
        z_theo = np.log10(z_theo_clipped) if use_log_z else z_theo_clipped
        z_label = "log10(T [dak])" if use_log_z else "T (dak)"

        with st.container(border=True):
            fig_3d = go.Figure()
            fig_3d.add_trace(
                go.Surface(
                    x=XX,
                    y=YY,
                    z=z_model,
                    colorscale="Viridis",
                    name="ML Modeli",
                    colorbar=dict(
                        title=dict(text=z_label, font=dict(color="#E2E8F0")),
                        tickfont=dict(color="#94A3B8"),
                        x=1.01,
                    ),
                    opacity=0.92,
                )
            )
            if show_theory:
                fig_3d.add_trace(
                    go.Surface(
                        x=XX,
                        y=YY,
                        z=z_theo,
                        colorscale="YlOrRd",
                        showscale=False,
                        opacity=0.40,
                        name="Taylor Teorisi",
                    )
                )

            if len(df_tool) > 0:
                near_mask = (df_tool[fixed_name] >= fixed_val * 0.75) & (df_tool[fixed_name] <= fixed_val * 1.25)
                pts = df_tool[near_mask]
                if len(pts) > 0:
                    px = pts["V"] if x_name.startswith("V") else pts["f"]
                    py = pts["f"] if y_name.startswith("f") else pts["d"]
                    pz = np.log10(pts["T"]) if use_log_z else pts["T"]
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=px,
                            y=py,
                            z=pz,
                            mode="markers",
                            name=f"Veri (±%25 {fixed_name})",
                            marker=dict(size=4.5, color="#F8FAFC", line=dict(color="#0B1120", width=1)),
                        )
                    )

            apply_3d_theme(
                fig_3d,
                x_title=x_name,
                y_title=y_name,
                z_title=z_label,
                height=580,
                title=f"{selected_tool} — 3B Takım Ömrü Yüzeyi (Sabit {fixed_name} = {fixed_val:.3g}, Üst Sınır = {t_cap:.0f} dak)",
            )
            st.plotly_chart(fig_3d, width="stretch")

        with st.container(border=True):
            render_section_header(
                "2B Eş-Ömür (Kontur) Haritası",
                f"ML modeli tahminlerinin {x_name} – {y_name} düzlemindeki eş değer eğrileri",
            )
            fig_cnt = go.Figure(
                data=go.Contour(
                    x=xs,
                    y=ys,
                    z=z_model,
                    colorscale="Viridis",
                    contours=dict(showlabels=True, labelfont=dict(size=10, color="#F8FAFC")),
                    colorbar=dict(
                        title=dict(text=z_label, font=dict(color="#E2E8F0")),
                        tickfont=dict(color="#94A3B8"),
                    ),
                )
            )
            fig_cnt.update_layout(xaxis_title=x_name, yaxis_title=y_name)
            apply_plotly_theme(fig_cnt, height=390)
            st.plotly_chart(fig_cnt, width="stretch")

    # ========== 6. VERİ HAVUZU ==========
    with tabs[5]:
        left, right = st.columns([1.1, 1.0])
        with left:
            with st.container(border=True):
                render_section_header(
                    "Yeni Ölçüm Ekle",
                    "Eklenen kayıt kullanıcı veri havuzuna yazılır ve tüm modeller anında yenilenir",
                )
                with st.form("add_measurement_form", clear_on_submit=True):
                    fc1, fc2 = st.columns(2)
                    m_tool = fc1.selectbox("Takım", options=list(TOOL_KEYS), index=list(TOOL_KEYS).index(selected_tool))
                    m_T = fc2.number_input("Ölçülen Ömür T (dak)", min_value=0.01, max_value=5000.0, value=25.0, step=0.5)
                    fc3, fc4, fc5 = st.columns(3)
                    m_V = fc3.number_input("V (m/dak)", min_value=0.1, max_value=5000.0, value=float(V_in), step=1.0)
                    m_f = fc4.number_input("f (mm/dev)", min_value=0.01, max_value=5.0, value=float(f_in), step=0.01)
                    m_d = fc5.number_input("d (mm)", min_value=0.01, max_value=50.0, value=float(d_in), step=0.1)
                    submitted = st.form_submit_button("Ölçümü Ekle ve Modeli Yenile", type="primary", width="stretch")
                    if submitted:
                        try:
                            append_measurement(m_tool, m_V, m_f, m_d, m_T, source="kullanıcı")
                            st.session_state["sig"] = data_signature()
                            st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
                            st.success("Ölçüm eklendi; modeller ve grafikler yenileniyor.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Ekleme hatası: {exc}")

        with right:
            with st.container(border=True):
                render_section_header(
                    "CSV İçe Aktar / Sıfırla",
                    "Toplu deney verisi yükleme ve kullanıcı kayıt yönetimi",
                )
                st.markdown(
                    '<div style="margin-bottom:0.45rem;">'
                    '<span style="font-size:0.76rem;color:#94A3B8;margin-right:0.35rem;">Gerekli sütunlar:</span>'
                    '<span class="schema-pill">tool</span>'
                    '<span class="schema-pill">V</span>'
                    '<span class="schema-pill">f</span>'
                    '<span class="schema-pill">d</span>'
                    '<span class="schema-pill">T</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )
                uploaded = st.file_uploader("CSV dosyası seçin", type=["csv"], label_visibility="collapsed")
                if uploaded is not None:
                    try:
                        up_df = pd.read_csv(uploaded)
                        if st.button("Yüklenen CSV'yi Havuza Ekle", width="stretch"):
                            added = import_csv(up_df)
                            st.session_state["sig"] = data_signature()
                            st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
                            st.success(f"{added} satır kullanıcı veri havuzuna eklendi.")
                            st.rerun()
                    except Exception as exc:
                        st.error(f"CSV okuma hatası: {exc}")

                if st.button("Kullanıcı verilerini sıfırla", width="stretch"):
                    reset_user_data()
                    st.session_state["sig"] = data_signature()
                    st.session_state["last_updated"] = datetime.now().strftime("%H:%M:%S")
                    st.rerun()
                user_count = (
                    int(df_all["source"].isin(["kullanıcı", "kullanıcı_csv", "sensör_sim"]).sum())
                    if len(df_all) > 0
                    else 0
                )
                st.caption(f"Kullanıcı / sensör kaydı: **{user_count}** satır · Dosya: `{USER_CSV.name}`")

        with st.container(border=True):
            fh_l, fh_r = st.columns([1.4, 1.4])
            with fh_l:
                render_section_header(
                    "Birleşik Veri Havuzu",
                    "Sentetik, literatür anchor ve kullanıcı kayıtlarının tamamı",
                )
            avail_sources = sorted(df_all["source"].dropna().astype(str).unique().tolist()) if len(df_all) > 0 else []
            sel_sources = fh_r.multiselect(
                "Kaynak filtresi",
                options=avail_sources,
                default=avail_sources,
                format_func=_source_label,
                label_visibility="collapsed",
                placeholder="Kaynak seçin...",
            )

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "Veri Havuzunu İndir (CSV)",
                data=df_all.to_csv(index=False).encode("utf-8"),
                file_name="kesici_takim_veri_havuzu.csv",
                mime="text/csv",
                width="stretch",
            )
            dl2.download_button(
                "Tahmin ve Sapmaları İndir (CSV)",
                data=pred_df.to_csv(index=False).encode("utf-8"),
                file_name="kesici_takim_tahmin_sapma.csv",
                mime="text/csv",
                width="stretch",
            )

            df_filt = df_all[df_all["source"].isin(sel_sources)] if sel_sources else df_all.iloc[0:0]
            pool_disp = pd.DataFrame(
                {
                    "Takım": df_filt["tool"],
                    "Kaynak": df_filt["source"].map(_source_label),
                    "V (m/dak)": df_filt["V"],
                    "f (mm/dev)": df_filt["f"],
                    "d (mm)": df_filt["d"],
                    "T (dak)": df_filt["T"],
                }
            )
            st.dataframe(
                pool_disp,
                width="stretch",
                height=320,
                hide_index=True,
                column_config={
                    "V (m/dak)": st.column_config.NumberColumn(format="%.2f"),
                    "f (mm/dev)": st.column_config.NumberColumn(format="%.4f"),
                    "d (mm)": st.column_config.NumberColumn(format="%.2f"),
                    "T (dak)": st.column_config.NumberColumn(format="%.2f"),
                },
            )

        with st.container(border=True):
            render_section_header(
                "Literatür Referans Tablosu ve Kaynaklar",
                "Groover (Tablo 23.2) ve Kalpakjian ders kitaplarından derlenen takım sabitleri",
            )
            lit_df = literature_table(write_if_missing=True)
            lit_disp = pd.DataFrame(
                {
                    "Takım": lit_df["tool"],
                    "İş Parçası": lit_df["workpiece"],
                    "n": lit_df["n"],
                    "C (m/dak)": lit_df["C"],
                    "n Aralığı": lit_df.apply(lambda r: f"{r['n_min']:.2f} – {r['n_max']:.2f}", axis=1),
                    "Referans (f₀ / d₀)": lit_df.apply(lambda r: f"{r['f_ref']:.2f} / {r['d_ref']:.1f}", axis=1),
                    "Kaynak": lit_df["source"],
                    "Not": lit_df["note"],
                }
            )
            st.dataframe(
                lit_disp,
                width="stretch",
                hide_index=True,
                column_config={
                    "n": st.column_config.NumberColumn(format="%.3f"),
                    "C (m/dak)": st.column_config.NumberColumn(format="%.0f"),
                },
            )

    # ========== 7. MATEMATİKSEL TEORİ ==========
    with tabs[6]:
        # Kart 1: Taylor Denklemi
        with st.container(border=True):
            render_section_header(
                "1 · Genişletilmiş Taylor Takım Ömrü Denklemi",
                "Kesme hızı, ilerleme ve talaş derinliğinin takım ömrü üzerindeki birleşik etkisi",
            )
            th_l, th_r = st.columns([1.05, 1.15])
            with th_l:
                render_formula_header("TAYLOR BAĞINTISI")
                st.latex(r"V \cdot T^n \cdot \left(\frac{f}{f_0}\right)^a \cdot \left(\frac{d}{d_0}\right)^b = C")
                render_formula_header("AÇIK ÖMÜR ÇÖZÜMÜ")
                st.latex(r"T = \left[\frac{C}{V \cdot (f/f_0)^a \cdot (d/d_0)^b}\right]^{1/n}")
            with th_r:
                sym_df = pd.DataFrame(
                    [
                        {"Sembol": "V", "Birim": "m/dak", "Açıklama": "Kesme hızı (en baskın parametre)"},
                        {"Sembol": "T", "Birim": "dak", "Açıklama": "Takım ömrü (ISO 3685: VB = 0.3 mm)"},
                        {"Sembol": "f / f₀", "Birim": "mm/dev", "Açıklama": f"İlerleme (referans f₀ = {F0_REF})"},
                        {"Sembol": "d / d₀", "Birim": "mm", "Açıklama": f"Talaş derinliği (referans d₀ = {D0_REF})"},
                        {"Sembol": "n, a, b, C", "Birim": "ampirik", "Açıklama": "Takım–iş parçası çiftine özgü sabitler"},
                    ]
                )
                st.dataframe(sym_df, width="stretch", hide_index=True)

        # Kart 2: Log-Lineerleştirme
        with st.container(border=True):
            render_section_header(
                "2 · Log–Lineerleştirme ve Parametre Geri Çözümü",
                "Üstel denklem doğal logaritma dönüşümüyle çoklu doğrusal regresyon formuna indirgenir",
            )
            ll1, ll2 = st.columns(2)
            with ll1:
                render_formula_header("REGRESYON FORMU (DEGREE = 1)")
                st.latex(r"\ln T = \beta_0 + \beta_1 \ln V + \beta_2 \ln\!\left(\frac{f}{f_0}\right) + \beta_3 \ln\!\left(\frac{d}{d_0}\right)")
            with ll2:
                render_formula_header("TAYLOR SABİTLERİNE DÖNÜŞÜM")
                st.latex(r"n = -\frac{1}{\beta_1}, \quad a = \frac{\beta_2}{\beta_1}, \quad b = \frac{\beta_3}{\beta_1}, \quad C = \exp(\beta_0 \cdot n)")

        # Kart 3: GD Mimarisi
        with st.container(border=True):
            render_section_header(
                "3 · Sıfırdan Gradient Descent ve Düzenlileştirme Mimarisi",
                "scikit-learn kullanılmadan NumPy ile yazılmış optimizasyon ve genelleme hattı",
            )
            render_formula_header("L2 DÜZENLİLEŞTİRİLMİŞ KAYIP FONKSİYONU (BIAS CEZALANDIRILMAZ)")
            st.latex(r"\mathcal{L}(w, b) = \frac{1}{2N}\sum_{i=1}^{N}\left(x_i^\top w + b - y_i\right)^2 + \frac{\lambda}{2}\|w\|_2^2")
            render_pipeline_steps()
            nd1, nd2 = st.columns(2)
            with nd1:
                render_formula_header("ÖĞRENME ORANI AZALMA (LR SCHEDULE)")
                st.latex(r"\eta_t = \frac{\eta_0}{1 + \text{decay} \cdot t}")
            with nd2:
                render_doc_note(
                    "Overfitting & Underfitting Koruması",
                    "Özellikler yalnızca eğitim setinden fit edilen <code>StandardScaler</code> ile ölçeklenir. "
                    "Doğrulama kaybı <code>patience</code> epoch boyunca iyileşmezse eğitim durdurulup en iyi ağırlıklar geri yüklenir. "
                    "Otomatik ayarda <strong>1-SE kuralı</strong> gereği <code>degree=2</code> anlamlı üstünlük sağlamazsa sade model tercih edilir.",
                )

        # Kart 4: Gilbert Ekonomik Kesme
        with st.container(border=True):
            render_section_header(
                "4 · Gilbert Ekonomik Kesme Ömrü Kriterleri",
                "Üretim hattında maliyet minimizasyonu veya çevrim süresi optimizasyonu için analitik hedefler",
            )
            gl1, gl2 = st.columns(2)
            with gl1:
                render_formula_header("MİNİMUM BİRİM MALİYET")
                st.latex(r"T_{\min\text{ maliyet}} = \left(\frac{1}{n} - 1\right)\left(T_{ct} + \frac{C_t}{C_o}\right)")
            with gl2:
                render_formula_header("MAKSİMUM ÜRETİM HIZI")
                st.latex(r"T_{\max\text{ üretim}} = \left(\frac{1}{n} - 1\right) T_{ct}")

        # Kart 5: Varsayımlar ve Veri Metodolojisi
        vc1, vc2 = st.columns(2)
        with vc1:
            render_doc_note(
                "İşleme Varsayımları & Standartlar",
                "İş parçası malzemesi <strong>çelik (ör. AISI 1045)</strong> olarak alınmıştır. "
                "Farklı malzeme sertlikleri, kesici uç kaplamaları, soğutma sıvısı koşulları ve tezgah rijitliği "
                "<code>C</code> ve <code>n</code> sabitlerini değiştirebilir. Ömür kriteri ISO 3685 uyarınca "
                "tipik yan yüzey aşınması <code>VB = 0.3 mm</code> kabul edilir.",
            )
        with vc2:
            render_doc_note(
                "Hibrit Veri Havuzu Metodolojisi",
                "İnternette açık ve standartlaştırılmış çok-malzemeli bir Taylor deney veri seti bulunmadığından "
                "veri havuzu <strong>literatür sabitleri</strong> (Groover Tablo 23.2, Kalpakjian) üzerine kurulu "
                "reddetme örneklemeli (<code>1 ≤ T ≤ 480 dak</code>) sentetik veriler ve gürültüsüz anchor noktalarından oluşur. "
                "<strong>Veri Havuzu</strong> sekmesinden gerçek atölye ölçümleri eklendiğinde model otomatik güncellenir.",
            )


if __name__ == "__main__":
    main()
