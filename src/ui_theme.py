"""Kurumsal koyu mühendislik teması, özel HTML bileşenleri ve Plotly yardımcıları."""

from __future__ import annotations

from typing import Any
import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PALETTE: dict[str, str] = {
    "bg": "#0B1120",
    "surface": "#111827",
    "surface_alt": "#0F172A",
    "primary": "#38BDF8",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#F43F5E",
    "purple": "#A78BFA",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "border": "rgba(148, 163, 184, 0.16)",
    "grid": "rgba(148, 163, 184, 0.14)",
}

TOOL_COLORS: dict[str, str] = {
    "HSS": "#38BDF8",
    "Karbür": "#F59E0B",
    "Seramik": "#10B981",
}

SOURCE_LABELS: dict[str, str] = {
    "sentetik": "Sentetik",
    "literatür_anchor": "Literatür Anchor",
    "kullanıcı": "Kullanıcı",
    "kullanıcı_csv": "Kullanıcı (CSV)",
    "sensör_sim": "Sensör Sim.",
}

SPLIT_LABELS: dict[str, str] = {
    "train": "Eğitim",
    "val": "Doğrulama",
    "test": "Test",
}

CUSTOM_CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}
.block-container {
    padding-top: 4.5rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1460px;
}
header[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.82);
    backdrop-filter: blur(8px);
}
/* Sidebar refinement */
section[data-testid="stSidebar"] {
    background-color: #0E1626;
    border-right: 1px solid rgba(148, 163, 184, 0.14);
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.2rem !important;
}
/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 41, 59, 0.82) 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 14px;
    padding: 1.35rem 1.6rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 10px 30px rgba(2, 6, 23, 0.45);
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2px;
    background: linear-gradient(90deg, #38BDF8 0%, #A78BFA 50%, #10B981 100%);
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 0.35rem;
}
.hero-title {
    font-size: 1.68rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.22;
    margin: 0 0 0.35rem 0;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    font-size: 0.92rem;
    color: #CBD5E1;
    margin: 0 0 0.85rem 0;
    line-height: 1.5;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.24rem 0.65rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 500;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #E2E8F0;
    font-family: 'JetBrains Mono', monospace;
}
.pill-accent {
    border-color: rgba(56, 189, 248, 0.42);
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.10);
}
.pill-live {
    border-color: rgba(16, 185, 129, 0.45);
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.12);
}
.pill-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #10B981;
    display: inline-block;
}
/* KPI Card */
.kpi-card {
    background: linear-gradient(180deg, rgba(17, 24, 39, 0.96) 0%, rgba(15, 23, 42, 0.92) 100%);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.95rem 1.05rem 0.9rem 1.05rem;
    min-height: 112px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
    margin-bottom: 0.55rem;
}
.kpi-card-bar {
    position: absolute;
    top: 0;
    left: 0;
    bottom: 0;
    width: 3px;
}
.kpi-label {
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #94A3B8;
    margin-bottom: 0.35rem;
    padding-left: 0.35rem;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.52rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
    padding-left: 0.35rem;
    letter-spacing: -0.02em;
}
.kpi-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.35rem;
    margin-top: 0.5rem;
    padding-left: 0.35rem;
}
.kpi-subtext {
    font-size: 0.76rem;
    color: #94A3B8;
}
.kpi-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    font-weight: 600;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    white-space: nowrap;
}
.badge-neutral {
    background: rgba(148, 163, 184, 0.15);
    color: #CBD5E1;
}
.badge-good {
    background: rgba(16, 185, 129, 0.18);
    color: #6EE7B7;
    border: 1px solid rgba(16, 185, 129, 0.32);
}
.badge-warn {
    background: rgba(245, 158, 11, 0.18);
    color: #FCD34D;
    border: 1px solid rgba(245, 158, 11, 0.32);
}
.badge-bad {
    background: rgba(244, 63, 94, 0.18);
    color: #FDA4AF;
    border: 1px solid rgba(244, 63, 94, 0.32);
}
/* Section Header */
.section-hdr {
    border-left: 3px solid #38BDF8;
    padding: 0.08rem 0 0.08rem 0.75rem;
    margin: 0.35rem 0 0.75rem 0;
}
.section-hdr-title {
    font-size: 1.03rem;
    font-weight: 600;
    color: #F1F5F9;
    line-height: 1.25;
}
.section-hdr-sub {
    font-size: 0.80rem;
    color: #94A3B8;
    margin-top: 0.12rem;
}
/* Formula Box */
.formula-box {
    background: #0F172A;
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 10px;
    padding: 0.55rem 0.95rem 0.45rem 0.95rem;
    margin: 0.35rem 0 0.35rem 0;
}
.formula-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38BDF8;
}
/* Status Banner */
.status-banner {
    border-radius: 10px;
    padding: 0.85rem 1.05rem;
    margin: 0.2rem 0 0.9rem 0;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-left-width: 4px;
    background: rgba(15, 23, 42, 0.88);
}
.status-success { border-left-color: #10B981; background: rgba(16, 185, 129, 0.08); }
.status-warning { border-left-color: #F59E0B; background: rgba(245, 158, 11, 0.08); }
.status-error   { border-left-color: #F43F5E; background: rgba(244, 63, 94, 0.09); }
.status-title {
    font-size: 0.84rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.2rem;
}
.status-success .status-title { color: #6EE7B7; }
.status-warning .status-title { color: #FCD34D; }
.status-error   .status-title { color: #FDA4AF; }
.status-msg {
    font-size: 0.88rem;
    color: #E2E8F0;
    line-height: 1.45;
}
/* Sidebar Tool Spec Card */
.spec-card {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.72rem 0.8rem;
    margin: 0.35rem 0 0.9rem 0;
}
.spec-note {
    font-size: 0.75rem;
    color: #CBD5E1;
    margin-bottom: 0.5rem;
    line-height: 1.38;
}
.spec-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.38rem;
}
.spec-cell {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 7px;
    padding: 0.32rem 0.5rem;
}
.spec-k {
    font-size: 0.66rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.spec-v {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.88rem;
    font-weight: 600;
    color: #F8FAFC;
}
/* Gilbert Economic Card */
.eco-card {
    background: rgba(15, 23, 42, 0.82);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    padding: 0.68rem 0.82rem;
    margin-top: 0.55rem;
}
.eco-head {
    font-size: 0.78rem;
    font-weight: 600;
    color: #E2E8F0;
    margin-bottom: 0.45rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
}
.eco-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.5rem;
}
.eco-cell {
    background: rgba(30, 41, 59, 0.55);
    border-radius: 7px;
    padding: 0.42rem 0.58rem;
    border-left: 2px solid #38BDF8;
}
.eco-tag {
    font-size: 0.67rem;
    color: #94A3B8;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 0.12rem;
}
.eco-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #F8FAFC;
    font-weight: 600;
}
/* Pipeline Steps (Theory tab) */
.pipe-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.65rem;
    margin: 0.65rem 0 0.8rem 0;
}
@media (max-width: 900px) {
    .pipe-grid { grid-template-columns: 1fr 1fr; }
}
.pipe-step {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-top: 2px solid #38BDF8;
    border-radius: 10px;
    padding: 0.72rem 0.8rem;
}
.pipe-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 700;
    color: #38BDF8;
    letter-spacing: 0.08em;
    margin-bottom: 0.22rem;
}
.pipe-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: #F1F5F9;
    margin-bottom: 0.22rem;
}
.pipe-desc {
    font-size: 0.76rem;
    color: #94A3B8;
    line-height: 1.4;
}
/* Tabs */
div[data-testid="stTabs"] button[role="tab"] {
    font-size: 0.84rem;
    font-weight: 500;
    color: #94A3B8;
    padding: 0.55rem 0.9rem;
    border-radius: 8px 8px 0 0;
    transition: color 0.15s ease, background-color 0.15s ease;
}
div[data-testid="stTabs"] button[role="tab"]:hover {
    color: #E2E8F0;
    background-color: rgba(148, 163, 184, 0.08);
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #38BDF8;
    font-weight: 600;
    background-color: rgba(56, 189, 248, 0.08);
}
/* Containers, Dataframes & Expanders */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
    background-color: rgba(17, 24, 39, 0.52);
}
div[data-testid="stExpander"] {
    border-color: rgba(148, 163, 184, 0.16) !important;
    border-radius: 10px !important;
    background-color: rgba(15, 23, 42, 0.55);
}
div[data-testid="stDataFrame"] {
    border-radius: 10px;
    overflow: hidden;
}
/* Info Box in Theory */
.doc-note {
    background: rgba(15, 23, 42, 0.86);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    height: 100%;
}
.doc-note-title {
    font-size: 0.86rem;
    font-weight: 600;
    color: #38BDF8;
    margin-bottom: 0.35rem;
}
.doc-note-body {
    font-size: 0.83rem;
    color: #CBD5E1;
    line-height: 1.55;
}
/* Schema Badge */
.schema-pill {
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 6px;
    padding: 0.18rem 0.48rem;
    margin: 0.1rem 0.22rem 0.1rem 0;
}
.sidebar-brand {
    font-size: 1.05rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
    margin-bottom: 0.1rem;
}
.sidebar-sub {
    font-size: 0.75rem;
    color: #94A3B8;
    margin-bottom: 0.75rem;
}
.sidebar-status {
    background: rgba(15, 23, 42, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 9px;
    padding: 0.55rem 0.75rem;
    margin-top: 0.65rem;
    font-size: 0.76rem;
    color: #CBD5E1;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.55;
}
</style>"""


def inject_custom_css() -> None:
    """Özel kurumsal koyu mühendislik CSS stillerini sayfaya yükler."""
    st.html(CUSTOM_CSS)


def render_hero(
    tool_name: str,
    workpiece: str,
    optimizer: str,
    degree: int,
    total_points: int,
    live_on: bool,
) -> None:
    live_pill = (
        '<span class="pill pill-live"><span class="pill-dot"></span>CANLI İZLEME AKTİF</span>'
        if live_on
        else '<span class="pill">MANUEL YENİLEME</span>'
    )
    html_str = (
        '<div class="hero-banner">'
        '<div class="hero-eyebrow">MAKİNE ÖĞRENMESİ · İMALAT MÜHENDİSLİĞİ ANALİTİĞİ</div>'
        '<div class="hero-title">Kesici Takım Ömrü Tahmini &amp; Optimizasyonu</div>'
        '<div class="hero-subtitle">'
        'Genişletilmiş Taylor Teoremi ve sıfırdan NumPy Gradient Descent regresyon motoru ile '
        'gerçek zamanlı takım ömrü tahmini, sapma analizi ve 3B parametre yüzeyi.'
        '</div>'
        '<div class="pill-row">'
        f'<span class="pill pill-accent">TAKIM: {html.escape(tool_name)}</span>'
        f'<span class="pill">İŞ PARÇASI: {html.escape(workpiece)}</span>'
        f'<span class="pill">OPTİMİZATÖR: {html.escape(optimizer)}</span>'
        f'<span class="pill">DERECE: d={int(degree)}</span>'
        f'<span class="pill">VERİ HAVUZU: {int(total_points)} GÖZLEM</span>'
        f'{live_pill}'
        '</div>'
        '</div>'
    )
    st.html(html_str)


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent: str = "#38BDF8",
    badge_text: str = "",
    badge_tone: str = "neutral",
) -> None:
    tone_cls = {
        "good": "badge-good",
        "warn": "badge-warn",
        "bad": "badge-bad",
        "neutral": "badge-neutral",
    }.get(badge_tone, "badge-neutral")
    badge_html = f'<span class="kpi-badge {tone_cls}">{html.escape(badge_text)}</span>' if badge_text else ""
    sub_html = f'<span class="kpi-subtext">{html.escape(subtext)}</span>' if subtext else ""
    footer_html = f'<div class="kpi-footer">{sub_html}{badge_html}</div>' if (badge_html or sub_html) else ""
    html_str = (
        '<div class="kpi-card">'
        f'<div class="kpi-card-bar" style="background:{accent};"></div>'
        f'<div class="kpi-label">{html.escape(label)}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'{footer_html}'
        '</div>'
    )
    st.html(html_str)


def render_section_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="section-hdr-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    html_str = (
        '<div class="section-hdr">'
        f'<div class="section-hdr-title">{html.escape(title)}</div>'
        f'{sub_html}'
        '</div>'
    )
    st.html(html_str)


def render_formula_header(label: str) -> None:
    html_str = f'<div class="formula-box"><div class="formula-label">{html.escape(label)}</div></div>'
    st.html(html_str)


def render_status_banner(status: str, level: str, message: str) -> None:
    cls = {"success": "status-success", "warning": "status-warning", "error": "status-error"}.get(
        level, "status-warning"
    )
    html_str = (
        f'<div class="status-banner {cls}">'
        f'<div class="status-title">Fitting Teşhisi · {html.escape(status)}</div>'
        f'<div class="status-msg">{html.escape(message)}</div>'
        '</div>'
    )
    st.html(html_str)


def render_tool_spec_card(spec: Any) -> None:
    accent = TOOL_COLORS.get(spec.key, PALETTE["primary"])
    html_str = (
        f'<div class="spec-card" style="border-top:2px solid {accent};">'
        f'<div class="spec-note">{html.escape(spec.iso_note)}</div>'
        '<div class="spec-grid">'
        f'<div class="spec-cell"><div class="spec-k">n (Taylor üssü)</div><div class="spec-v">{spec.n:.3f}</div></div>'
        f'<div class="spec-cell"><div class="spec-k">C (m/dak)</div><div class="spec-v">{spec.C:g}</div></div>'
        f'<div class="spec-cell"><div class="spec-k">a (ilerleme)</div><div class="spec-v">{spec.a:.2f}</div></div>'
        f'<div class="spec-cell"><div class="spec-k">b (derinlik)</div><div class="spec-v">{spec.b:.2f}</div></div>'
        '</div>'
        '</div>'
    )
    st.html(html_str)


def render_gilbert_card(title: str, n_val: float, eco_dict: dict[str, float], accent: str = "#38BDF8") -> None:
    html_str = (
        '<div class="eco-card">'
        f'<div class="eco-head"><span>{html.escape(title)}</span>'
        f'<span class="kpi-badge badge-neutral">n = {n_val:.3f}</span></div>'
        '<div class="eco-grid">'
        f'<div class="eco-cell" style="border-left-color:{accent};">'
        '<div class="eco-tag">Minimum Maliyet</div>'
        f'<div class="eco-val">T* = {eco_dict["T_min_cost"]:.1f} dak</div>'
        f'<div class="eco-val" style="color:#94A3B8;font-size:0.75rem;">V* = {eco_dict["V_min_cost"]:.1f} m/dak</div>'
        '</div>'
        '<div class="eco-cell" style="border-left-color:#10B981;">'
        '<div class="eco-tag">Maksimum Üretim</div>'
        f'<div class="eco-val">T* = {eco_dict["T_max_prod"]:.1f} dak</div>'
        f'<div class="eco-val" style="color:#94A3B8;font-size:0.75rem;">V* = {eco_dict["V_max_prod"]:.1f} m/dak</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.html(html_str)


def render_pipeline_steps() -> None:
    html_str = (
        '<div class="pipe-grid">'
        '<div class="pipe-step">'
        '<div class="pipe-num">ADIM 01</div>'
        '<div class="pipe-title">Log–Lineer Dönüşüm</div>'
        '<div class="pipe-desc">Taylor çarpım denklemi doğal logaritma ile doğrusal özellik uzayına taşınır.</div>'
        '</div>'
        '<div class="pipe-step" style="border-top-color:#A78BFA;">'
        '<div class="pipe-num" style="color:#A78BFA;">ADIM 02</div>'
        '<div class="pipe-title">StandardScaler</div>'
        '<div class="pipe-desc">Ölçekleme parametreleri veri sızıntısı olmadan yalnızca eğitim setinden öğrenilir.</div>'
        '</div>'
        '<div class="pipe-step" style="border-top-color:#F59E0B;">'
        '<div class="pipe-num" style="color:#F59E0B;">ADIM 03</div>'
        '<div class="pipe-title">GD + L2 Düzenlileştirme</div>'
        '<div class="pipe-desc">Adam / Momentum / GD ile bias cezalandırılmadan L2 destekli optimizasyon yapılır.</div>'
        '</div>'
        '<div class="pipe-step" style="border-top-color:#10B981;">'
        '<div class="pipe-num" style="color:#10B981;">ADIM 04</div>'
        '<div class="pipe-title">Early Stopping &amp; CV</div>'
        '<div class="pipe-desc">Val kaybında en iyi ağırlıklar saklanır; 5-katlı CV ve 1-SE kuralı overfitting\'i önler.</div>'
        '</div>'
        '</div>'
    )
    st.html(html_str)


def render_doc_note(title: str, body_html: str) -> None:
    html_str = (
        '<div class="doc-note">'
        f'<div class="doc-note-title">{html.escape(title)}</div>'
        f'<div class="doc-note-body">{body_html}</div>'
        '</div>'
    )
    st.html(html_str)


def apply_plotly_theme(
    fig: go.Figure,
    height: int = 380,
    title: str | None = None,
) -> go.Figure:
    """2B Plotly grafiklerine kurumsal koyu mühendislik teması uygular."""
    layout_kwargs: dict[str, Any] = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.42)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=46, r=24, t=42 if title else 28, b=44),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(family="JetBrains Mono, monospace", size=11.5, color="#F8FAFC"),
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.65)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            font=dict(size=11.5, color="#E2E8F0"),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=14, color="#F8FAFC"), x=0.01)
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        linecolor="rgba(148, 163, 184, 0.24)",
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    fig.update_yaxes(
        gridcolor=PALETTE["grid"],
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        linecolor="rgba(148, 163, 184, 0.24)",
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    return fig


def apply_3d_theme(
    fig: go.Figure,
    x_title: str,
    y_title: str,
    z_title: str,
    height: int = 580,
    title: str | None = None,
) -> go.Figure:
    """3B Plotly yüzey grafiklerine koyu sahne duvarları ve dengeli kamera açısı uygular."""
    axis_style = dict(
        backgroundcolor="rgba(15, 23, 42, 0.72)",
        gridcolor="rgba(148, 163, 184, 0.20)",
        showbackground=True,
        zerolinecolor="rgba(148, 163, 184, 0.30)",
        tickfont=dict(color="#94A3B8", size=10.5),
        title_font=dict(color="#E2E8F0", size=12),
    )
    layout_kwargs: dict[str, Any] = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=0, r=0, t=42 if title else 16, b=0),
        scene=dict(
            xaxis=dict(title=x_title, **axis_style),
            yaxis=dict(title=y_title, **axis_style),
            zaxis=dict(title=z_title, **axis_style),
            camera=dict(eye=dict(x=1.55, y=1.55, z=1.15)),
        ),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#334155",
            font=dict(family="JetBrains Mono, monospace", size=11.5, color="#F8FAFC"),
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.75)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            x=0.01,
            y=0.98,
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(size=14, color="#F8FAFC"), x=0.02)
    fig.update_layout(**layout_kwargs)
    return fig


def highlight_deviation_dark(val: float) -> str:
    """Koyu temaya uyumlu |sapma| > %20 vurgu stili."""
    if pd.isna(val):
        return ""
    if abs(val) > 20.0:
        return "background-color: rgba(244, 63, 94, 0.20); color: #FDA4AF; font-weight: 600;"
    return ""
