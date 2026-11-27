"""
frontend/components/styles.py
==============================
Global CSS — white theme, modern single-page research dashboard.
No emojis. No tabs. Clean professional design.
"""

RESEARCH_DISCLAIMER = (
    "Research prototype — not validated for clinical diagnosis. "
    "All outputs require professional review."
)

GLOBAL_CSS = """
<style>
/* ── Reset & Base ───────────────────────────────────────────── */
.stMarkdown p, .stMarkdown li, .kpi-card, .disclaimer-banner, .section-heading {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
}

/* ── Page background ────────────────────────────────────────── */
[data-testid="stAppViewContainer"] > .main {
    background: #ffffff !important;
}
[data-testid="block-container"] {
    padding: 2rem 2.5rem 4rem 2.5rem !important;
    max-width: 1100px !important;
}

/* ── Sidebar ────────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: #0f172a !important;
    border-right: none !important;
    min-width: 220px !important;
    max-width: 220px !important;
}
[data-testid="stSidebar"] * {
    color: #94a3b8 !important;
}
[data-testid="stSidebar"] hr {
    border-color: #1e293b !important;
    margin: 12px 0 !important;
}

/* ── Top disclaimer ─────────────────────────────────────────── */
.disclaimer-banner {
    background: #fffbeb;
    border-left: 3px solid #f59e0b;
    border-radius: 0 6px 6px 0;
    padding: 9px 14px;
    margin-bottom: 2rem;
    font-size: 12px;
    color: #78350f;
    font-weight: 500;
}

/* ── Section card ───────────────────────────────────────────── */
.section-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 24px 28px;
    margin-bottom: 24px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}

/* ── Section heading ────────────────────────────────────────── */
.section-heading {
    font-size: 13px;
    font-weight: 700;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    padding-bottom: 12px;
    border-bottom: 1px solid #f1f5f9;
    margin-bottom: 18px;
}

/* ── KPI card grid ──────────────────────────────────────────── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 16px;
    margin-bottom: 0;
}
.kpi-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 20px 18px 16px 18px;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #3b82f6, #6366f1);
    border-radius: 10px 10px 0 0;
}
.kpi-value {
    font-size: 2.2rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1;
    letter-spacing: -0.03em;
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-top: 6px;
}
.kpi-sub {
    font-size: 11px;
    color: #cbd5e1;
    margin-top: 2px;
}

/* ── Input fields ───────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed #cbd5e1 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
    padding: 8px !important;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #3b82f6 !important;
}
[data-testid="stSelectbox"] > div > div {
    background: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    color: #0f172a !important;
}
[data-testid="stTextArea"] textarea {
    background: #f8fafc !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    font-size: 14px !important;
    color: #0f172a !important;
    resize: vertical;
}
[data-testid="stTextArea"] textarea:focus,
[data-testid="stSelectbox"] > div > div:focus-within {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 3px rgba(59,130,246,0.12) !important;
}
label[data-testid="stWidgetLabel"] {
    font-size: 13px !important;
    font-weight: 600 !important;
    color: #374151 !important;
    margin-bottom: 4px !important;
}

/* ── Buttons ────────────────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #3b82f6, #2563eb) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    padding: 12px 32px !important;
    letter-spacing: 0.01em;
    box-shadow: 0 4px 14px rgba(59,130,246,0.35) !important;
    transition: all 0.2s !important;
}
.stButton > button[kind="primary"]:hover {
    box-shadow: 0 6px 20px rgba(59,130,246,0.5) !important;
    transform: translateY(-1px);
}
.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    color: #374151 !important;
    border: 1px solid #e2e8f0 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}

/* ── Progress steps ─────────────────────────────────────────── */
.step-track {
    display: flex;
    gap: 0;
    margin: 0 0 20px 0;
}
.step-item {
    flex: 1;
    text-align: center;
    padding: 10px 4px 8px 4px;
    font-size: 11.5px;
    font-weight: 600;
    border-top: 3px solid #e2e8f0;
    color: #94a3b8;
    background: transparent;
}
.step-item.done {
    border-top-color: #22c55e;
    color: #16a34a;
}
.step-item.active {
    border-top-color: #3b82f6;
    color: #2563eb;
}

/* ── Evidence badges ────────────────────────────────────────── */
.badge-ref {
    background: #dcfce7;
    border: 1px solid #16a34a;
    color: #15803d;
    border-radius: 4px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 700;
    font-family: monospace;
    white-space: nowrap;
}
.badge-pred {
    background: #fef9c3;
    border: 1px dashed #ca8a04;
    color: #92400e;
    border-radius: 4px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 700;
    font-family: monospace;
    white-space: nowrap;
}
.badge-ok {
    background: #dcfce7;
    border: 1px solid #16a34a;
    color: #15803d;
    border-radius: 4px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 600;
}
.badge-warn {
    background: #fef9c3;
    border: 1px solid #ca8a04;
    color: #92400e;
    border-radius: 4px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 600;
}
.badge-neutral {
    background: #f1f5f9;
    border: 1px solid #cbd5e1;
    color: #64748b;
    border-radius: 4px;
    padding: 1px 8px;
    font-size: 11px;
    font-weight: 600;
}

/* ── Status pill ────────────────────────────────────────────── */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    border-radius: 20px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 600;
}
.status-healthy {
    background: #dcfce7;
    color: #15803d;
    border: 1px solid #86efac;
}
.status-offline {
    background: #fee2e2;
    color: #991b1b;
    border: 1px solid #fca5a5;
}

/* ── Tables ─────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}

/* ── Info/Warning/Success/Error ─────────────────────────────── */
[data-testid="stInfo"] {
    background: #eff6ff !important;
    border: 1px solid #bfdbfe !important;
    border-radius: 8px !important;
    color: #1e3a8a !important;
}
[data-testid="stSuccess"] {
    background: #f0fdf4 !important;
    border: 1px solid #bbf7d0 !important;
    border-radius: 8px !important;
    color: #14532d !important;
}
[data-testid="stWarning"] {
    background: #fffbeb !important;
    border: 1px solid #fde68a !important;
    border-radius: 8px !important;
    color: #78350f !important;
}
[data-testid="stError"] {
    background: #fef2f2 !important;
    border: 1px solid #fecaca !important;
    border-radius: 8px !important;
    color: #7f1d1d !important;
}

/* ── Expander ───────────────────────────────────────────────── */
[data-testid="stExpander"] {
    border: 1px solid #e2e8f0 !important;
    border-radius: 10px !important;
    background: #ffffff !important;
    box-shadow: 0 1px 2px rgba(0, 0, 0, 0.03) !important;
    margin-bottom: 10px !important;
}
[data-testid="stExpander"] summary {
    padding: 12px 16px !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    color: #1e293b !important;
    background: #f8fafc !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"][open] summary {
    border-bottom: 1px solid #e2e8f0 !important;
    border-radius: 10px 10px 0 0 !important;
}
[data-testid="stExpanderDetails"] {
    background: #ffffff !important;
    padding: 16px !important;
}

/* ── Divider ────────────────────────────────────────────────── */
hr {
    border: none !important;
    border-top: 1px solid #f1f5f9 !important;
    margin: 20px 0 !important;
}

/* ── Headings ───────────────────────────────────────────────── */
h1 { font-size: 1.5rem !important; font-weight: 800 !important; color: #0f172a !important; letter-spacing: -0.02em; }
h2 { font-size: 1.25rem !important; font-weight: 700 !important; color: #0f172a !important; letter-spacing: -0.01em; }
h3 { font-size: 1rem !important; font-weight: 600 !important; color: #334155 !important; }

/* ── Metric native ──────────────────────────────────────────── */
[data-testid="stMetric"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 14px 16px !important;
}
[data-testid="stMetricValue"] {
    font-size: 1.8rem !important;
    font-weight: 800 !important;
    color: #0f172a !important;
}
[data-testid="stMetricLabel"] {
    font-size: 11px !important;
    font-weight: 600 !important;
    color: #94a3b8 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Sidebar nav anchor buttons ─────────────────────────────── */
.sidebar-link {
    display: block;
    padding: 8px 12px;
    border-radius: 6px;
    font-size: 13px;
    font-weight: 500;
    color: #94a3b8;
    text-decoration: none;
    margin-bottom: 2px;
    cursor: pointer;
    transition: background 0.15s;
}
.sidebar-link:hover { background: rgba(255,255,255,0.08); color: #f1f5f9; }

/* ── Result summary box ─────────────────────────────────────── */
.result-box {
    background: linear-gradient(135deg, #eff6ff 0%, #f0fdf4 100%);
    border: 1px solid #bfdbfe;
    border-radius: 10px;
    padding: 18px 22px;
    margin-top: 16px;
}

/* ── Score circle ───────────────────────────────────────────── */
.score-display {
    text-align: center;
    padding: 12px 0;
}
.score-num {
    font-size: 3rem;
    font-weight: 800;
    line-height: 1;
    letter-spacing: -0.04em;
}
.score-label {
    font-size: 11px;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 4px;
}
</style>
"""


def inject_css():
    """Inject css."""
    import streamlit as st
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def disclaimer_banner():
    """Disclaimer banner."""
    import streamlit as st
    st.markdown(
        '<div class="disclaimer-banner">'
        '<strong>Research Prototype</strong> — Not validated for clinical diagnosis. '
        'All outputs require professional review. '
        'Evidence statuses reflect technical annotation corroboration only.'
        '</div>',
        unsafe_allow_html=True,
    )


def section_card_start(heading: str):
    """Section card start."""
    import streamlit as st
    st.markdown(
        f'<div class="section-card">'
        f'<div class="section-heading">{heading}</div>',
        unsafe_allow_html=True,
    )


def section_card_end():
    """Section card end."""
    import streamlit as st
    st.markdown('</div>', unsafe_allow_html=True)


def kpi_grid(metrics: list):
    """
    metrics: list of (value, label, sub) tuples.
    """
    import streamlit as st
    cards = []
    for value, label, sub in metrics:
        sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
        cards.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-label">{label}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(
        f'<div class="kpi-grid">{"".join(cards)}</div>',
        unsafe_allow_html=True,
    )


def evidence_badge(origin: str) -> str:
    """Evidence badge."""
    if origin == "ground_truth_reference":
        return '<span class="badge-ref">[REF] Ground Truth</span>'
    elif origin == "model_prediction":
        return '<span class="badge-pred">[AI PRED] Approximate</span>'
    return f'<span class="badge-neutral">{origin}</span>'


def status_badge(status: str) -> str:
    """Status badge."""
    s = status.lower()
    if "supported" in s and "un" not in s:
        return '<span class="badge-ok">Supported by Reference</span>'
    elif "uncertain" in s:
        return '<span class="badge-warn">Uncertain</span>'
    elif "model_localization" in s or ("available" in s and "no" not in s):
        return '<span class="badge-warn">Model Localization</span>'
    elif "no_localization" in s:
        return '<span class="badge-neutral">No Localization</span>'
    return f'<span class="badge-neutral">{status}</span>'
