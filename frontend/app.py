"""
frontend/app.py
===============
Medical Vision & Diagnostics — Single-Page Research Dashboard.

Everything flows top-to-bottom in one continuous scrollable page:
  1. Header + Status
  2. Dashboard KPIs + Charts
  3. X-Ray Analysis (upload → configure → run)
  4. Evidence Viewer (auto-renders after analysis)
  5. Report Viewer (auto-renders after analysis)
  6. Experiment Comparison
  7. Case History

No tabs. No navigation. Pure top-to-bottom flow.
White theme. No emojis.

DISCLAIMER: Research prototype — not validated for clinical diagnosis.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Access Python runtime path and interpreter settings
import sys
# Interact with operating system paths and environment
import os as _os

_project_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

# Render the interactive web dashboard interface
import streamlit as st

st.set_page_config(
    page_title="Medical Vision Research Dashboard",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": (
            "Medical Vision & Diagnostics Research Prototype. "
            "NOT validated for clinical diagnosis."
        )
    },
)

# Import frontend HTTP client for backend API calls
from frontend.api_client import BackendAPIClient, BackendAPIError, get_api_client
# Import frontend styling and UI helper functions
from frontend.components.styles import (
    inject_css, disclaimer_banner, kpi_grid,
    evidence_badge, status_badge, RESEARCH_DISCLAIMER,
)

inject_css()

# ── API Client ────────────────────────────────────────────────────────────────
api = get_api_client()


# ── Health check (cached 15s) ─────────────────────────────────────────────────
@st.cache_data(ttl=15, show_spinner=False)
def _health():
    """Health."""
    try:
        return api.check_health()
    except Exception as e:
        return {"status": "offline", "error": str(e)}


@st.cache_data(ttl=30, show_spinner=False)
def _summary():
    """Summary."""
    try:
        return api.get_dashboard_summary()
    except Exception:
        return {}


# ── Session state defaults ────────────────────────────────────────────────────
for _k, _v in {
    "case_id": None,
    "image_id": None,
    "analysis_result": None,
    "file_bytes": None,
    "filename": None,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 0 — PAGE HEADER
# ══════════════════════════════════════════════════════════════════════════════
health  = _health()
online  = health.get("status") in ("healthy", "connected")
gemini  = health.get("gemini_configured", False)

col_title, col_status = st.columns([6, 2])
with col_title:
    st.markdown(
        "<h1 style='margin:0;padding:0;'>Medical Vision &amp; Diagnostics</h1>"
        "<p style='color:#94a3b8;font-size:13px;margin:4px 0 0 0;'>"
        "Research Analysis Dashboard</p>",
        unsafe_allow_html=True,
    )
with col_status:
    st.markdown("<div style='text-align:right;padding-top:8px;'>", unsafe_allow_html=True)
    if online:
        st.markdown(
            '<span class="status-pill status-healthy">Backend Online</span>',
            unsafe_allow_html=True,
        )
        st.caption(f"Gemini: {'Configured' if gemini else 'Not configured'}")
    else:
        st.markdown(
            '<span class="status-pill status-offline">Backend Offline</span>',
            unsafe_allow_html=True,
        )
        st.caption("Run: `uvicorn backend.main:app --reload --port 8000`")
    st.markdown("</div>", unsafe_allow_html=True)

disclaimer_banner()

st.markdown(
    "<hr style='border:none;border-top:2px solid #f1f5f9;margin:0 0 28px 0;'>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='section-heading' style='margin-bottom:16px;'>Overview</div>",
    unsafe_allow_html=True,
)

summary = _summary()
if summary:
    kpi_grid([
        (summary.get("total_cases", 0),    "Total Cases",      None),
        (summary.get("chest_cases", 0),    "Chest X-Ray",      None),
        (summary.get("fracture_cases", 0), "Fracture X-Ray",   None),
        (summary.get("total_analyses", 0), "Analyses Run",     None),
        (summary.get("experiment_count",0),"Experiments",      None),
    ])

    st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)

    # Charts row
    cond_counts = summary.get("condition_counts", {})
    recent      = summary.get("recent_activity", [])

    if cond_counts or recent:
        chart_col, table_col = st.columns([1, 2], gap="large")

        # Condition distribution bar chart
        with chart_col:
            st.markdown(
                "<div class='section-heading'>Experiment Conditions</div>",
                unsafe_allow_html=True,
            )
            if cond_counts:
                import pandas as pd
                labels = {
                    "Condition_A_Baseline":           "A — Baseline",
                    "Condition_B_ContextAware":        "B — Context",
                    "Condition_C_StructuredObservation":"C — Structured",
                    "Condition_D_ProposedWorkflow":    "D — Proposed",
                }
                chart_df = pd.DataFrame({
                    "Condition": [labels.get(k, k[:20]) for k in cond_counts],
                    "Analyses":  list(cond_counts.values()),
                }).set_index("Condition")
                st.bar_chart(chart_df, color="#3b82f6", height=200)
            else:
                st.info("No experiment data yet.")

        # Recent activity table
        with table_col:
            st.markdown(
                "<div class='section-heading'>Recent Activity</div>",
                unsafe_allow_html=True,
            )
            if recent:
                import pandas as pd
                rows = []
                for r in recent:
                    score = r.get("consistency_score")
                    rows.append({
                        "Case ID":    r.get("case_id", "—")[:12],
                        "Domain":     r.get("domain", "—").title(),
                        "Status":     r.get("status", "—").title(),
                        "Condition":  (r.get("condition") or "—").replace("Condition_","").replace("_"," "),
                        "Consistency":f"{score:.0%}" if score is not None else "—",
                        "Findings":   r.get("findings_count", 0),
                        "Date":       (r.get("created_at") or "—")[:10],
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=220)
            else:
                st.info("No recent activity.")
else:
    if online:
        st.info("Loading dashboard data...")
    else:
        st.warning("Backend is offline. Start the FastAPI server to load dashboard metrics.")

st.markdown(
    "<hr style='border:none;border-top:2px solid #f1f5f9;margin:32px 0;'>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — X-RAY ANALYSIS (Upload + Configure + Run)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='section-heading'>X-Ray Analysis</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#64748b;font-size:13px;margin:-8px 0 20px 0;'>"
    "Upload an X-ray image, set the analysis options below, then click Run Analysis.</p>",
    unsafe_allow_html=True,
)

# Progress tracker
result        = st.session_state.analysis_result
has_case      = st.session_state.case_id is not None
has_image     = st.session_state.image_id is not None
has_analysis  = result is not None
has_report    = has_analysis and bool(result.get("report_id"))

steps_html = "".join(
    f'<div class="step-item {"done" if done else ""}">'
    f'{"+" if done else str(i+1)}<br><span style="font-size:10px;">{label}</span></div>'
    for i, (label, done) in enumerate([
        ("Case created",    has_case),
        ("Image uploaded",  has_image),
        ("Analysis done",   has_analysis),
        ("Report ready",    has_report),
    ])
)
st.markdown(f'<div class="step-track">{steps_html}</div>', unsafe_allow_html=True)

# Two-column layout: upload | configure
upload_col, config_col = st.columns([3, 2], gap="large")

with upload_col:
    st.markdown("**Upload X-Ray Image**")
    st.caption("Formats accepted: PNG, JPG, TIFF, BMP, DICOM (.dcm) — Maximum 50 MB")

    uploaded = st.file_uploader(
        "Drop an X-ray image here or click to browse",
        type=["png", "jpg", "jpeg", "dcm", "tif", "tiff", "bmp"],
        label_visibility="collapsed",
        key="xray_uploader",
        help="Supported formats: PNG, JPG, TIFF, BMP, DICOM. Maximum file size: 50 MB.",
    )

    if uploaded is not None:
        raw_bytes = uploaded.read()
        if len(raw_bytes) == 0:
            st.error("The file is empty. Please select a valid image.")
        elif len(raw_bytes) > 50 * 1024 * 1024:
            st.error(f"File is too large ({len(raw_bytes)/1024/1024:.1f} MB). Limit is 50 MB.")
        else:
            st.session_state.file_bytes = raw_bytes
            st.session_state.filename   = uploaded.name
            fname = uploaded.name
            ext   = fname.rsplit(".", 1)[-1].lower()
            if ext in ("png", "jpg", "jpeg", "tif", "tiff", "bmp"):
                try:
                    import io
                    from PIL import Image
                    img = Image.open(io.BytesIO(raw_bytes))
                    w, h = img.size
                    st.image(img, caption=f"{fname}  —  {w} x {h} px", use_container_width=True)
                except Exception:
                    st.info(f"Selected: {fname} ({len(raw_bytes)/1024:.1f} KB)")
            else:
                st.info(f"DICOM selected: {fname} ({len(raw_bytes)/1024:.1f} KB)")
    else:
        st.session_state.file_bytes = None
        st.session_state.filename   = None

with config_col:
    st.markdown("**Analysis Settings**")

    domain = st.selectbox(
        "X-Ray Domain",
        options=["Chest X-Ray", "Fracture X-Ray"],
        index=0,
        help="Select the type of X-ray being analysed.",
    )
    domain_val = "chest" if domain == "Chest X-Ray" else "fracture"

    history_source_label = st.selectbox(
        "Clinical History",
        options=[
            "No clinical history",
            "Include simulated history (research)",
            "Include clinician-provided history",
        ],
        index=0,
        help="Whether to include patient clinical history in the Gemini prompt.",
    )
    history_source_map = {
        "No clinical history": "none",
        "Include simulated history (research)": "simulated",
        "Include clinician-provided history": "real",
    }
    history_source = history_source_map[history_source_label]

    clinical_history = None
    if history_source != "none":
        clinical_history = st.text_area(
            "Clinical History Text",
            placeholder="Example: 65-year-old male, persistent cough, mild fever for 3 days.",
            height=80,
            key="clinical_history_input",
            help="Enter available patient history. This will be passed to the analysis model.",
        )
        if clinical_history and len(clinical_history.strip()) < 3:
            st.warning("Clinical history must be at least 3 characters.")
            clinical_history = None

    condition_label = st.selectbox(
        "Experiment Condition",
        options=[
            "D — Full 5-Stage Workflow (recommended)",
            "A — Direct Baseline",
            "B — Context-Aware",
            "C — Structured Observation",
        ],
        index=0,
        help=(
            "A = Direct inference only. "
            "B = With clinical context. "
            "C = Staged observation extraction. "
            "D = Complete 5-stage pipeline (recommended)."
        ),
    )
    condition_map = {
        "A — Direct Baseline":                   "Condition_A_Baseline",
        "B — Context-Aware":                     "Condition_B_ContextAware",
        "C — Structured Observation":            "Condition_C_StructuredObservation",
        "D — Full 5-Stage Workflow (recommended)":"Condition_D_ProposedWorkflow",
    }
    condition = condition_map[condition_label]
    cond_desc = {
        "Condition_A_Baseline":           "Direct multimodal inference, no context, no pipeline stages.",
        "Condition_B_ContextAware":        "Inference conditioned on patient clinical history.",
        "Condition_C_StructuredObservation":"Structured Stage 1 observation extraction before report.",
        "Condition_D_ProposedWorkflow":    "Full pipeline: Observation, Localization, Context, Verification, Report.",
    }.get(condition, "")
    st.caption(cond_desc)

# Run button (full width, below both columns)
st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

if st.session_state.file_bytes is None:
    st.info("Upload an X-ray image above to enable analysis.")
else:
    if st.button("Run Analysis", type="primary", use_container_width=True, key="run_btn"):
        # Step 1: Create case
        with st.spinner("Creating case record..."):
            try:
                case_resp = api.create_case(
                    domain=domain_val,
                    clinical_history=clinical_history,
                    history_source=history_source,
                )
                st.session_state.case_id = case_resp["case_id"]
                st.success(f"Case created  —  ID: {case_resp['case_id'][:16]}")
            except BackendAPIError as e:
                st.error(f"Case creation failed: {e}")
                st.stop()

        # Step 2: Upload image
        with st.spinner("Uploading image..."):
            try:
                img_resp = api.upload_image(
                    case_id=st.session_state.case_id,
                    file_bytes=st.session_state.file_bytes,
                    filename=st.session_state.filename,
                )
                st.session_state.image_id = img_resp["image_id"]
                st.success(
                    f"Image uploaded  —  "
                    f"{img_resp.get('width','?')} x {img_resp.get('height','?')} px"
                )
            except BackendAPIError as e:
                st.error(f"Image upload failed: {e}")
                st.stop()

        # Step 3: Run workflow
        cond_display = condition_label
        with st.spinner(f"Running {cond_display}... This may take 30 to 90 seconds."):
            try:
                result = api.run_workflow(
                    case_id=st.session_state.case_id,
                    condition=condition,
                    clinical_history=clinical_history,
                    history_source=history_source,
                    image_id=st.session_state.image_id,
                )
                st.session_state.analysis_result = result
                exec_time = result.get("execution_time_seconds", 0)
                st.success(
                    f"Analysis complete in {exec_time:.1f} seconds. "
                    "Results displayed below."
                )
                st.rerun()
            except BackendAPIError as e:
                st.error(f"Analysis failed: {e}")

# If we have a result, show a quick summary inline
if st.session_state.analysis_result:
    r = st.session_state.analysis_result
    score = r.get("consistency_score") or (
        r.get("stages_detail", {}).get("stage4_verifications", {}).get("overall_consistency_score")
    )
    s_col1, s_col2, s_col3, s_col4 = st.columns(4)
    with s_col1:
        st.metric("Case ID", r.get("case_id","—")[:8])
    with s_col2:
        st.metric("Domain", r.get("domain","—").title())
    with s_col3:
        st.metric("Condition", r.get("condition","—").replace("Condition_","").replace("_"," "))
    with s_col4:
        st.metric("Consistency", f"{score:.0%}" if score is not None else "—")

st.markdown(
    "<hr style='border:none;border-top:2px solid #f1f5f9;margin:32px 0;'>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — EVIDENCE VIEWER (auto-shows when result exists)
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='section-heading'>Evidence Viewer</div>",
    unsafe_allow_html=True,
)

result   = st.session_state.analysis_result
case_id  = st.session_state.case_id

# Allow loading a different case
with st.expander("Load results from a different case", expanded=(result is None)):
    try:
        cases = api.list_cases(limit=50)
        completed = [c for c in cases if c.get("status") == "completed"]
        if completed:
            labels = [
                f"{c['case_id'][:12]}  —  {c['domain'].title()}  —  completed"
                for c in completed
            ]
            sel = st.selectbox("Select completed case", range(len(completed)), format_func=lambda i: labels[i], key="ev_pick")
            if st.button("Load", key="ev_load"):
                cid = completed[sel]["case_id"]
                try:
                    result = api.get_workflow_results(cid)
                    st.session_state.analysis_result = result
                    st.session_state.case_id = cid
                    case_id = cid
                    st.success(f"Loaded case {cid[:12]}")
                    st.rerun()
                except BackendAPIError as e:
                    st.warning(f"Could not load results: {e}")
        else:
            st.info("No completed cases found. Run an analysis above.")
    except BackendAPIError as e:
        st.warning(f"Cannot list cases: {e}")

if result:
    import base64
    # Multi-panel visualization
    if case_id:
        with st.spinner("Generating evidence visualization..."):
            try:
                viz = api.visualize_evidence(
                    case_id=case_id,
                    analysis_id=result.get("analysis_id"),
                )
                panel_b64 = viz.get("panel_base64", "")
                if panel_b64 and "base64," in panel_b64:
                    img_bytes = base64.b64decode(panel_b64.split("base64,")[1])
                    st.image(img_bytes, use_container_width=True, caption="Evidence Panel — Research Prototype")
                elif panel_b64:
                    img_bytes = base64.b64decode(panel_b64)
                    st.image(img_bytes, use_container_width=True, caption="Evidence Panel")
                else:
                    st.info("No visualization data returned from backend.")

                anno_col, pred_col = st.columns(2)
                with anno_col:
                    st.markdown(
                        f"Reference Annotations: "
                        f"<span class='badge-ref'>[REF] {viz.get('reference_count',0)} region(s)</span>",
                        unsafe_allow_html=True,
                    )
                with pred_col:
                    st.markdown(
                        f"AI Predictions: "
                        f"<span class='badge-pred'>[AI PRED] {viz.get('predicted_count',0)} region(s)</span>",
                        unsafe_allow_html=True,
                    )
            except Exception as e:
                st.info(f"Evidence visualization not available: {e}")

    # Localizations table
    localizations = result.get("localizations", [])
    if localizations:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-heading' style='font-size:11px;'>Anatomical Localizations</div>",
            unsafe_allow_html=True,
        )
        st.caption(
            "[REF] = Ground-truth radiologist annotation.  "
            "[AI PRED] = Model approximate region.  "
            "These labels are never swapped."
        )
        import pandas as pd
        loc_rows = [
            {
                "Anatomy":     l.get("anatomy", "—"),
                "Laterality":  l.get("laterality", "—"),
                "Source":      "[REF] Ground Truth" if l.get("source_type") == "ground_truth_reference" else "[AI PRED] Approximate",
                "Coordinates": str(l.get("coordinates","—")),
            }
            for l in localizations
        ]
        st.dataframe(pd.DataFrame(loc_rows), use_container_width=True, hide_index=True)

    # Verifications
    verifications = result.get("verifications", [])
    if verifications:
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        st.markdown(
            "<div class='section-heading' style='font-size:11px;'>Verification Results</div>",
            unsafe_allow_html=True,
        )
        for v in verifications:
            ev  = v.get("evidence_status", "not_verified")
            c1, c2, c3 = st.columns([4, 2, 2])
            with c1:
                st.markdown(f"**{v.get('claim','—')}**")
            with c2:
                st.markdown(status_badge(ev), unsafe_allow_html=True)
            with c3:
                st.caption(f"Method: {v.get('verification_method','—')}")
            st.markdown(
                "<hr style='border:none;border-top:1px solid #f1f5f9;margin:4px 0;'>",
                unsafe_allow_html=True,
            )
else:
    st.info("Run an analysis above or load a completed case to view evidence.")

st.markdown(
    "<hr style='border:none;border-top:2px solid #f1f5f9;margin:32px 0;'>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — REPORT VIEWER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='section-heading'>Generated Report</div>",
    unsafe_allow_html=True,
)

result = st.session_state.analysis_result

if result:
    stages      = result.get("stages_detail", {})
    report_text = result.get("report_text", "")
    uncertainty = result.get("uncertainty_notes", "")

    # Report text
    if report_text:
        st.markdown(report_text)
        st.download_button(
            "Download Report (.txt)",
            data=report_text,
            file_name=f"report_{result.get('case_id','case')[:8]}.txt",
            mime="text/plain",
        )
    else:
        st.info("No report text generated.")

    if uncertainty:
        with st.expander("Uncertainty Notes", expanded=False):
            st.markdown(uncertainty)

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    # Stage 1 — Visual Observations
    s1 = stages.get("stage1_observations", {})
    if s1:
        with st.expander("Visual Observations — Stage 1", expanded=False):
            pos = s1.get("positive_findings", [])
            if pos:
                st.markdown("**Positive Findings**")
                for f in pos:
                    label = f.get("label","—") if isinstance(f, dict) else str(f)
                    conf  = f.get("confidence","medium") if isinstance(f, dict) else "medium"
                    desc  = f.get("visual_description","") if isinstance(f, dict) else ""
                    color = {"high":"#15803d","low":"#b45309","medium":"#2563eb"}.get(conf,"#64748b")
                    st.markdown(
                        f"- **{label}** "
                        f"<span style='font-size:11px;color:{color};'>[{conf} confidence]</span>",
                        unsafe_allow_html=True,
                    )
                    if desc:
                        st.caption(f"  {desc}")
            neg = s1.get("negative_observations",[])
            if neg:
                st.markdown("**Pertinent Negatives**")
                for n in neg:
                    st.markdown(f"- {n}")
            unc = s1.get("uncertain_observations",[])
            if unc:
                st.markdown("**Uncertain Observations**")
                for u in unc:
                    st.markdown(f"- {u}")

    # Stage 4 — Verification summary
    s4 = stages.get("stage4_verifications", {})
    if s4:
        with st.expander("Verification Summary — Stage 4", expanded=False):
            score = s4.get("overall_consistency_score")
            if score is not None:
                pct   = int(score * 100)
                color = "#15803d" if pct>=70 else ("#b45309" if pct>=40 else "#c81e1e")
                st.markdown(
                    f"**Consistency Score:** "
                    f"<span style='font-size:1.5rem;font-weight:800;color:{color};'>{pct}%</span>",
                    unsafe_allow_html=True,
                )
                st.progress(min(1.0, max(0.0, score)))
            audit = s4.get("rule_audit", {}) or s4.get("audit", {})
            if isinstance(audit, dict) and audit:
                st.markdown("**Rule Audit**")
                for rule, passed in audit.items():
                    color = "#15803d" if passed else "#c81e1e"
                    st.markdown(
                        f"<span style='color:{color};font-weight:600;'>{'Pass' if passed else 'Fail'}</span>  {rule}",
                        unsafe_allow_html=True,
                    )

    # Stage 5 info
    s5 = stages.get("stage5_report", {})
    if s5:
        with st.expander("Report Generation Info — Stage 5", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Domain:** {s5.get('domain','—')}")
            with c2:
                st.markdown(f"**Model:** `{s5.get('model_version','—')}`")
            limitations = s5.get("limitations",[]) or s5.get("uncertainty_notes","")
            if limitations:
                st.markdown("**Limitations**")
                if isinstance(limitations, list):
                    for l in limitations:
                        st.markdown(f"- {l}")
                else:
                    st.markdown(str(limitations))
else:
    st.info("Run an analysis above to view the generated report.")

st.markdown(
    "<hr style='border:none;border-top:2px solid #f1f5f9;margin:32px 0;'>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — EXPERIMENT COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='section-heading'>Experiment Comparison — Conditions A, B, C, D</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#64748b;font-size:13px;margin:-8px 0 16px 0;'>"
    "Ablation study metrics from actual saved analysis records.</p>",
    unsafe_allow_html=True,
)

try:
    comp_data  = api.get_comparison_metrics()
    conditions = comp_data.get("conditions", [])
    total_runs = comp_data.get("total_analyzed_runs", 0)

    if conditions and total_runs > 0:
        import pandas as pd

        # KPI-style condition summary
        cond_cols = st.columns(min(4, max(1, len(conditions))))
        for i, cond in enumerate(conditions):
            name  = cond.get("display_name", cond.get("condition_key","—"))
            runs  = cond.get("run_count", 0)
            score = cond.get("mean_consistency_score", 0.0)
            sc    = "#15803d" if score>=0.7 else ("#b45309" if score>=0.4 else "#c81e1e")
            with cond_cols[i % len(cond_cols)]:
                st.markdown(
                    f"<div class='kpi-card'>"
                    f"<div style='font-size:12px;font-weight:700;color:#374151;margin-bottom:8px;'>{name}</div>"
                    f"<div class='kpi-value' style='color:{sc};font-size:1.6rem;'>{score:.0%}</div>"
                    f"<div class='kpi-label'>Consistency</div>"
                    f"<div class='kpi-sub'>{runs} run(s)</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

        # Metrics table
        table_rows = [
            {
                "Condition":     cond.get("display_name", cond.get("condition_key","—")),
                "Runs":          cond.get("run_count",0),
                "Consistency":   f"{cond.get('mean_consistency_score',0.0):.3f}",
                "Supported":     cond.get("supported_claims",0),
                "Unsupported":   cond.get("unsupported_claims",0),
                "Inconclusive":  cond.get("inconclusive_claims",0),
                "Avg Time (s)":  f"{cond.get('avg_execution_seconds',0.0):.1f}",
            }
            for cond in conditions
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

        # Charts in two columns
        bar_col1, bar_col2 = st.columns(2, gap="large")
        cond_names = [c.get("display_name", c.get("condition_key","?"))[:25] for c in conditions]

        with bar_col1:
            st.markdown(
                "<div class='section-heading' style='font-size:11px;'>Consistency Score</div>",
                unsafe_allow_html=True,
            )
            score_df = pd.DataFrame({
                "Condition":    cond_names,
                "Consistency":  [c.get("mean_consistency_score",0.0) for c in conditions],
            }).set_index("Condition")
            st.bar_chart(score_df, color="#3b82f6", height=220)

        with bar_col2:
            st.markdown(
                "<div class='section-heading' style='font-size:11px;'>Claims Breakdown</div>",
                unsafe_allow_html=True,
            )
            claims_df = pd.DataFrame({
                "Condition":   cond_names,
                "Supported":   [c.get("supported_claims",0) for c in conditions],
                "Unsupported": [c.get("unsupported_claims",0) for c in conditions],
                "Inconclusive":[c.get("inconclusive_claims",0) for c in conditions],
            }).set_index("Condition")
            st.bar_chart(claims_df, height=220)

        # Per-run detail
        with st.expander("Per-Experiment Run Details", expanded=False):
            try:
                experiments = api.list_experiments()
                if experiments:
                    exp_rows = [
                        {
                            "ID":        e.get("experiment_id","—")[:12],
                            "Condition": e.get("condition","—"),
                            "Results":   e.get("results_count",0),
                            "Registered":(e.get("execution_time") or "—")[:19],
                        }
                        for e in experiments
                    ]
                    st.dataframe(pd.DataFrame(exp_rows), use_container_width=True, hide_index=True)
                else:
                    st.info("No experiment records found.")
            except Exception as e:
                st.warning(f"Could not load experiments: {e}")
    else:
        st.info(
            "No experiment results found yet. "
            "Run analyses with different conditions to populate this section."
        )
except Exception as e:
    if online:
        st.warning(f"Could not load comparison metrics: {e}")
    else:
        st.info("Backend is offline. Comparison metrics unavailable.")

st.markdown(
    "<hr style='border:none;border-top:2px solid #f1f5f9;margin:32px 0;'>",
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — CASE HISTORY
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    "<div class='section-heading'>Case History</div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<p style='color:#64748b;font-size:13px;margin:-8px 0 16px 0;'>"
    "Browse all previously processed research cases. "
    "File paths are not exposed — images are served via secure API.</p>",
    unsafe_allow_html=True,
)

# Filters
f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
with f_col1:
    domain_filter = st.selectbox("Domain", ["All", "Chest", "Fracture"], key="hist_domain")
with f_col2:
    status_filter = st.selectbox("Status", ["All", "Pending", "Processing", "Completed", "Error"], key="hist_status")
with f_col3:
    st.markdown("<div style='margin-top:26px;'></div>", unsafe_allow_html=True)
    st.button("Refresh", key="hist_refresh")

try:
    domain_param  = domain_filter.lower() if domain_filter != "All" else None
    all_cases     = api.list_cases(domain=domain_param, limit=100)
    if status_filter != "All":
        all_cases = [c for c in all_cases if c.get("status","").lower() == status_filter.lower()]

    if all_cases:
        import pandas as pd
        st.markdown(
            f"<span style='font-size:12px;color:#94a3b8;'>{len(all_cases)} case(s)</span>",
            unsafe_allow_html=True,
        )
        tbl = [
            {
                "Case ID": c.get("case_id","—")[:12],
                "Domain":  c.get("domain","—").title(),
                "Status":  c.get("status","—").title(),
                "Created": (c.get("created_at") or "—")[:19],
            }
            for c in all_cases
        ]
        st.dataframe(pd.DataFrame(tbl), use_container_width=True, hide_index=True)

        # Detail viewer
        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)
        case_ids    = [c.get("case_id","") for c in all_cases]
        disp_labels = [
            f"{cid[:12]}  —  {c.get('domain','?').title()}  —  {c.get('status','?').title()}"
            for cid, c in zip(case_ids, all_cases)
        ]
        sel_idx = st.selectbox(
            "Select case to inspect",
            range(len(case_ids)),
            format_func=lambda i: disp_labels[i],
            key="hist_sel",
        )
        if st.button("Load Case Detail", key="hist_load"):
            cid = case_ids[sel_idx]
            with st.spinner(f"Loading {cid[:12]}..."):
                try:
                    det = api.get_case_full(cid)
                    st.session_state["hist_detail"] = det
                except Exception as e:
                    st.error(f"Failed to load case: {e}")

        det = st.session_state.get("hist_detail")
        if det:
            cid = det.get("case_id","—")
            st.markdown(f"### Case Detail: `{cid[:16]}`")
            d1, d2, d3 = st.columns(3)
            with d1:
                st.markdown(f"**Domain:** {det.get('domain','—').title()}")
            with d2:
                st.markdown(f"**Status:** {det.get('status','—').title()}")
            with d3:
                created = det.get("created_at","—")
                st.markdown(f"**Created:** {created[:19] if created != '—' else '—'}")

            hist = det.get("clinical_history")
            if hist:
                with st.expander("Clinical History", expanded=False):
                    st.markdown(f"**Source:** {hist.get('source_type','—')}")
                    st.markdown(hist.get("history_text","—"))

            imgs = det.get("images", [])
            if imgs:
                st.markdown("**Attached Images**")
                for img in imgs:
                    img_id = img.get("image_id","—")
                    ic1, ic2, ic3 = st.columns([2, 2, 2])
                    with ic1:
                        st.markdown(f"`{img_id[:12]}`")
                    with ic2:
                        st.markdown(f"{img.get('image_format','—')}  {img.get('width','?')} x {img.get('height','?')} px")
                    with ic3:
                        if st.button("Preview", key=f"prev_{img_id}"):
                            try:
                                img_bytes = api.get_image_bytes(img_id)
                                st.image(img_bytes, caption=f"Image {img_id[:12]}", use_container_width=True)
                            except Exception as e:
                                st.warning(f"Preview unavailable: {e}")

            analyses = det.get("analyses", [])
            if analyses:
                st.markdown(f"**Analyses ({len(analyses)})**")
                for a in analyses:
                    aid = a.get("analysis_id","—")
                    with st.expander(
                        f"Analysis {aid[:12]}  —  {a.get('condition','—')}  —  {(a.get('created_at') or '—')[:10]}",
                        expanded=False,
                    ):
                        ac1, ac2 = st.columns(2)
                        with ac1:
                            st.markdown(f"Model: `{a.get('model_version','—')}`")
                        with ac2:
                            st.markdown(f"Prompt: `{a.get('prompt_version','—')}`")

                        locs = a.get("localizations", [])
                        if locs:
                            lr = [
                                {
                                    "Anatomy":    l.get("anatomy","—"),
                                    "Laterality": l.get("laterality","—"),
                                    "Source":     "[REF] Ground Truth" if l.get("source_type")=="ground_truth_reference" else "[AI PRED] Approximate",
                                    "Coordinates":str(l.get("coordinates","—")),
                                }
                                for l in locs
                            ]
                            st.dataframe(pd.DataFrame(lr), use_container_width=True, hide_index=True)

                        rep = a.get("report")
                        if rep and rep.get("report_text"):
                            with st.expander("Report", expanded=False):
                                st.markdown(rep["report_text"])
    else:
        st.info("No cases found matching the selected filters.")
except Exception as e:
    if online:
        st.warning(f"Could not load case history: {e}")
    else:
        st.info("Backend is offline. Case history unavailable.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<hr style='border:none;border-top:1px solid #f1f5f9;margin:40px 0 16px 0;'>"
    "<p style='text-align:center;font-size:11px;color:#cbd5e1;'>"
    "Medical Vision &amp; Diagnostics — Research Prototype. "
    "Not validated for clinical diagnosis. All outputs require professional review."
    "</p>",
    unsafe_allow_html=True,
)
