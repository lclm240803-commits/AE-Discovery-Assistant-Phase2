import json
import altair as alt
import pandas as pd
import streamlit as st
from openai import OpenAI
from supabase import create_client
from utility import check_password
from cis_parser import extract_text_from_upload, parse_cis_requirements, SAMPLE_CIS_TEXT

st.set_page_config(page_title="AE Workspace (Phase 2)", page_icon="🚀", layout="wide")

if not check_password():
    st.stop()

client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])


# ── Supabase Data Loaders (Cached) ─────────────────────────────
@st.cache_resource
def get_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


@st.cache_data(ttl=300)
def load_ae_profiles() -> list[dict]:
    resp = get_supabase().table("AE_Mock_Dataset").select("*").execute()
    return resp.data or []


@st.cache_data(ttl=300)
def load_ae_engagements() -> list[dict]:
    """Load AE_Engagement flexibly; fail gracefully if inaccessible."""
    try:
        resp = get_supabase().table("AE_Engagement").select("*").execute()
        return resp.data or []
    except Exception:
        return []


def get_sub_sector(row: dict) -> str:
    for k, v in row.items():
        if k.lower().startswith("sub-sector") and v:
            return str(v).strip()
    return ""


def is_wsq_certified(row: dict) -> bool:
    val = str(row.get("ACTA/ACLP Certified") or "").strip().upper()
    return val in ("ACTA", "ACLP")


def safe_float(val, default=0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def safe_int(val, default=0) -> int:
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return default


def get_engagements_for_ae(ae_name: str, engagements: list[dict]) -> list[dict]:
    """Match engagement rows across Fictional AE 1 / 2 / 3 columns."""
    target = ae_name.strip().lower()
    if not target or not engagements:
        return []
    ae_cols = ("Fictional AE 1", "Fictional AE 2", "Fictional AE 3")
    display_cols = [
        "Engagement ID",
        "Sub-Sector",
        "Course Title",
        "Course Run ID / Remarks",
        "Mode of Delivery",
        "Training Date",
        "Course Start Date",
        "Programme Manager",
    ]
    matched = []
    for row in engagements:
        if any(str(row.get(c) or "").strip().lower() == target for c in ae_cols):
            matched.append({c: row.get(c, "") for c in display_cols if c in row})
    return matched


def build_compact_catalog(profiles: list[dict]) -> list[dict]:
    """Strip PII before sending AE records to the LLM matcher."""
    catalog = []
    for idx, r in enumerate(profiles):
        catalog.append({
            "id": idx,
            "name": r.get("Full Name", ""),
            "designation": r.get("Designation", ""),
            "org": r.get("Organisation", ""),
            "sub_sector": get_sub_sector(r),
            "domain": r.get("Domain Expertise", ""),
            "highest_qual": r.get("Highest Academic Qualifications", ""),
            "quals": r.get("Academic Qualifications", ""),
            "sector_yrs": r.get("Years in Social Service Sector/Relevant Sector", 0),
            "training_yrs": r.get("Training Experience", 0),
            "wsq": r.get("ACTA/ACLP Certified", ""),
            "dace": r.get("DACE/DDDLP Certified", ""),
            "developer": r.get("Developer (courseware / e-learning)", ""),
            "runs_fy25": r.get("No of runs in FY25", 0),
            "eff_fy25": r.get("Ave AE effectiveness in FY25", 0),
        })
    return catalog


def match_aes_with_llm(active_tags: list[str], profiles: list[dict]) -> list[dict]:
    """Return matching AE indices with fit score, tier, and short rationale."""
    catalog = build_compact_catalog(profiles)
    system_prompt = (
        "You are an objective Adult Educator (AE) matching engine for a social service training institute. "
        "Match the user's requirement tags strictly against the provided AE catalog JSON. "
        "Rules:\n"
        "1. Include ONLY AEs who have genuine documented or closely related alignment to the topic/domain. "
        "If the requirement is outside social service scope (e.g., civil engineering, aviation), return an empty list.\n"
        "2. Do NOT invent credentials or experience.\n"
        "3. ACTA and ACLP carry equal WSQ standing.\n"
        "4. Return ONLY valid JSON with key 'matches': a list of objects sorted by fit_score descending, each with:\n"
        "   - 'id' (int, matching the catalog id)\n"
        "   - 'fit_score' (int, number of tags meaningfully matched, 0 to total tag count)\n"
        "   - 'tier' ('High Alignment' or 'Related')\n"
        "   - 'reason' (1 short phrase, max 12 words, citing documented domain/qual)\n"
        "   - 'gap' (short phrase for unmet tag, or 'None documented')\n"
    )
    user_payload = (
        f"Requirement tags ({len(active_tags)} total): {json.dumps(active_tags)}\n\n"
        f"AE Catalog:\n{json.dumps(catalog)}"
    )
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_payload},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    results = []
    seen = set()
    for m in data.get("matches", []):
        idx = m.get("id")
        if isinstance(idx, int) and 0 <= idx < len(profiles) and idx not in seen:
            seen.add(idx)
            results.append({
                "profile": profiles[idx],
                "fit_score": min(int(m.get("fit_score", 0)), len(active_tags)),
                "tier": m.get("tier", "Related"),
                "reason": m.get("reason", ""),
                "gap": m.get("gap", "Not documented"),
            })
    return results


# ── Progressive Drill-Down Modal ("Click to find out more") ────
@st.dialog("AE Full Evidence Drawer", width="large")
def show_ae_detail_dialog(match_item: dict, total_tags: int, engagements: list[dict]):
    p = match_item["profile"]
    name = p.get("Full Name", "Unknown AE")

    st.markdown(f"### {name}")
    st.caption(f"{p.get('Designation', '')} · {p.get('Organisation', '')}")

    tab_ev, tab_hist, tab_raw = st.tabs([
        "1. Evidence & Gaps",
        "2. Course History",
        "3. Full Record (Non-PII)",
    ])

    with tab_ev:
        c1, c2, c3 = st.columns(3)
        c1.metric("Requirement Fit", f"{match_item['fit_score']} / {total_tags}")
        c2.metric("FY25 Effectiveness", f"{p.get('Ave AE effectiveness in FY25', '-')} / 5.0")
        c3.metric("FY25 Course Runs", f"{p.get('No of runs in FY25', '-')}")

        st.divider()
        tier_badge = "🟢 Documented (High Alignment)" if match_item["tier"] == "High Alignment" else "🟡 Related Evidence"
        st.markdown(f"**Alignment Tier:** {tier_badge}")
        st.markdown(f"**Match Rationale:** {match_item['reason'] or 'Not documented in available records'}")

        gap_text = match_item.get("gap", "Not documented")
        if gap_text and gap_text.lower() not in ("none", "none documented"):
            st.markdown(f"**Information Gaps:** ⚪ {gap_text}")
        else:
            st.markdown("**Information Gaps:** 🟢 No major unmet gaps flagged")

        st.markdown("**Documented Domain Expertise:**")
        st.info(p.get("Domain Expertise") or "Not documented in available records")

        st.markdown("**Rates Remarks:**")
        st.caption(p.get("Rates Remarks") or "Not documented in available records")

    with tab_hist:
        ae_courses = get_engagements_for_ae(name, engagements)
        if ae_courses:
            st.caption(f"Showing **{len(ae_courses)}** engagement record(s) matched from `AE_Engagement`.")
            df_eng = pd.DataFrame(ae_courses)
            st.dataframe(df_eng, use_container_width=True, hide_index=True)
        else:
            st.info(
                "No course-level rows matched by name in `AE_Engagement` "
                "(showing summary FY25 runs from `AE_Mock_Dataset`: "
                f"**{p.get('No of runs in FY25', 'Not documented')}** runs, "
                f"avg effectiveness **{p.get('Ave AE effectiveness in FY25', 'Not documented')}/5**)."
            )

    with tab_raw:
        # Exclude PII fields from the audit view
        pii_keys = {"contact number", "email", "address", "race", "gender", "preferred name"}
        clean_record = {
            k: ("Not documented" if v is None or str(v).strip() == "" else str(v))
            for k, v in p.items()
            if k.lower() not in pii_keys
        }
        df_raw = pd.DataFrame(
            [{"Field": k, "Recorded Value": v} for k, v in clean_record.items()]
        )
        st.dataframe(df_raw, use_container_width=True, hide_index=True)

    st.caption("Decision support only — no candidate is ranked 'best'. Final engagement discretion remains with the officer.")


# ── Criteria Definitions (Customizable Matrix) ─────────────────
ALL_CRITERIA = [
    "Alignment & Fit",
    "WSQ Standing (ACTA/ACLP)",
    "FY25 Eval Rating",
    "FY25 Course Runs",
    "Sector & Training Exp.",
    "Highest Qualification",
    "DACE / DDDLP Certified",
    "Courseware Developer",
    "AE Rates (L1–L6)",
    "TAEPP Registration",
    "Match Rationale & Gap",
]

DEFAULT_CRITERIA = [
    "Alignment & Fit",
    "WSQ Standing (ACTA/ACLP)",
    "FY25 Eval Rating",
    "FY25 Course Runs",
    "Sector & Training Exp.",
    "Highest Qualification",
]


def render_criterion_cell(criterion: str, m: dict, total_tags: int):
    """Render one concise visual cell inside a comparison card."""
    p = m["profile"]

    if criterion == "Alignment & Fit":
        badge = "🟢 High Alignment" if m["tier"] == "High Alignment" else "🟡 Related"
        st.markdown(f"**Alignment & Fit:** {badge}")
        st.progress(m["fit_score"] / total_tags, text=f"{m['fit_score']} / {total_tags} tags matched")

    elif criterion == "WSQ Standing (ACTA/ACLP)":
        wsq_val = str(p.get("ACTA/ACLP Certified") or "").strip().upper()
        if wsq_val in ("ACTA", "ACLP"):
            st.markdown(f"**WSQ Standing:** 🟢 {wsq_val} (Verified)")
        else:
            st.markdown("**WSQ Standing:** ⚪ Not documented")

    elif criterion == "FY25 Eval Rating":
        eff = safe_float(p.get("Ave AE effectiveness in FY25"), 0.0)
        st.markdown(f"**FY25 Eval Rating:** ★ {eff:.1f} / 5.0")
        st.progress(min(eff / 5.0, 1.0))

    elif criterion == "FY25 Course Runs":
        runs = safe_int(p.get("No of runs in FY25"), 0)
        st.markdown(f"**FY25 Course Runs:** **{runs}** runs")

    elif criterion == "Sector & Training Exp.":
        sec_yrs = safe_int(p.get("Years in Social Service Sector/Relevant Sector"), 0)
        trn_yrs = safe_int(p.get("Training Experience"), 0)
        st.markdown(f"**Experience:** {sec_yrs} yrs sector · {trn_yrs} yrs training")

    elif criterion == "Highest Qualification":
        hq = str(p.get("Highest Academic Qualifications") or "").strip()
        if hq:
            st.markdown(f"**Qualification:** 🟢 {hq}")
        else:
            st.markdown("**Qualification:** ⚪ Not documented")

    elif criterion == "DACE / DDDLP Certified":
        val = str(p.get("DACE/DDDLP Certified") or "").strip().lower()
        badge = "🟢 Yes" if val == "yes" else ("⚪ No" if val == "no" else "⚪ Not documented")
        st.markdown(f"**DACE / DDDLP:** {badge}")

    elif criterion == "Courseware Developer":
        val = str(p.get("Developer (courseware / e-learning)") or "").strip().lower()
        badge = "🟢 Yes" if val == "yes" else ("⚪ No" if val == "no" else "⚪ Not documented")
        st.markdown(f"**Courseware Dev:** {badge}")

    elif criterion == "AE Rates (L1–L6)":
        r_b = p.get("AE Rates (Basic L1/L2)", "-")
        r_i = p.get("AE Rates (Intermediate L3/L4)", "-")
        r_a = p.get("AE Rates (Advanced L5/L6)", "-")
        st.markdown(f"**AE Rates ($/hr):** L1/2 `${r_b}` · L3/4 `${r_i}` · L5/6 `${r_a}`")

    elif criterion == "TAEPP Registration":
        reg = str(p.get("TAEPP AE Registration no") or "").strip()
        end_dt = str(p.get("TAEPP Membership end date") or "").strip()
        if reg and reg.lower() != "not registered":
            st.markdown(f"**TAEPP:** 🟢 {reg} (til {end_dt or 'N/A'})")
        else:
            st.markdown("**TAEPP:** ⚪ Not registered")

    elif criterion == "Match Rationale & Gap":
        st.markdown(f"**Rationale:** _{m['reason'] or 'Not documented'}_")
        gap = m.get("gap", "Not documented")
        if gap and gap.lower() not in ("none", "none documented"):
            st.markdown(f"**Gap:** ⚪ {gap}")
        else:
            st.markdown("**Gap:** 🟢 None flagged")


def build_export_df(selected_matches: list[dict], criteria: list[str], total_tags: int) -> pd.DataFrame:
    rows = []
    for m in selected_matches:
        p = m["profile"]
        row = {
            "Full Name": p.get("Full Name", ""),
            "Designation": p.get("Designation", ""),
            "Organisation": p.get("Organisation", ""),
        }
        for c in criteria:
            if c == "Alignment & Fit":
                row[c] = f"{m['tier']} ({m['fit_score']}/{total_tags})"
            elif c == "WSQ Standing (ACTA/ACLP)":
                row[c] = p.get("ACTA/ACLP Certified") or "Not documented"
            elif c == "FY25 Eval Rating":
                row[c] = p.get("Ave AE effectiveness in FY25", "")
            elif c == "FY25 Course Runs":
                row[c] = p.get("No of runs in FY25", "")
            elif c == "Sector & Training Exp.":
                row[c] = (
                    f"{p.get('Years in Social Service Sector/Relevant Sector', '-')} yrs sector / "
                    f"{p.get('Training Experience', '-')} yrs training"
                )
            elif c == "Highest Qualification":
                row[c] = p.get("Highest Academic Qualifications") or "Not documented"
            elif c == "DACE / DDDLP Certified":
                row[c] = p.get("DACE/DDDLP Certified") or "Not documented"
            elif c == "Courseware Developer":
                row[c] = p.get("Developer (courseware / e-learning)") or "Not documented"
            elif c == "AE Rates (L1–L6)":
                row[c] = (
                    f"L1/2 ${p.get('AE Rates (Basic L1/L2)', '-')}, "
                    f"L3/4 ${p.get('AE Rates (Intermediate L3/L4)', '-')}, "
                    f"L5/6 ${p.get('AE Rates (Advanced L5/L6)', '-')}"
                )
            elif c == "TAEPP Registration":
                row[c] = f"{p.get('TAEPP AE Registration no', '-')} (til {p.get('TAEPP Membership end date', '-')})"
            elif c == "Match Rationale & Gap":
                row[c] = f"{m['reason']} | Gap: {m['gap']}"
        rows.append(row)
    return pd.DataFrame(rows)


# ── Session State Defaults ─────────────────────────────────────
st.session_state.setdefault("req_tags", [])
st.session_state.setdefault("active_tags", [])
st.session_state.setdefault("raw_brief", "")
st.session_state.setdefault("match_results", None)   # None = not searched yet
st.session_state.setdefault("shortlist_names", [])
st.session_state.setdefault("view_mode", "input")    # input | shortlist | compare
st.session_state.setdefault("compare_criteria", DEFAULT_CRITERIA.copy())

st.title("AE Discovery & Comparison Workspace")
st.caption("Phase 2 Prototype · Synthetic / Non-PII Data Only — do **not** upload real CIS files.")

# ── Top Reset Helper ───────────────────────────────────────────
if st.session_state["view_mode"] != "input":
    col_nav1, col_nav2 = st.columns([4, 1])
    with col_nav2:
        if st.button("🔄 Start New Search", use_container_width=True):
            for k in ["req_tags", "active_tags", "raw_brief", "match_results", "shortlist_names"]:
                st.session_state[k] = None if k == "match_results" else ([] if k != "raw_brief" else "")
            st.session_state["view_mode"] = "input"
            st.session_state["compare_criteria"] = DEFAULT_CRITERIA.copy()
            st.rerun()

# ── Frame 1: Dual Input & Editable Tags ────────────────────────
with st.expander(
    "1. Training Requirements (CIS Upload or Manual Entry)",
    expanded=(st.session_state["view_mode"] == "input"),
):
    input_mode = st.radio(
        "How would you like to define training requirements?",
        ["Upload CIS (.pdf / .docx)", "Enter Requirements Manually"],
        horizontal=True,
    )

    if input_mode == "Upload CIS (.pdf / .docx)":
        col_up, col_sample = st.columns([3, 1])
        with col_up:
            uploaded = st.file_uploader(
                "Drop Course Information Sheet here (in-memory only, not saved)",
                type=["pdf", "docx"],
            )
        with col_sample:
            st.write("")
            st.write("")
            use_sample = st.button("✨ Try Sample CIS", use_container_width=True)

        if use_sample:
            with st.spinner("Extracting requirement tags from sample CIS..."):
                st.session_state["raw_brief"] = SAMPLE_CIS_TEXT
                st.session_state["req_tags"] = parse_cis_requirements(SAMPLE_CIS_TEXT, client)
                st.session_state["match_results"] = None
                st.session_state["shortlist_names"] = []
                st.session_state["view_mode"] = "input"
                st.rerun()

        if uploaded is not None:
            extracted = extract_text_from_upload(uploaded)
            if len(extracted) < 40:
                st.warning(
                    "Could not read enough text from this file (it may be a scanned image PDF). "
                    "Please switch to **Enter Requirements Manually** and paste the key requirements."
                )
            elif st.button("Extract Requirements from CIS", type="primary"):
                with st.spinner("Extracting requirement tags..."):
                    st.session_state["raw_brief"] = extracted
                    st.session_state["req_tags"] = parse_cis_requirements(extracted, client)
                    st.session_state["match_results"] = None
                    st.session_state["shortlist_names"] = []
                    st.session_state["view_mode"] = "input"
                    st.rerun()
    else:
        manual_text = st.text_area(
            "Describe your training requirement:",
            value=st.session_state["raw_brief"],
            height=110,
            placeholder="e.g., Looking for a WSQ ACLP/ACTA trainer with MSW background in trauma-informed care for youth-at-risk...",
        )
        if st.button("Parse into Requirement Tags", type="primary") and manual_text.strip():
            with st.spinner("Extracting requirement tags..."):
                st.session_state["raw_brief"] = manual_text.strip()
                st.session_state["req_tags"] = parse_cis_requirements(manual_text.strip(), client)
                st.session_state["match_results"] = None
                st.session_state["shortlist_names"] = []
                st.session_state["view_mode"] = "input"
                st.rerun()

    if st.session_state["req_tags"]:
        st.divider()
        selected_tags = st.multiselect(
            "Active requirement tags (remove or add before searching):",
            options=st.session_state["req_tags"],
            default=st.session_state["req_tags"],
        )

        col_add, col_btn = st.columns([3, 1])
        with col_add:
            new_tag = st.text_input("Add another requirement tag", placeholder="e.g., Delivery Mode: Blended")
        with col_btn:
            st.write("")
            st.write("")
            if st.button("+ Add Tag", use_container_width=True) and new_tag.strip():
                if new_tag.strip() not in st.session_state["req_tags"]:
                    st.session_state["req_tags"].append(new_tag.strip())
                    st.rerun()

        st.session_state["active_tags"] = selected_tags

        if st.button("🔍 Find Matching AEs", type="primary", disabled=len(selected_tags) == 0):
            with st.spinner("Matching verified tags against AE records in Supabase..."):
                profiles = load_ae_profiles()
                matches = match_aes_with_llm(selected_tags, profiles)
                st.session_state["match_results"] = matches
                st.session_state["shortlist_names"] = []

                # Adaptive Routing
                if 2 <= len(matches) <= 3:
                    st.session_state["shortlist_names"] = [m["profile"]["Full Name"] for m in matches]
                    st.session_state["view_mode"] = "compare"
                else:
                    st.session_state["view_mode"] = "shortlist"
                st.rerun()


# ── Frame 2: KPI Overview Strip & Adaptive Routing ─────────────
matches = st.session_state["match_results"]
if matches is not None:
    st.divider()
    total_tags = max(len(st.session_state["active_tags"]), 1)
    high_count = sum(1 for m in matches if m["tier"] == "High Alignment")
    wsq_count = sum(1 for m in matches if is_wsq_certified(m["profile"]))

    st.subheader("2. Match Overview")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("AEs Matched", len(matches))
    k2.metric("High Alignment", high_count)
    k3.metric("WSQ Certified (ACTA/ACLP)", wsq_count)
    k4.metric("Active Criteria", total_tags)

    # ── Edge Case: 0 Matches ───────────────────────────────────
    if len(matches) == 0:
        st.warning(
            "No matching AEs were found in the available social service records. "
            "Try removing a strict requirement tag or verify that the topic falls within social service scope."
        )

    # ── Edge Case: 1 Match ─────────────────────────────────────
    elif len(matches) == 1:
        st.info("Only **1** AE matched these strict criteria. Remove a tag above to broaden results if needed.")
        m = matches[0]
        p = m["profile"]
        with st.container(border=True):
            st.markdown(f"### {p.get('Full Name')} — {p.get('Designation')}")
            st.caption(f"{p.get('Organisation', '')} · {p.get('Highest Academic Qualifications', '')}")
            st.progress(m["fit_score"] / total_tags, text=f"Requirement Fit: {m['fit_score']} / {total_tags}")
            st.write(f"**Match note:** {m['reason']}")
            st.write(f"**Gap:** {m['gap']}")
            if st.button("🔎 Click to find out more", key="btn_single_detail"):
                show_ae_detail_dialog(m, total_tags, load_ae_engagements())

    # ── Frame 3: Shortlist Grid (4+ Matches) ───────────────────
    elif st.session_state["view_mode"] == "shortlist":
        st.markdown(
            f"**{len(matches)} matching AEs found** — shortlist **2 to 4 candidates** to compare side-by-side."
        )

        quick_filter = st.radio(
            "Quick filter:",
            ["All Matches", "High Alignment Only", "WSQ Certified Only"],
            horizontal=True,
            label_visibility="collapsed",
        )

        filtered = matches
        if quick_filter == "High Alignment Only":
            filtered = [m for m in matches if m["tier"] == "High Alignment"]
        elif quick_filter == "WSQ Certified Only":
            filtered = [m for m in matches if is_wsq_certified(m["profile"])]

        current_selected = set(st.session_state["shortlist_names"])
        cols_per_row = 3

        for i in range(0, len(filtered), cols_per_row):
            row_cols = st.columns(cols_per_row)
            for j, col in enumerate(row_cols):
                if i + j >= len(filtered):
                    break
                m = filtered[i + j]
                p = m["profile"]
                name = p.get("Full Name", f"AE-{i+j}")
                wsq_val = str(p.get("ACTA/ACLP Certified") or "").strip()
                wsq_badge = f"WSQ: {wsq_val.upper()}" if is_wsq_certified(p) else "WSQ: None"
                dace_val = "DACE/DDDLP" if str(p.get("DACE/DDDLP Certified", "")).strip().lower() == "yes" else None
                dev_val = "Courseware Dev" if str(p.get("Developer (courseware / e-learning)", "")).strip().lower() == "yes" else None
                badges = " · ".join(b for b in [m["tier"], wsq_badge, dace_val, dev_val] if b)

                with col:
                    with st.container(border=True, height=235):
                        is_checked = st.checkbox(
                            f"**{name}**",
                            value=(name in current_selected),
                            key=f"chk_{name}",
                        )
                        if is_checked and name not in current_selected:
                            if len(current_selected) < 4:
                                current_selected.add(name)
                            else:
                                st.toast("You can shortlist up to 4 AEs for side-by-side comparison.")
                        elif not is_checked and name in current_selected:
                            current_selected.discard(name)

                        st.caption(f"{p.get('Designation', '')} · {p.get('Organisation', '')}")
                        st.progress(
                            m["fit_score"] / total_tags,
                            text=f"Fit: {m['fit_score']}/{total_tags} · ★ {p.get('Ave AE effectiveness in FY25', '-')}/5 · {p.get('No of runs in FY25', '-')} runs",
                        )
                        st.caption(badges)
                        st.write(f"_{m['reason']}_")

        st.session_state["shortlist_names"] = sorted(current_selected)

        st.divider()
        bar_l, bar_r = st.columns([3, 1])
        sel_list = st.session_state["shortlist_names"]
        with bar_l:
            if sel_list:
                st.success(f"Shortlisted ({len(sel_list)}/4): **{', '.join(sel_list)}**")
            else:
                st.info("Tick **2 to 4** AEs above to proceed to side-by-side comparison.")
        with bar_r:
            if st.button(
                "⚖️ Proceed to Compare →",
                type="primary",
                disabled=not (2 <= len(sel_list) <= 4),
                use_container_width=True,
            ):
                st.session_state["view_mode"] = "compare"
                st.rerun()

    # ── Frame 4 & 5: User-Selected Criteria Matrix + Charts + Modal ──
    elif st.session_state["view_mode"] == "compare":
        sel_names = st.session_state["shortlist_names"]
        selected_matches = [
            m for m in matches if m["profile"].get("Full Name") in sel_names
        ]

        if len(matches) >= 4:
            if st.button("← Back to Shortlist"):
                st.session_state["view_mode"] = "shortlist"
                st.rerun()

        st.subheader(f"3. Side-by-Side Comparison ({len(selected_matches)} AEs Selected)")

        chosen_criteria = st.multiselect(
            "Choose comparison criteria (updates instantly — no re-search required):",
            options=ALL_CRITERIA,
            default=st.session_state["compare_criteria"],
        )
        st.session_state["compare_criteria"] = chosen_criteria

        if not chosen_criteria:
            st.info("Select at least one criterion above to display the comparison.")
        else:
            # Side-by-side candidate cards
            engagements_cache = load_ae_engagements()
            comp_cols = st.columns(len(selected_matches))
            for col, m in zip(comp_cols, selected_matches):
                p = m["profile"]
                name = p.get("Full Name", "AE")
                with col:
                    with st.container(border=True):
                        st.markdown(f"### {name}")
                        st.caption(f"{p.get('Designation', '')} · {p.get('Organisation', '')}")
                        st.divider()
                        for crit in chosen_criteria:
                            render_criterion_cell(crit, m, total_tags)
                        st.divider()
                        if st.button(
                            "🔎 Click to find out more",
                            key=f"detail_{name}",
                            use_container_width=True,
                        ):
                            show_ae_detail_dialog(m, total_tags, engagements_cache)

            # Visual snapshot charts (Altair for clean axes & grouped bars)
            st.divider()
            st.subheader("Visual Snapshot")

            chart_rows = []
            for m in selected_matches:
                p = m["profile"]
                chart_rows.append({
                    "AE": p.get("Full Name", ""),
                    "FY25 Eval": safe_float(p.get("Ave AE effectiveness in FY25")),
                    "FY25 Runs": safe_int(p.get("No of runs in FY25")),
                    "Sector Exp (yrs)": safe_int(p.get("Years in Social Service Sector/Relevant Sector")),
                    "Training Exp (yrs)": safe_int(p.get("Training Experience")),
                })
            df_chart = pd.DataFrame(chart_rows)

            ch1, ch2, ch3 = st.columns(3)

            with ch1:
                st.caption("**FY25 Effectiveness Rating (out of 5.0)**")
                c_eval = (
                    alt.Chart(df_chart)
                    .mark_bar(color="#0b6bcb")
                    .encode(
                        x=alt.X("AE:N", title=None, axis=alt.Axis(labelAngle=-25)),
                        y=alt.Y("FY25 Eval:Q", scale=alt.Scale(domain=[0, 5]), title="Rating"),
                        tooltip=["AE", alt.Tooltip("FY25 Eval:Q", format=".1f")],
                    )
                    .properties(height=250)
                )
                st.altair_chart(c_eval, use_container_width=True)

            with ch2:
                st.caption("**FY25 Course Runs Delivered**")
                max_runs = max(int(df_chart["FY25 Runs"].max()), 5)
                c_runs = (
                    alt.Chart(df_chart)
                    .mark_bar(color="#1f9d8b")
                    .encode(
                        x=alt.X("AE:N", title=None, axis=alt.Axis(labelAngle=-25)),
                        y=alt.Y("FY25 Runs:Q", scale=alt.Scale(domain=[0, max_runs + 5]), title="Runs"),
                        tooltip=["AE", "FY25 Runs"],
                    )
                    .properties(height=250)
                )
                st.altair_chart(c_runs, use_container_width=True)

            with ch3:
                st.caption("**Experience Comparison (Side-by-Side Years)**")
                df_exp_long = df_chart.melt(
                    id_vars="AE",
                    value_vars=["Sector Exp (yrs)", "Training Exp (yrs)"],
                    var_name="Type",
                    value_name="Years",
                )
                c_exp = (
                    alt.Chart(df_exp_long)
                    .mark_bar()
                    .encode(
                        x=alt.X("AE:N", title=None, axis=alt.Axis(labelAngle=-25)),
                        xOffset="Type:N",
                        y=alt.Y("Years:Q", title="Years"),
                        color=alt.Color("Type:N", legend=alt.Legend(orient="bottom", title=None)),
                        tooltip=["AE", "Type", "Years"],
                    )
                    .properties(height=250)
                )
                st.altair_chart(c_exp, use_container_width=True)

            # Export & governance footer
            st.divider()
            exp_l, exp_r = st.columns([3, 1])
            with exp_l:
                st.caption(
                    "ℹ️ **ACTA and ACLP carry equal WSQ standing.** "
                    "This workspace provides objective decision support only — no candidate is ranked 'best'. "
                    "Final engagement discretion remains with the officer."
                )
            with exp_r:
                csv_bytes = build_export_df(selected_matches, chosen_criteria, total_tags).to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️ Export Brief (.csv)",
                    data=csv_bytes,
                    file_name="ae_comparison_brief.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
