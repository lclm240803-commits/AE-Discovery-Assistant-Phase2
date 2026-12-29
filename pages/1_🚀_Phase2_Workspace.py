import json
import streamlit as st
from openai import OpenAI
from supabase import create_client
from utility import check_password
from cis_parser import extract_text_from_upload, parse_cis_requirements, SAMPLE_CIS_TEXT

st.set_page_config(page_title="AE Workspace (Phase 2)", page_icon="🚀", layout="wide")

if not check_password():
    st.stop()

client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])


# ── Supabase Data Loader (Cached) ──────────────────────────────
@st.cache_resource
def get_supabase():
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


@st.cache_data(ttl=300)
def load_ae_profiles() -> list[dict]:
    resp = get_supabase().table("AE_Mock_Dataset").select("*").execute()
    return resp.data or []


def get_sub_sector(row: dict) -> str:
    for k, v in row.items():
        if k.lower().startswith("sub-sector") and v:
            return str(v).strip()
    return ""


def is_wsq_certified(row: dict) -> bool:
    val = str(row.get("ACTA/ACLP Certified") or "").strip().upper()
    return val in ("ACTA", "ACLP")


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


# ── Session State Defaults ─────────────────────────────────────
st.session_state.setdefault("req_tags", [])
st.session_state.setdefault("active_tags", [])
st.session_state.setdefault("raw_brief", "")
st.session_state.setdefault("match_results", None)   # None = not searched yet
st.session_state.setdefault("shortlist_names", [])
st.session_state.setdefault("view_mode", "input")    # input | shortlist | compare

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
            st.rerun()

# ── Frame 1: Dual Input & Editable Tags ────────────────────────
with st.expander("1. Training Requirements (CIS Upload or Manual Entry)", expanded=(st.session_state["view_mode"] == "input")):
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
                    with st.container(border=True):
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

        # Sticky-style action bar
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

    # ── Day 3 Preview Hand-off (Compare Mode) ──────────────────
    elif st.session_state["view_mode"] == "compare":
        sel_names = st.session_state["shortlist_names"]
        if len(matches) >= 4:
            if st.button("← Back to Shortlist"):
                st.session_state["view_mode"] = "shortlist"
                st.rerun()

        st.subheader(f"3. Compare View ({len(sel_names)} AEs Selected)")
        st.success(
            f"Day 2 routing complete! Ready for Day 3 side-by-side matrix, charts & 'Click to find out more' drawer for: **{', '.join(sel_names)}**"
        )
