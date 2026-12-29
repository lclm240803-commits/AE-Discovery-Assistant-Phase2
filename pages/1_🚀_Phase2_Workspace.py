import streamlit as st
from openai import OpenAI
from utility import check_password
from cis_parser import extract_text_from_upload, parse_cis_requirements, SAMPLE_CIS_TEXT

st.set_page_config(page_title="AE Workspace (Phase 2)", page_icon="🚀", layout="wide")

if not check_password():
    st.stop()

client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

st.title("AE Discovery & Comparison Workspace")
st.caption("Phase 2 Prototype · Synthetic / Non-PII Data Only — do **not** upload real CIS files.")

# Initialize session state
st.session_state.setdefault("req_tags", [])
st.session_state.setdefault("raw_brief", "")

# ── Frame 1: Dual Input ────────────────────────────────────────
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
            st.rerun()

# ── Editable Requirement Chips ─────────────────────────────────
if st.session_state["req_tags"]:
    st.divider()
    st.subheader("Parsed Requirements (Edit or Remove Before Searching)")

    selected_tags = st.multiselect(
        "Active requirement tags:",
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
        st.success(f"Ready to run Day 2 matching across **{len(selected_tags)}** verified tags!")
        st.write(selected_tags)
