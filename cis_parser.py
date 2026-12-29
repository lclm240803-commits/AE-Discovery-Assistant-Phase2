import io
import json
from pypdf import PdfReader
from docx import Document
from openai import OpenAI


def extract_text_from_upload(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF or DOCX in memory."""
    name = uploaded_file.name.lower()
    raw_bytes = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    if name.endswith(".docx"):
        doc = Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also pull text from tables (common in Course Information Sheets)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)
        return "\n".join(paragraphs).strip()

    return ""


def parse_cis_requirements(raw_text: str, client: OpenAI) -> list[str]:
    """Use gpt-4o-mini to extract concise, editable requirement tag chips from CIS text."""
    system_prompt = (
        "You extract concise Adult Educator (AE) requirement tags from a Course Information Sheet (CIS) "
        "for a social service training institute. Return ONLY valid JSON with a single key 'tags' "
        "containing a list of 4 to 8 short tags (3–6 words each), formatted like "
        "'Sub-sector: Children & Youth', 'Topic: Trauma-Informed Care', 'Background: MSW / Counselling', "
        "'WSQ: ACTA/ACLP', or 'Mode: In-Person'. "
        "Do NOT invent qualifications not present in the text."
    )

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Extract requirement tags from:\n\"\"\"\n{raw_text[:8000]}\n\"\"\""},
        ],
    )

    data = json.loads(resp.choices[0].message.content)
    return [str(t).strip() for t in data.get("tags", []) if str(t).strip()]


SAMPLE_CIS_TEXT = """
Course Title: Trauma-Informed Practice for Youth Caseworkers
Target Audience: Social Workers and Youth Practitioners working with youth-at-risk
Sub-Sector: Children & Youth
Learning Outcomes: Apply trauma-informed care principles, conduct risk assessments,
and engage caregivers using motivational interviewing techniques.
Trainer Requirements: Adult Educator with clinical or social work background (MSW preferred),
WSQ ACTA or ACLP certified, at least 5 years of youth-sector facilitation experience.
Delivery Mode: In-Person (2 days)
"""
