import re

import numpy as np
import streamlit as st
from fastembed import TextEmbedding
from pypdf import PdfReader
from rank_bm25 import BM25Okapi

SAMPLE_GUIDELINE = """
2.16 Any deviation from established procedures should be documented and explained.
2.50 Regular quality reviews of APIs should be conducted, normally every year, and documented.
3.12 Training should be given regularly by qualified people, and training records should be kept.
3.21 Personnel should wear clean clothing suitable for their manufacturing work.
6.13 Batch records should be kept for at least one year after the expiry date of the batch.
"""

SAMPLE_SOP = """
2.1 QA must examine the completed batch record before the lot is shipped.
4.1 Batch records must be archived for six months after the expiry date of the lot.
5.1 New staff are taught basic GMP before starting work.
6.1 Operators must put on freshly laundered coveralls, mask and gloves before entering a production room.
7.1 Any departure from an approved instruction must be written up on form F-12 with a justification.
"""


# 1. Load
def read_file(file):
    if file.name.lower().endswith(".pdf"):
        return "\n".join(page.extract_text() for page in PdfReader(file).pages)
    return file.getvalue().decode("utf-8")


# 2. Split into numbered clauses, as in lesson 1
def split_clauses(text, name):
    starts = list(re.finditer(r"^\s*(\d{1,2}\.\d{1,2})\s+(?=[A-Z])", text, re.MULTILINE))
    clauses = []
    for i, start in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        body = " ".join(text[start.end():end].split())
        body = re.sub(r"© EMEA \d+ \d+", "", body).strip()             # drop page footers
        if ". " in body + " " and "...." not in body:       # headings have no full stop, so skip them
            clauses.append({"id": f"{name} {start[1]}", "text": body})
    return clauses


# 3. Turn text into vectors
@st.cache_resource
def load_model():
    return TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")


@st.cache_data
def embed(texts):
    return np.array(list(load_model().embed(texts)))


# 4. Keyword search
STOP_WORDS = set("a about an and are as at be by can do does for from how in is it many must of on or say "
                 "should that the their to was we what when which who with".split())


def words(text):
    found = re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())      # keeps F-12 and 6.13 whole
    return [w.rstrip("s") if len(w) > 3 else w for w in found if w not in STOP_WORDS]


def ranks(scores):
    order = (-scores).argsort(kind="stable")
    result = np.empty(len(scores))
    result[order] = np.arange(1, len(scores) + 1)      # the best score gets rank 1
    return result


# 5. Hybrid search: join the two rankings
def search(query, clauses, vectors, mode):
    meaning = vectors @ embed([query])[0]
    keyword = BM25Okapi([words(c["id"] + " " + c["text"]) for c in clauses]).get_scores(words(query))
    if mode == "Meaning":
        return meaning
    if mode == "Keywords":
        return keyword
    return 1 / (60 + ranks(meaning)) + np.where(keyword > 0, 1 / (60 + ranks(keyword)), 0)


# 6. The screen
st.title("SOP checker for ICH guidelines")
st.caption("Learning project. A score shows similar meaning. It does not show compliance.")

guideline_file = st.file_uploader("Guideline (PDF or text)", type=["pdf", "txt"])
sop_file = st.file_uploader("SOP (PDF or text)", type=["pdf", "txt"])

guideline = split_clauses(read_file(guideline_file) if guideline_file else SAMPLE_GUIDELINE, "ICH")
sop = split_clauses(read_file(sop_file) if sop_file else SAMPLE_SOP, "SOP")

if not guideline or not sop:
    st.error("No numbered clauses such as 2.1 were found in one of the files.")
    st.stop()

guideline_vectors = embed([c["text"] for c in guideline])
sop_vectors = embed([c["text"] for c in sop])

st.header("Closest SOP clause for each requirement")
scores = guideline_vectors @ sop_vectors.T      # one row per requirement, one column per SOP clause
best = scores.argmax(axis=1)
st.table([
    {
        "Score": f"{scores[i, best[i]]:.2f}",
        "Requirement": f'{rule["id"]}: {rule["text"]}',
        "Closest SOP clause": f'{sop[best[i]]["id"]}: {sop[best[i]]["text"]}',
    }
    for i, rule in enumerate(guideline)
])

st.header("Ask a question")
query = st.text_input("Your question", "How long do we keep batch records?")
mode = st.radio("Search by", ["Hybrid", "Meaning", "Keywords"], horizontal=True)
if query:
    everything = guideline + sop
    results = search(query, everything, np.vstack([guideline_vectors, sop_vectors]), mode)
    for i in (-results).argsort(kind="stable")[:3]:
        if results[i] > 0:
            st.write(f'**{everything[i]["id"]}**: {everything[i]["text"]}')
