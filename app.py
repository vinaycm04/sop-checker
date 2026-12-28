import re

import networkx as nx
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


# 2. Split into numbered clauses, such as 6.13, and sections, such as 3.2.2
def split_clauses(text, name):
    glossary = list(re.finditer(r"(?im)^\s*\d+\.?\s+(?:glossary|definitions)\s*$", text))
    if glossary:
        text = text[:glossary[-1].start()]      # stop before the glossary
    starts = list(re.finditer(r"^\s*(\d{1,2}(?:\.\d{1,2}){1,2})\.?\s+(?=[A-Z])", text, re.MULTILINE))
    clauses = []
    for i, start in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        body = " ".join(text[start.end():end].split())
        body = re.sub(r"© EMEA \d+ \d+", "", body).strip()             # drop page footers
        if ". " in body + " " and "...." not in body:       # headings have no full stop, so skip them
            clauses.append({"id": f"{name} {start[1]}", "doc": name, "text": body})
    return clauses


def guideline_name(text):
    found = re.search(r"\bQ ?(\d{1,2})\b", text)      # the first "Q7", "Q9" or "Q10" in the file
    return f"Q{found[1]}" if found else "ICH"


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


# 6. Knowledge graph: link clauses that are about the same concept
CONCEPTS = {
    "Deviation": ["deviation", "departure", "discrepancy", "non-conformance"],
    "CAPA": ["capa", "corrective action", "preventive action"],
    "Change control": ["change control", "change management", "changes", "the change"],
    "Training": ["training", "trained", "taught"],
    "Record keeping": ["batch record", "batch production record", "distribution record", "archived", "retained"],
    "Complaint": ["complaint"],
    "Recall": ["recall"],
    "Supplier": ["supplier", "outsourc", "contract manufacturer", "contract acceptor"],
    "Quality risk": ["risk management", "risk assessment", "risk control", "risk review"],
    "Validation": ["validation", "validated"],
    "Cleaning": ["cleaning", "sanitization"],
    "Labelling": ["label"],
    "Quality review": ["quality review", "management review"],
    "Hygiene": ["clothing", "coverall", "gowned", "hygiene"],
}


def find_concepts(text):
    return {concept for concept, terms in CONCEPTS.items()
            if any(re.search(r"\b" + term, text.lower()) for term in terms)}


def build_graph(clauses):
    graph = nx.Graph()
    for clause in clauses:
        graph.add_node(clause["id"], doc=clause["doc"])
        for concept in find_concepts(clause["text"]):
            graph.add_edge(clause["id"], concept)
    return graph


def linked_clauses(graph, start, clauses, meaning, query):
    """From each other document, take the closest clause that shares a concept with the start clause."""
    asked = find_concepts(query) & set(graph[start["id"]]) or set(graph[start["id"]])      # prefer the question's concepts
    links = {}
    for i in (-meaning).argsort(kind="stable"):
        clause = clauses[i]
        shared = sorted(asked & set(graph[clause["id"]]))
        if shared and clause["doc"] != start["doc"] and clause["doc"] not in links:
            links[clause["doc"]] = (clause, shared)
    return list(links.values())


# 7. The screen
st.title("SOP checker for ICH guidelines")
st.caption("Learning project. A score shows similar meaning. It does not show compliance.")

guideline_files = st.file_uploader("Guidelines (PDF or text)", type=["pdf", "txt"], accept_multiple_files=True)
sop_file = st.file_uploader("SOP (PDF or text)", type=["pdf", "txt"])

guideline = []
for file in guideline_files:
    text = read_file(file)
    guideline += split_clauses(text, guideline_name(text))
if not guideline_files:
    guideline = split_clauses(SAMPLE_GUIDELINE, "Q7")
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
    vectors = np.vstack([guideline_vectors, sop_vectors])
    results = search(query, everything, vectors, mode)
    top = [everything[i] for i in (-results).argsort(kind="stable")[:3] if results[i] > 0]
    for clause in top:
        st.write(f'**{clause["id"]}**: {clause["text"]}')

    st.header("Linked by the knowledge graph")
    links = linked_clauses(build_graph(everything), top[0], everything, vectors @ embed([query])[0], query) if top else []
    if links:
        drawing = "graph { rankdir=LR; node [shape=box]; "
        for concept in sorted({concept for _, shared in links for concept in shared}):
            drawing += f'"{concept}" [shape=ellipse]; "{top[0]["id"]}" -- "{concept}"; '
        for clause, shared in links:
            for concept in shared:
                drawing += f'"{concept}" -- "{clause["id"]}"; '
        st.graphviz_chart(drawing + "}")
        for clause, shared in links:
            st.write(f'**{clause["id"]}** is linked to {top[0]["id"]} by **{", ".join(shared)}**: {clause["text"][:400]}')
    else:
        st.write("No linked clause was found in the other documents.")
