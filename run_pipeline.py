"""
INDUSTRIAL KNOWLEDGE INTELLIGENCE - FULL PIPELINE
Run this ONE file to build the entire Agent 1 (Ingestion & Knowledge Graph).

What it does, in order:
  1. Reads every document in /documents (PDFs, scanned image, spreadsheet)
  2. Extracts text (with OCR for the scanned image)
  3. Splits text into small overlapping chunks
  4. Builds a searchable vector index (TF-IDF, no API key needed)
  5. Extracts entities (equipment tags, dates, document references)
  6. Builds a knowledge graph linking documents through shared entities
  7. Saves everything to /output so query.py can use it

Run:  python run_pipeline.py
"""

import os
import re
import csv
import json
import pickle
import pdfplumber
import pytesseract
from PIL import Image
import openpyxl
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

# --- WINDOWS FIX: point directly to the Tesseract install location ---
# If you installed Tesseract somewhere else, update this path to match.
_WINDOWS_TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if os.name == "nt" and os.path.exists(_WINDOWS_TESSERACT_PATH):
    pytesseract.pytesseract.tesseract_cmd = _WINDOWS_TESSERACT_PATH

BASE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE, "documents")
OUT_DIR = os.path.join(BASE, "output")
os.makedirs(OUT_DIR, exist_ok=True)


# =====================================================================
# STEP 2: TEXT EXTRACTION
# =====================================================================

def extract_pdf_text(filepath):
    text = ""
    with pdfplumber.open(filepath) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"
    return text.strip()


def extract_image_text(filepath):
    return pytesseract.image_to_string(Image.open(filepath)).strip()


def extract_excel_text(filepath):
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb.active
    rows = list(ws.iter_rows(values_only=True))
    headers = rows[0]
    lines = []
    for row in rows[1:]:
        parts = [f"{headers[i]}: {row[i]}" for i in range(len(headers)) if row[i] is not None]
        lines.append("Equipment record - " + ", ".join(parts) + ".")
    return "\n".join(lines)


def run_extraction():
    print("STEP 2: Extracting text from all documents...")
    with open(os.path.join(DOCS_DIR, "document_index.csv"), newline="") as f:
        docs = list(csv.DictReader(f))

    extracted = []
    for doc in docs:
        filepath = os.path.join(DOCS_DIR, doc["folder_path"], doc["filename"])
        fmt = doc["format"]
        if fmt == "pdf":
            text = extract_pdf_text(filepath)
        elif fmt == "png":
            text = extract_image_text(filepath)
        elif fmt == "xlsx":
            text = extract_excel_text(filepath)
        else:
            continue
        extracted.append({
            "doc_id": doc["doc_id"],
            "filename": doc["filename"],
            "doc_type": doc["doc_type"],
            "equipment_tags": doc["equipment_tags"],
            "text": text,
        })
        print(f"  [OK] {doc['doc_id']} - {doc['filename']} ({len(text)} chars)")

    with open(os.path.join(OUT_DIR, "extracted_text.json"), "w") as f:
        json.dump(extracted, f, indent=2)
    print(f"  Done. {len(extracted)} documents extracted.\n")
    return extracted


# =====================================================================
# STEP 3: CHUNKING
# =====================================================================

def chunk_text(text, chunk_size=400, overlap=80):
    """Split text into overlapping word chunks so context isn't cut mid-thought."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks if chunks else [text]


def run_chunking(extracted):
    print("STEP 3: Splitting documents into chunks...")
    all_chunks = []
    chunk_id = 0
    for doc in extracted:
        pieces = chunk_text(doc["text"])
        for i, piece in enumerate(pieces):
            all_chunks.append({
                "chunk_id": chunk_id,
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "doc_type": doc["doc_type"],
                "chunk_index": i,
                "text": piece,
            })
            chunk_id += 1
    with open(os.path.join(OUT_DIR, "chunks.json"), "w") as f:
        json.dump(all_chunks, f, indent=2)
    print(f"  Done. {len(all_chunks)} chunks created from {len(extracted)} documents.\n")
    return all_chunks


# =====================================================================
# STEP 4: VECTOR INDEX (TF-IDF - works fully offline, no API key needed)
# =====================================================================

def run_embedding(chunks):
    print("STEP 4: Building searchable vector index (TF-IDF)...")
    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    matrix = vectorizer.fit_transform(texts)

    with open(os.path.join(OUT_DIR, "vector_index.pkl"), "wb") as f:
        pickle.dump({"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks}, f)
    print(f"  Done. Index built over {len(chunks)} chunks.\n")


# =====================================================================
# STEP 5: ENTITY EXTRACTION (pattern-based, no API key needed)
# =====================================================================

EQUIPMENT_PATTERN = re.compile(r"\b(Pump|Compressor|Boiler|Conveyor)-\d+\b")
DATE_PATTERN = re.compile(r"\b\d{1,2}\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}\b")
PERSON_PATTERN = re.compile(r"\b([A-Z]\.\s?[A-Z][a-z]+)\b")
DOC_REF_PATTERN = re.compile(r"\b(SOP|PSS|IR|ML|HWP|CSE)-[A-Z0-9-]+\b")


def run_entity_extraction(extracted):
    print("STEP 5: Extracting entities (equipment, dates, people, references)...")
    doc_entities = {}
    for doc in extracted:
        text = doc["text"]
        entities = {
            "equipment": sorted(set(EQUIPMENT_PATTERN.findall(text))) if False else sorted(set(EQUIPMENT_PATTERN.findall(text))),
            "dates": sorted(set(DATE_PATTERN.findall(text))),
            "people": sorted(set(PERSON_PATTERN.findall(text))),
            "doc_references": sorted(set(DOC_REF_PATTERN.findall(text))),
        }
        # re.findall with groups returns partial matches for EQUIPMENT_PATTERN; redo cleanly
        entities["equipment"] = sorted(set(re.findall(r"(?:Pump|Compressor|Boiler|Conveyor)-\d+", text)))
        entities["doc_references"] = sorted(set(re.findall(r"(?:SOP|PSS|IR|ML|HWP|CSE)-[A-Z0-9-]+", text)))
        doc_entities[doc["doc_id"]] = {
            "filename": doc["filename"],
            "doc_type": doc["doc_type"],
            "entities": entities,
        }
        print(f"  [OK] {doc['doc_id']}: {len(entities['equipment'])} equipment, "
              f"{len(entities['dates'])} dates, {len(entities['people'])} people mentioned")

    with open(os.path.join(OUT_DIR, "entities.json"), "w") as f:
        json.dump(doc_entities, f, indent=2)
    print(f"  Done.\n")
    return doc_entities


# =====================================================================
# STEP 6: KNOWLEDGE GRAPH
# =====================================================================

def run_knowledge_graph(doc_entities):
    print("STEP 6: Building knowledge graph...")
    G = nx.Graph()

    for doc_id, info in doc_entities.items():
        G.add_node(doc_id, node_type="document", label=info["filename"], doc_type=info["doc_type"])
        for eq in info["entities"]["equipment"]:
            G.add_node(eq, node_type="equipment", label=eq)
            G.add_edge(doc_id, eq, relation="mentions")
        for person in info["entities"]["people"]:
            G.add_node(person, node_type="person", label=person)
            G.add_edge(doc_id, person, relation="mentions")
        for ref in info["entities"]["doc_references"]:
            if ref != doc_id:
                G.add_node(ref, node_type="reference", label=ref)
                G.add_edge(doc_id, ref, relation="references")

    with open(os.path.join(OUT_DIR, "knowledge_graph.pkl"), "wb") as f:
        pickle.dump(G, f)

    # Human-readable summary: which documents connect through shared equipment
    equipment_nodes = [n for n, d in G.nodes(data=True) if d.get("node_type") == "equipment"]
    summary = {}
    for eq in equipment_nodes:
        connected_docs = [n for n in G.neighbors(eq) if G.nodes[n].get("node_type") == "document"]
        summary[eq] = connected_docs

    with open(os.path.join(OUT_DIR, "graph_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  Done. Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    for eq, docs in summary.items():
        print(f"    {eq} connects: {', '.join(docs)}")
    print()


# =====================================================================
# RUN EVERYTHING
# =====================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("BUILDING INDUSTRIAL KNOWLEDGE INTELLIGENCE - AGENT 1 PIPELINE")
    print("=" * 70 + "\n")

    extracted = run_extraction()
    chunks = run_chunking(extracted)
    run_embedding(chunks)
    doc_entities = run_entity_extraction(extracted)
    run_knowledge_graph(doc_entities)

    print("=" * 70)
    print("AGENT 1 COMPLETE. All outputs saved in /output")
    print("Now run:  python query.py \"your question here\"")
    print("=" * 70)
