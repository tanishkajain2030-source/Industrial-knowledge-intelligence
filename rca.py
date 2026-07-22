"""
AGENT 3: MAINTENANCE INTELLIGENCE & RCA AGENT
Reuses everything Agent 1 already built (output/*.json, output/*.pkl) -
no re-processing of documents needed.

Two things this does:
  1. PREDICT: Look at an equipment's history and flag recurring patterns
     that suggest elevated risk (e.g. "this equipment has had 2 similar
     issues, both during the same condition").
  2. DIAGNOSE (Root Cause Analysis): Given a new problem description,
     search past incidents for the SAME equipment and rank likely causes
     based on how similar they are to what happened before.

Run:
  python rca.py predict "Pump-4"
  python rca.py diagnose "Pump-4 vibration trip during welding nearby"
"""

import sys
import os
import json
import pickle
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")

# Recurring-condition phrases worth flagging when they repeat for the
# same equipment across multiple separate incidents.
RISK_PATTERNS = [
    "night shift", "changeover", "hot work", "welding", "confined space",
    "vibration", "loose bolt", "foundation bolt", "seal", "bearing",
    "overload", "temperature", "cooling fan", "instrument air",
]


def load_data():
    with open(os.path.join(OUT_DIR, "entities.json")) as f:
        entities = json.load(f)
    with open(os.path.join(OUT_DIR, "extracted_text.json")) as f:
        extracted = json.load(f)
    with open(os.path.join(OUT_DIR, "vector_index.pkl"), "rb") as f:
        vector_index = pickle.load(f)
    return entities, extracted, vector_index


def get_docs_for_equipment(equipment, entities):
    """Find every document that mentions this piece of equipment."""
    matching_docs = []
    for doc_id, info in entities.items():
        if equipment in info["entities"]["equipment"]:
            matching_docs.append(doc_id)
    return matching_docs


def split_into_incidents(text):
    """
    Split a maintenance log's raw text into individual dated entries.
    Looks for the 'Entry N - DATE' pattern used in your maintenance logs.
    Falls back to treating the whole text as one entry if no pattern found.
    """
    import re
    parts = re.split(r"(?=Entry \d+ - )", text)
    incidents = [p.strip() for p in parts if p.strip()]
    return incidents if incidents else [text]


# =====================================================================
# PART 1: PREDICT (find recurring risk patterns for a piece of equipment)
# =====================================================================

def predict_risk(equipment, entities, extracted):
    print(f"\nAnalyzing history for: {equipment}\n")

    doc_ids = get_docs_for_equipment(equipment, entities)
    if not doc_ids:
        print(f"No documents found mentioning '{equipment}'. Check the spelling "
              f"(e.g. 'Pump-4', 'Boiler-1', 'Compressor-2').")
        return

    print(f"Found {len(doc_ids)} document(s) mentioning {equipment}: "
          f"{', '.join(doc_ids)}\n")

    # Pull all individual incident entries across all docs for this equipment
    all_incidents = []
    for doc in extracted:
        if doc["doc_id"] in doc_ids and "Log" in doc["doc_type"]:
            for incident in split_into_incidents(doc["text"]):
                all_incidents.append({"doc_id": doc["doc_id"], "text": incident})

    if not all_incidents:
        print("No maintenance log entries found for this equipment (may only "
              "appear in SOPs/regulations, not incident logs).")
        return

    print(f"Found {len(all_incidents)} logged incident(s) for {equipment}.\n")

    # Count how often each risk pattern appears across SEPARATE incidents
    pattern_hits = {p: [] for p in RISK_PATTERNS}
    for inc in all_incidents:
        text_lower = inc["text"].lower()
        for pattern in RISK_PATTERNS:
            if pattern in text_lower:
                pattern_hits[pattern].append(inc["doc_id"])

    # Flag patterns that repeat across 2+ separate incidents
    recurring = {p: docs for p, docs in pattern_hits.items() if len(docs) >= 2}

    if recurring:
        print("RISK FLAGS — recurring conditions found across multiple incidents:")
        for pattern, docs in recurring.items():
            print(f"  ⚠ '{pattern}' appeared in {len(docs)} separate incidents "
                  f"({', '.join(docs)})")
        print(f"\nRECOMMENDATION: {equipment} shows a repeating pattern. "
              f"Consider adding a specific preventive check for the flagged "
              f"condition(s) above to the maintenance schedule.")
    else:
        single_hits = {p: docs for p, docs in pattern_hits.items() if len(docs) == 1}
        print("No recurring risk pattern found (each issue type appears only "
              "once so far). Individual conditions noted:")
        for pattern, docs in single_hits.items():
            print(f"  - '{pattern}' noted once ({docs[0]})")
        print(f"\nRECOMMENDATION: Continue standard monitoring for {equipment}. "
              f"No elevated risk pattern detected yet.")


# =====================================================================
# PART 2: DIAGNOSE (root cause analysis for a new problem description)
# =====================================================================

def diagnose(description, vector_index, top_k=3):
    print(f"\nDIAGNOSING: {description}\n")
    print("Searching past incidents for similar patterns...\n")

    vectorizer = vector_index["vectorizer"]
    matrix = vector_index["matrix"]
    chunks = vector_index["chunks"]

    q_vec = vectorizer.transform([description])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_indices = scores.argsort()[::-1][:top_k]

    results = [(chunks[i], scores[i]) for i in top_indices if scores[i] > 0]

    if not results:
        print("No similar past incidents found in the documents.")
        return

    print(f"Found {len(results)} similar past record(s), ranked by likelihood:\n")
    print("-" * 70)
    for rank, (chunk, score) in enumerate(results, 1):
        print(f"\nLIKELY CAUSE #{rank}  (similarity: {round(float(score), 3)})")
        print(f"Based on: {chunk['filename']} ({chunk['doc_type']})")
        print(f"\n{chunk['text'][:400]}{'...' if len(chunk['text']) > 400 else ''}")
        print("\n" + "-" * 70)

    print(f"\nSUGGESTED NEXT STEP: Investigate '{results[0][0]['filename']}' "
          f"first — it's the closest match to a past incident.")


# =====================================================================
# RUN
# =====================================================================

def main():
    if len(sys.argv) < 3:
        print("Usage:")
        print('  python rca.py predict "Pump-4"')
        print('  python rca.py diagnose "description of the problem"')
        return

    mode = sys.argv[1].lower()
    argument = " ".join(sys.argv[2:])

    entities, extracted, vector_index = load_data()

    if mode == "predict":
        predict_risk(argument, entities, extracted)
    elif mode == "diagnose":
        diagnose(argument, vector_index)
    else:
        print(f"Unknown mode '{mode}'. Use 'predict' or 'diagnose'.")


if __name__ == "__main__":
    main()
