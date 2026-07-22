"""
AGENT 5: LESSONS LEARNED & FAILURE INTELLIGENCE ENGINE
Looks ACROSS all equipment and documents (not just one item, like Agent 3
does) to find systemic patterns that no single review would catch. Also
proactively warns when a new situation matches a known failure pattern.

Run:
  python lessons.py patterns
  python lessons.py check "planning night shift maintenance on Boiler-1"
"""

import sys
import os
import re
import json
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")

# Same pattern vocabulary as Agent 3, but here we look for patterns that
# span MULTIPLE DIFFERENT pieces of equipment - that's what makes it a
# systemic, organization-wide lesson rather than a single-asset issue.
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
        import pickle
        vector_index = pickle.load(f)
    return entities, extracted, vector_index


def split_into_incidents(text):
    parts = re.split(r"(?=Entry \d+ - )", text)
    incidents = [p.strip() for p in parts if p.strip()]
    return incidents if incidents else [text]


# =====================================================================
# PART 1: ORG-WIDE PATTERN DETECTION (the "invisible to individual review" part)
# =====================================================================

def find_systemic_patterns(entities, extracted):
    print("\nScanning ALL equipment and ALL documents for systemic patterns...\n")

    # Collect every incident, tagged with which equipment it belongs to
    all_incidents = []
    for doc in extracted:
        if "Log" not in doc["doc_type"]:
            continue
        doc_equipment = entities.get(doc["doc_id"], {}).get("entities", {}).get("equipment", [])
        for incident in split_into_incidents(doc["text"]):
            all_incidents.append({
                "doc_id": doc["doc_id"],
                "filename": doc["filename"],
                "equipment": doc_equipment,
                "text": incident,
            })

    print(f"Reviewed {len(all_incidents)} incidents across "
          f"{len(set(i['doc_id'] for i in all_incidents))} documents.\n")

    # For each risk pattern, track which DISTINCT equipment items it touched
    pattern_to_equipment = defaultdict(set)
    pattern_to_incidents = defaultdict(list)

    for inc in all_incidents:
        text_lower = inc["text"].lower()
        for pattern in RISK_PATTERNS:
            if pattern in text_lower:
                for eq in inc["equipment"]:
                    pattern_to_equipment[pattern].add(eq)
                pattern_to_incidents[pattern].append(inc)

    # A SYSTEMIC pattern = appears across 2+ DIFFERENT equipment items,
    # not just repeated on the same one (that's Agent 3's job)
    systemic = {p: eqs for p, eqs in pattern_to_equipment.items() if len(eqs) >= 2}

    if not systemic:
        print("No cross-equipment systemic patterns found yet - all recurring "
              "issues so far are isolated to single equipment items.")
        return

    print("=" * 70)
    print("SYSTEMIC PATTERNS FOUND (span multiple different equipment)")
    print("=" * 70)
    for pattern, equipment_set in systemic.items():
        incidents = pattern_to_incidents[pattern]
        print(f"\n⚠ PATTERN: '{pattern}'")
        print(f"  Affects {len(equipment_set)} different equipment items: "
              f"{', '.join(sorted(equipment_set))}")
        print(f"  Found in {len(incidents)} separate incidents across "
              f"{len(set(i['doc_id'] for i in incidents))} documents:")
        for inc in incidents:
            snippet = inc["text"][:120].replace("\n", " ")
            print(f"    - [{inc['filename']}] {snippet}...")
        print(f"\n  LESSON: This isn't an isolated equipment problem - it's an "
              f"organizational/process pattern ('{pattern}') repeating across "
              f"different assets. A single-equipment review would miss this. "
              f"Recommend addressing the ROOT process, not just the affected "
              f"equipment.")

    print("\n" + "=" * 70)


# =====================================================================
# PART 2: PROACTIVE WARNING (check a new situation against known patterns)
# =====================================================================

def check_situation(description, vector_index, top_k=3):
    print(f"\nCHECKING SITUATION: {description}\n")
    print("Comparing against all known past incidents and lessons...\n")

    vectorizer = vector_index["vectorizer"]
    matrix = vector_index["matrix"]
    chunks = vector_index["chunks"]

    q_vec = vectorizer.transform([description])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top_indices = scores.argsort()[::-1][:top_k]

    results = [(chunks[i], scores[i]) for i in top_indices if scores[i] > 0.05]

    if not results:
        print("No matching past incidents found - no specific warning to raise.")
        return

    print("⚠ WARNING: This situation resembles past recorded incidents:\n")
    print("-" * 70)
    for chunk, score in results:
        print(f"\n[{chunk['filename']}] (similarity: {round(float(score), 3)})")
        print(f"{chunk['text'][:250].replace(chr(10), ' ')}...")
        print("-" * 70)

    print(f"\nRECOMMENDATION: Before proceeding, review the lesson(s) above - "
          f"similar conditions have led to documented issues previously.")


# =====================================================================
# RUN
# =====================================================================

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python lessons.py patterns")
        print('  python lessons.py check "description of a planned situation"')
        return

    mode = sys.argv[1].lower()
    entities, extracted, vector_index = load_data()

    if mode == "patterns":
        find_systemic_patterns(entities, extracted)
    elif mode == "check":
        if len(sys.argv) < 3:
            print('Usage: python lessons.py check "description"')
            return
        description = " ".join(sys.argv[2:])
        check_situation(description, vector_index)
    else:
        print(f"Unknown mode '{mode}'. Use 'patterns' or 'check'.")


if __name__ == "__main__":
    main()
