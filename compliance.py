"""
AGENT 4: QUALITY & REGULATORY COMPLIANCE INTELLIGENCE
Compares a regulation document against a procedure (SOP) document and
flags whether each requirement is actually covered - like an automated
auditor. Reuses everything Agent 1 already built.

Run:
  python compliance.py check PSS-104-Confined-Space.pdf SOP-CSE-001.pdf
  python compliance.py check PSS-211-Rotating-Equipment.pdf SOP-PMP-003.pdf

  (or just run with no arguments to auto-check every regulation against
   every procedure that shares equipment/scope)
"""

import sys
import os
import re
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")

COVERAGE_THRESHOLD = 0.12  # below this similarity score = flagged as a gap


def load_extracted():
    with open(os.path.join(OUT_DIR, "extracted_text.json")) as f:
        return json.load(f)


def find_doc(extracted, filename):
    for doc in extracted:
        if doc["filename"].lower() == filename.lower():
            return doc
    return None


def split_requirements(regulation_text):
    """
    Split a regulation document into individual numbered requirements,
    e.g. 'Requirement 4.2 - Concurrent Hazardous Work'.
    """
    parts = re.split(r"(?=Requirement \d+\.\d+\s*-\s*)", regulation_text)
    requirements = []
    for p in parts:
        p = p.strip()
        if p.startswith("Requirement"):
            # Separate the heading from the requirement body text
            match = re.match(r"(Requirement \d+\.\d+\s*-\s*[^\n]+)\n(.*)", p, re.DOTALL)
            if match:
                requirements.append({"title": match.group(1), "text": match.group(2).strip()})
            else:
                requirements.append({"title": p[:60], "text": p})
    return requirements


def split_procedure_sections(procedure_text):
    """Split a procedure/SOP into its numbered sections for comparison."""
    parts = re.split(r"(?=\d+\.\s+[A-Z])", procedure_text)
    return [p.strip() for p in parts if p.strip()]


def check_compliance(regulation_doc, procedure_doc):
    requirements = split_requirements(regulation_doc["text"])
    procedure_sections = split_procedure_sections(procedure_doc["text"])

    if not requirements:
        print(f"No 'Requirement X.X - ...' entries found in {regulation_doc['filename']}.")
        return

    # Build a shared vector space across the requirement texts and procedure sections
    all_texts = [r["text"] for r in requirements] + procedure_sections
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(all_texts)

    req_vectors = matrix[:len(requirements)]
    proc_vectors = matrix[len(requirements):]

    print(f"\nCOMPLIANCE CHECK")
    print(f"Regulation: {regulation_doc['filename']}")
    print(f"Procedure:  {procedure_doc['filename']}")
    print("=" * 70)

    covered_count = 0
    for i, req in enumerate(requirements):
        sims = cosine_similarity(req_vectors[i], proc_vectors).flatten()
        best_idx = sims.argmax()
        best_score = sims[best_idx]
        best_section = procedure_sections[best_idx]

        is_covered = best_score >= COVERAGE_THRESHOLD
        status = "✓ COVERED" if is_covered else "✗ GAP"
        if is_covered:
            covered_count += 1

        print(f"\n{req['title']}")
        print(f"  Status: {status}  (match confidence: {round(float(best_score), 3)})")
        if is_covered:
            evidence = best_section[:180].replace("\n", " ")
            print(f"  Evidence: \"{evidence}...\"")
        else:
            print(f"  GAP: No section in {procedure_doc['filename']} clearly addresses this "
                  f"requirement. Closest match was:")
            print(f"     \"{best_section[:150].replace(chr(10), ' ')}...\" "
                  f"(score {round(float(best_score), 3)}, below threshold)")
            print(f"  CORRECTIVE ACTION: Add a section to {procedure_doc['filename']} "
                  f"addressing: {req['title'].split('-', 1)[-1].strip()}")

    print("\n" + "=" * 70)
    print(f"SUMMARY: {covered_count}/{len(requirements)} requirements covered "
          f"({round(100 * covered_count / len(requirements))}% compliance)")
    print("=" * 70)


def auto_pair_and_check(extracted):
    """If no specific files given, auto-pair known regulation/SOP files."""
    pairs = [
        ("PSS-104-Confined-Space.pdf", "SOP-CSE-001.pdf"),
        ("PSS-211-Rotating-Equipment.pdf", "SOP-PMP-003.pdf"),
    ]
    for reg_name, proc_name in pairs:
        reg_doc = find_doc(extracted, reg_name)
        proc_doc = find_doc(extracted, proc_name)
        if reg_doc and proc_doc:
            check_compliance(reg_doc, proc_doc)
        else:
            print(f"Skipping pair ({reg_name}, {proc_name}) - file not found.")


def main():
    extracted = load_extracted()

    if len(sys.argv) >= 4 and sys.argv[1].lower() == "check":
        reg_name = sys.argv[2]
        proc_name = sys.argv[3]
        reg_doc = find_doc(extracted, reg_name)
        proc_doc = find_doc(extracted, proc_name)
        if not reg_doc:
            print(f"Regulation file '{reg_name}' not found.")
            return
        if not proc_doc:
            print(f"Procedure file '{proc_name}' not found.")
            return
        check_compliance(reg_doc, proc_doc)
    else:
        print("No specific files given - running default compliance checks:\n")
        auto_pair_and_check(extracted)


if __name__ == "__main__":
    main()
