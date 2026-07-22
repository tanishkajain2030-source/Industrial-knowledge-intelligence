"""
QUERY THE KNOWLEDGE BASE (Agent 2: Expert Knowledge Copilot)
Ask a question in plain English, get back the most relevant information
from your documents, WITH citations showing exactly which document it came from.

Run:  python query.py "your question here"
"""

import sys
import pickle
import os
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE, "output")


def load_index():
    with open(os.path.join(OUT_DIR, "vector_index.pkl"), "rb") as f:
        return pickle.load(f)


def search(question, index, top_k=3):
    vectorizer = index["vectorizer"]
    matrix = index["matrix"]
    chunks = index["chunks"]

    q_vec = vectorizer.transform([question])
    scores = cosine_similarity(q_vec, matrix).flatten()

    top_indices = scores.argsort()[::-1][:top_k]
    results = []
    for idx in top_indices:
        if scores[idx] > 0:
            results.append({
                "chunk": chunks[idx],
                "score": round(float(scores[idx]), 3),
            })
    return results


def main():
    if len(sys.argv) < 2:
        print('Usage: python query.py "your question here"')
        print('Example: python query.py "Why does Pump-4 keep having issues?"')
        return

    question = " ".join(sys.argv[1:])
    print(f"\nQUESTION: {question}\n")
    print("Searching knowledge base...\n")

    index = load_index()
    results = search(question, index)

    if not results:
        print("No relevant information found in the documents.")
        return

    print(f"Found {len(results)} relevant passages:\n")
    print("-" * 70)
    for r in results:
        c = r["chunk"]
        print(f"\nSOURCE: {c['filename']} ({c['doc_type']})  |  relevance score: {r['score']}")
        print(f"\n{c['text'][:500]}{'...' if len(c['text']) > 500 else ''}")
        print("\n" + "-" * 70)

    print("\nNOTE: This is retrieval-only (no AI-generated answer). To turn these")
    print("passages into a single written answer, plug in the Claude API - send")
    print("the question + these passages to the API and ask it to answer using")
    print("ONLY this content, citing which SOURCE each part came from.")


if __name__ == "__main__":
    main()
