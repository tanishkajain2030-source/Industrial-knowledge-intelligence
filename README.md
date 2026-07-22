# Industrial Knowledge Intelligence — Agent 1 (Working Prototype)

This is a COMPLETE, TESTED, WORKING pipeline. It has already been run
successfully on the included 14 documents. You just need to run it on
your own machine.

## What's in this folder
- `documents/` — your 14 source documents (already organized)
- `run_pipeline.py` — runs the ENTIRE pipeline: extraction → chunking →
  vector index → entity extraction → knowledge graph
- `query.py` — ask questions and get answers with citations
- `requirements.txt` — the Python packages needed
- `output/` — will be created automatically when you run the pipeline

## SETUP (do this once)

You need Python 3.10+ installed, plus Tesseract OCR (for reading scanned
documents). Open a terminal in this folder and run:

### On Windows:
1. Install Tesseract OCR: download from https://github.com/UB-Mannheim/tesseract/wiki
2. Run: `pip install -r requirements.txt`

### On Mac:
1. Run: `brew install tesseract`
2. Run: `pip install -r requirements.txt`

### On Linux:
1. Run: `sudo apt install tesseract-ocr`
2. Run: `pip install -r requirements.txt`

## RUN IT (3 commands total, that's it)

```
pip install -r requirements.txt
python run_pipeline.py
python query.py "Why does Pump-4 keep having issues?"
```

That's the whole thing. After `run_pipeline.py` finishes, you'll have:
- `output/extracted_text.json` — raw text pulled from every document
- `output/chunks.json` — documents split into searchable pieces
- `output/vector_index.pkl` — searchable index (Step 4)
- `output/entities.json` — equipment, dates, people found in each document
- `output/knowledge_graph.pkl` — the actual knowledge graph
- `output/graph_summary.json` — human-readable: which documents connect
  through shared equipment (open this file, it's the easiest way to see
  the knowledge graph working)

Then use `query.py` to ask any question, as many times as you want:

```
python query.py "What happened with Boiler-1 in May?"
python query.py "What does the confined space SOP require?"
python query.py "Which documents mention Compressor-2?"
```

## What this proves for your hackathon submission
This is Agent 1 (Universal Document Ingestion & Knowledge Graph Agent)
and a basic version of Agent 2 (Expert Knowledge Copilot), fully working
end-to-end on real (synthetic) industrial documents including a scanned
image processed through OCR.

## Next steps to make it hackathon-ready
1. **Better answers**: `query.py` currently returns raw matching passages.
   To make it generate a clean written answer (like ChatGPT does), add
   your Claude API key and send the question + retrieved passages to the
   API, asking it to answer using ONLY those passages, citing sources.
2. **Web interface**: wrap `query.py`'s logic in a simple web app (Flask
   or FastAPI + a basic HTML page) so it's not just a command line tool
   for your demo.
3. **Agents 3, 4, 5**: build these as additional scripts that reuse
   `output/entities.json` and `output/knowledge_graph.pkl` — you don't
   need to redo extraction/chunking for each one.
