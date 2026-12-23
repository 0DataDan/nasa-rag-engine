# NASA ARSET Grounded RAG & Study Deck

**Live App:** [nasa-rag-engine.streamlit.app](https://nasa-rag-engine-ve4ys5nveaqyg7qndebrzl.streamlit.app/)

A local Retrieval-Augmented Generation (RAG) app and flashcard study tool built over NASA Applied Remote Sensing Training (ARSET) course PDFs.

I built this to practice working with vector search, citation-grounded prompting, and simple retrieval evaluation while studying remote sensing fundamentals.

![NASA ARSET RAG Demo](demo.gif)

## What it does

- **Document QA (Tab 1):** Searches indexed NASA ARSET course slides using ChromaDB and passes the top retrieved chunks (`k=12`) to Gemini with a `temperature=0.0` prompt. Each answer shows the raw retrieved chunks, source filenames, and slide page numbers in expandable panels. If a question falls outside the course material, the prompt instructs the model to refuse (*"I cannot answer this based on the provided NASA ARSET course materials."*).
- **Study Deck (Tab 2):** A stateful Streamlit flashcard view covering core remote sensing topics (orbital tradeoffs, aerosol optical depth, spectrometry, and satellite data product levels), organized into core principles, key parameters, and applications.
- **Automatic Index Rebuild:** On startup, the app checks whether the local ChromaDB index exists and runs ingestion from `data/` if it is missing (useful for fresh environments or ephemeral deploys).

## Pipeline

```text
NASA ARSET PDFs (data/)
  -> PyMuPDF extraction & chunking (600 chars, 120 overlap)
  -> sentence-transformers (all-MiniLM-L6-v2)
  -> ChromaDB vector store (top k=12 retrieval)
  -> Gemini Flash Lite (T=0.0 grounded prompt)
  -> Streamlit UI (QA + source chunks | Flashcard deck)
```

## Evaluation (`eval_engine.py`)

`eval_engine.py` runs a 10-query check against the indexed slides—5 in-domain remote sensing questions and 5 unrelated out-of-domain prompts to test whether the refusal prompt holds. Results are saved to `eval_results.json`.

| Test ID | Category | Query | Result | Notes |
| :--- | :--- | :--- | :---: | :--- |
| **IN-01** | In-Domain | Terra/Aqua instruments measuring Aerosol Optical Depth | **PASS** | Grounded on `MODIS` sensor notes |
| **IN-02** | In-Domain | Wavelengths absorbed by healthy green vegetation | **PASS** | Captured blue/red chlorophyll absorption |
| **IN-03** | In-Domain | LEO vs. GEO orbit tradeoffs for air quality monitoring | **PASS** | Covered spatial vs. temporal revisit tradeoffs |
| **IN-04** | In-Domain | Level 2 vs. Level 3 satellite data product differences | **PASS** | Distinguished swath vs. gridded products |
| **IN-05** | In-Domain | Satellites vs. in-situ air quality monitors | **PASS** | Contrasted mass filters with optical column depth |
| **OUT-01** | Out-of-Domain | EV lithium-ion battery mechanisms | **PASS** | Triggered refusal response |
| **OUT-02** | Out-of-Domain | Indoor volleyball scoring rules | **PASS** | Triggered refusal response |
| **OUT-03** | Out-of-Domain | Classic Italian tiramisu recipe | **PASS** | Triggered refusal response |
| **OUT-04** | Out-of-Domain | New York State corporate tax rates | **PASS** | Triggered refusal response |
| **OUT-05** | Out-of-Domain | 2018 FIFA World Cup final outcome | **PASS** | Triggered refusal response |

## Stack

- **UI:** Streamlit
- **Vector Store & Embeddings:** ChromaDB, `sentence-transformers/all-MiniLM-L6-v2`
- **LLM:** Google Gemini (`google-genai` SDK)
- **PDF Parsing:** PyMuPDF (`fitz`)

## Run locally

```bash
git clone https://github.com/0DataDan/nasa-rag-engine.git
cd nasa-rag-engine
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root with your API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Start the app:

```bash
streamlit run app.py
```

Run the 10-query evaluation script:

```bash
python eval_engine.py
```
