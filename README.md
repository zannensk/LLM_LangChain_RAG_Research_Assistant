# Domain-Specific RAG Research Assistant (Groq + LangChain)

Retrieve and answer research questions over your own PDFs/texts using ChromaDB, HuggingFace embeddings, and Groq-hosted LLMs. The project includes chunking, vector storage, retrieval, prompt templating, and a light evaluation harness.

## Features
- Ingest PDF/TXT papers, chunk with overlap, and persist vectors in Chroma.
- HuggingFace embeddings with GPU auto-detect; Groq LLM for generation.
- Guardrails: query length checks and graceful fallback when no context is found.
- Centralized config (`config.py`) and environment-driven overrides.
- Simple retrieval evaluation harness (Recall@K).

## Architecture (high level)
1. Data ingestion (TXT/PDF) → cleaning/normalization inside loaders.
2. Chunking (configurable size/overlap) → embeddings with `all-MiniLM-L6-v2`.
3. Vector store (Chroma persistent client) with cosine similarity.
4. Retrieval (top_k) → context assembly → prompt with citation request.
5. Groq LLM generation → formatted answer + sources.

## Setup
```bash
git clone <repo-url>
cd LLM_LangChain_RAG_RA
python -m venv .venv && .\.venv\Scripts\activate  # On Windows
pip install -r requirements.txt
copy .env_example .env  # then add your keys
```

### Required environment variables
- `GROQ_API_KEY` (required)
- Optional overrides: `GROQ_MODEL`, `CHROMA_COLLECTION`, `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K_RETRIEVAL`, `TOP_K_CONTEXT`, `TEMPERATURE`, `MAX_QUERY_CHARS`, `MIN_QUERY_CHARS`.

## Quickstart
1. Place your research PDFs/TXTs in `data/`.
2. Run:
   ```bash
   python llm_langchain_rag_ra_groq.py
   ```
   On first run, documents are loaded, chunked, embedded, and stored in `research_db/`. Subsequent runs reuse the persisted collection.

## Safety and guardrails
- Query validation (length bounds) and truncation for overly long inputs.
- If retrieval returns no documents, the assistant responds that it lacks enough information.
- Prompts instruct the model to answer only from context and to admit when information is missing.
- Keep credentials in `.env`; `.gitignore` prevents accidental commits of secrets and local DBs.

## Evaluation (retrieval)
Use the light harness to measure Recall@K on a small set of queries with expected source titles.
```bash
python eval_retrieval.py --k 5 --queries eval/sample_eval.jsonl
```
`eval/sample_eval.jsonl` is a starter; update with your own queries and expected titles.

## Troubleshooting
- Missing vectors? Ensure `data/` has files and rerun; Chroma persists in `research_db/`.
- GPU not used? Confirm `torch.cuda.is_available()`; otherwise embeddings run on CPU.
- GROQ errors: verify `GROQ_API_KEY` and model name.

