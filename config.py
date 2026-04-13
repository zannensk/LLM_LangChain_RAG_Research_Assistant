"""
Centralized configuration for the RAG Research Assistant.
"""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent


@dataclass
class RAGConfig:
    data_dir: Path
    db_dir: Path
    collection_name: str
    embedding_model: str
    vector_space: str
    chunk_size: int
    chunk_overlap: int
    top_k_retrieval: int
    top_k_context: int
    groq_model: str
    temperature: float
    max_query_chars: int
    min_query_chars: int


def load_config() -> RAGConfig:
    # Load environment variables from .env file
    load_dotenv()

    data_dir = BASE_DIR / "data"
    db_dir = BASE_DIR / "research_db"

    return RAGConfig(
        data_dir=data_dir,
        db_dir=db_dir,
        collection_name=os.getenv("CHROMA_COLLECTION", "ml_publications"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        vector_space=os.getenv("VECTOR_SPACE", "cosine"),
        chunk_size=int(os.getenv("CHUNK_SIZE", 1000)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 200)),
        top_k_retrieval=int(os.getenv("TOP_K_RETRIEVAL", 5)),
        top_k_context=int(os.getenv("TOP_K_CONTEXT", 3)),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        temperature=float(os.getenv("TEMPERATURE", 0.7)),
        max_query_chars=int(os.getenv("MAX_QUERY_CHARS", 500)),
        min_query_chars=int(os.getenv("MIN_QUERY_CHARS", 4)),
    )

