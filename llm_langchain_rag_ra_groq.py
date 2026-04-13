"""
RAG Research Assistant - Query research publications using LLM
"""

import chromadb
import os
import sys
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_groq import ChatGroq
from langchain.prompts import PromptTemplate

from config import RAGConfig, load_config

# Load configuration and environment
CONFIG: RAGConfig = load_config()

# Initialize ChromaDB
client = chromadb.PersistentClient(path=str(CONFIG.db_dir))
collection = client.get_or_create_collection(
    name=CONFIG.collection_name,
    metadata={"hnsw:space": CONFIG.vector_space}
)

# GPU setup
device = "cuda" if torch.cuda.is_available() else "cpu"

embeddings = HuggingFaceEmbeddings(
    model_name=CONFIG.embedding_model,
    model_kwargs={"device": device} if device == "cuda" else {}
)

def load_research_publications(documents_path):
    """Load research publications from directory (supports .txt and .pdf)"""
    publications = []
    
    if not os.path.exists(documents_path):
        print(f"ERROR: Directory does not exist: {documents_path}")
        return publications
    
    all_files = os.listdir(documents_path)
    txt_files = [f for f in all_files if f.lower().endswith(".txt")]
    pdf_files = [f for f in all_files if f.lower().endswith(".pdf")]
    
    # Load text files
    for file in txt_files:
        file_path = os.path.join(documents_path, file)
        try:
            loader = TextLoader(file_path)
            loaded_docs = loader.load()
            for doc in loaded_docs:
                publications.append({
                    "content": doc.page_content,
                    "title": os.path.splitext(file)[0]
                })
            print(f"✓ Loaded: {file}")
        except Exception as e:
            print(f"✗ Error loading {file}: {str(e)}")
    
    # Load PDF files
    for file in pdf_files:
        file_path = os.path.join(documents_path, file)
        try:
            loader = PyPDFLoader(file_path)
            loaded_docs = loader.load()
            full_content = "\n\n".join([doc.page_content for doc in loaded_docs])
            publications.append({
                "content": full_content,
                "title": os.path.splitext(file)[0]
            })
            print(f"✓ Loaded: {file} ({len(loaded_docs)} pages)")
        except Exception as e:
            print(f"✗ Error loading {file}: {str(e)}")
    
    print(f"\nTotal documents loaded: {len(publications)}")
    return publications

def chunk_research_paper(paper_content, title):
    """Chunk a research paper into smaller chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG.chunk_size,
        chunk_overlap=CONFIG.chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = text_splitter.split_text(paper_content)
    return [
        {
            "content": chunk,
            "title": title,
            "chunk_id": f"{title}_{i}"
        }
        for i, chunk in enumerate(chunks)
    ]

def embed_documents(documents: list[str]) -> list[list[float]]:
    """Embed documents using HuggingFaceEmbeddings"""
    return embeddings.embed_documents(documents)

def insert_publications(collection: chromadb.Collection, publications: list[dict]):
    """Insert publications into the collection"""
    if not publications:
        print("No publications supplied; skipping insert.")
        return
    next_id = collection.count()
    
    for publication in publications:
        chunked_data = chunk_research_paper(publication["content"], publication["title"])
        if not chunked_data:
            continue
        chunk_contents = [chunk["content"] for chunk in chunked_data]
        chunk_embeddings = embed_documents(chunk_contents)
        
        num_chunks = len(chunked_data)
        ids = [f"document_{next_id + i}" for i in range(num_chunks)]
        metadatas = [
            {"title": chunk["title"], "chunk_id": chunk["chunk_id"]}
            for chunk in chunked_data
        ]
        
        collection.add(
            embeddings=chunk_embeddings,
            ids=ids,
            documents=chunk_contents,
            metadatas=metadatas
        )
        next_id += num_chunks
    
    print(f"✓ Inserted {len(publications)} publications into collection")

def search_research_db(query, collection, embeddings, top_k):
    """Search the research database for relevant publications"""
    query_vector = embeddings.embed_query(query)
    
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    if not results.get("documents") or not results["documents"][0]:
        return []
    
    return [
        {
            "content": doc,
            "title": results["metadatas"][0][i]["title"],
            "similarity": 1 - results["distances"][0][i],
        }
        for i, doc in enumerate(results["documents"][0])
    ]

def format_prompt(context: str, question: str) -> str:
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""You are a research assistant answering strictly from the provided context.
If the context does not contain the answer, say you do not have enough information.

Research Context:
{context}

Researcher's Question: {question}

Answer with citations to the source titles."""
    )
    return prompt_template.format(context=context, question=question)

def answer_research_question(query, collection, embeddings, llm, config: RAGConfig):
    """Answer a research question using the research database"""
    relevant_chunks = search_research_db(query, collection, embeddings, top_k=config.top_k_context)
    
    if not relevant_chunks:
        return "No relevant documents were found to answer this question.", []
    
    context = "\n\n".join([
        f"From {chunk['title']}:\n{chunk['content']}"
        for chunk in relevant_chunks
    ])
    
    prompt = format_prompt(context=context, question=query)
    response = llm.invoke(prompt)
    
    return response.content, relevant_chunks

def validate_query(query: str, config: RAGConfig) -> str:
    """Guardrail: basic validation for user queries"""
    if not query or len(query.strip()) < config.min_query_chars:
        raise ValueError("Query is too short; please provide a more specific question.")
    trimmed = query.strip()
    if len(trimmed) > config.max_query_chars:
        trimmed = trimmed[:config.max_query_chars]
    return trimmed

if __name__ == "__main__":
    documents_path = CONFIG.data_dir
    
    print(f"\nDocuments path: {documents_path}")
    print(f"Collection contains: {collection.count()} chunks\n")
    
    # Load publications if collection is empty
    if collection.count() == 0:
        if documents_path.exists():
            publications = load_research_publications(str(documents_path))
            if publications:
                insert_publications(collection, publications)
            else:
                print(f"No documents found in {documents_path}")
                sys.exit(0)
        else:
            print(f"Documents path does not exist: {documents_path}")
            sys.exit(0)
    
    # Initialize Groq LLM
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("✗ GROQ_API_KEY is missing. Please set it in your .env file.")
        sys.exit(1)
    
    try:
        llm = ChatGroq(
            groq_api_key=groq_api_key,
            model=CONFIG.groq_model,
            temperature=CONFIG.temperature
        )
        print(f"✓ LLM initialized: {CONFIG.groq_model}\n")
    except Exception as e:
        print(f"✗ Error initializing LLM: {str(e)}")
        sys.exit(1)
    
    # Query
    default_query = "What are the topics of machine behavior in the field of Information Systems?"
    try:
        query = validate_query(default_query, CONFIG)
    except ValueError as err:
        print(f"✗ Invalid query: {err}")
        sys.exit(1)
    
    print(f"Query: {query}\n")
    
    answer, sources = answer_research_question(query, collection, embeddings, llm, CONFIG)
    
    print("="*80)
    print("ANSWER:")
    print("="*80)
    print(answer)
    print("\n" + "="*80)
    print("SOURCES:")
    print("="*80)
    for i, source in enumerate(sources, 1):
        print(f"\n[{i}] {source['title']} (similarity: {source['similarity']:.4f})")
        print(f"    {source['content'][:200]}...")
