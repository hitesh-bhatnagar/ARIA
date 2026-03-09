# retrieval/vector_store.py

"""
WHAT: ChromaDB vector store wrapper
WHY: Stores document chunk embeddings and enables semantic search
HOW: We embed each chunk using a sentence-transformer model,
     store in ChromaDB, then query by embedding similarity at runtime
"""

import chromadb
from chromadb.config import Settings
from langchain_community.vectorstores import Chroma          # same
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_core.documents import Document
from typing import List


def get_embedding_model():
    """
    Load the embedding model.
    
    We use 'all-MiniLM-L6-v2' — a small, fast model that runs
    entirely on CPU. It converts text → 384-dimensional vectors.
    
    WHY this model? It's only 80MB, runs on your Intel Iris Xe,
    and scores well on semantic similarity benchmarks.
    """
    print("Loading embedding model (first run downloads ~80MB)...")
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},  # Your Intel Iris Xe → use CPU
        encode_kwargs={"normalize_embeddings": True}
        # Normalize = make all vectors length 1.0
        # This makes cosine similarity = dot product (faster)
    )
    return embeddings


def create_vector_store(chunks: List[Document], 
                        persist_dir: str = "./chroma_db") -> Chroma:
    """
    Embed all chunks and store them in ChromaDB.
    
    This is the expensive operation — embedding 1000 chunks
    might take 1-2 minutes. But you only do it ONCE per document.
    After that, search is instant.
    """
    embeddings = get_embedding_model()
    
    print(f"Embedding {len(chunks)} chunks and storing in ChromaDB...")
    print("This may take a few minutes for large documents...")
    
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir
        # persist_directory = save to disk so it survives restarts
    )
    
    print(f"Vector store created at {persist_dir}")
    return vector_store


def load_vector_store(persist_dir: str = "./chroma_db") -> Chroma:
    """
    Load an existing vector store from disk.
    Use this after the first run — no re-embedding needed.
    """
    embeddings = get_embedding_model()
    
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    
    print(f"Loaded existing vector store from {persist_dir}")
    return vector_store


def search_documents(vector_store: Chroma, 
                     query: str, 
                     top_k: int = 5) -> List[Document]:
    """
    Find the top_k most relevant chunks for a query.
    
    Internally this:
    1. Embeds your query text → vector
    2. Computes cosine similarity with all stored vectors
    3. Returns the top_k closest matches
    """
    print(f"\nSearching for: '{query}'")
    
    results = vector_store.similarity_search_with_score(query, k=top_k)
    
    # results = list of (Document, score) tuples
    # score is cosine distance (lower = more similar, opposite of what you'd expect)
    
    print(f"\nTop {top_k} results:")
    for i, (doc, score) in enumerate(results):
        print(f"\n[{i+1}] Similarity score: {1 - score:.3f}")  # Convert to similarity
        print(f"Source: {doc.metadata.get('source', 'unknown')}")
        print(f"Preview: {doc.page_content[:150]}...")
    
    return [doc for doc, _ in results]