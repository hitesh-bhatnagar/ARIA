# main.py

"""
ARIA Phase 1 - Entry point
Run this to test your full RAG pipeline
"""

import os
from ingestion.doc_loader import load_documents, chunk_documents
from retrieval.vector_store import create_vector_store, load_vector_store, search_documents
from retrieval.rag_chain import build_rag_chain, query_rag


def ingest_documents(source_path: str):
    """Ingest documents into the vector store."""
    print("\n🔵 Starting document ingestion...")
    
    # Load → Chunk → Embed → Store
    documents = load_documents(source_path)
    chunks = chunk_documents(documents)
    vector_store = create_vector_store(chunks)
    
    print("\n✅ Ingestion complete!")
    return vector_store


def run_aria(question: str):
    """Ask ARIA a question (assumes documents already ingested)."""
    
    # Check if vector store exists
    if not os.path.exists("./chroma_db"):
        print("❌ No documents ingested yet. Run ingest_documents() first.")
        return
    
    print("\n🟣 Loading ARIA...")
    vector_store = load_vector_store()
    chain = build_rag_chain(vector_store)
    
    result = query_rag(chain, question)
    return result


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Ingest:  python main.py ingest <path_to_file_or_folder>")
        print("  Ask:     python main.py ask 'your question here'")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "ingest" and len(sys.argv) == 3:
        ingest_documents(sys.argv[2])
        
    elif command == "ask" and len(sys.argv) == 3:
        run_aria(sys.argv[2])
        
    else:
        print("Invalid command. Use 'ingest' or 'ask'")