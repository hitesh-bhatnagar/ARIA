from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters  import RecursiveCharacterTextSplitter
"""
RecursiveCharacterTextSplitter  => It tries to split on para breaks first, then sentences, then words. 
                                   Always preferring natural boundaries over cutting mid-sentence.
"""

from langchain_core.documents import Document
from typing import List
import os

    # A langhcain doc is python object with 2 parts :
    #     - page_content: the actual text
    #     - metadata : info like filename, page no.    

def load_documents(source_path: str) -> List[Document]:
    documents = []
    
    if os.path.isfile(source_path):
        if source_path.endswith(".pdf"):
            print(f"Loadiung PDF: {source_path}")
            loader = PyPDFLoader(source_path)
            documents = loader.load()
            
        elif source_path.endswith(".txt"):
            print(f"Loading TEXT FILE : {source_path}")
            loader = TextLoader(source_path, encoding ="utf-8")
            documents = loader.load()
            
    elif os.path.isdir(source_path):
        print(f"Loading directory: {source_path}")
        loader = DirectoryLoader(source_path, glob= "**/*.text", loader_cls = TextLoader)
        documents = loader.load()
        
    print(f"Loaded {len(documents)} raw document(s)")
    return documents
    
def chunk_documents(documents: List[Document], 
                    chunk_size: int = 512, 
                    chunk_overlap: int = 64) -> List[Document]:
    """
    Split documents into overlapping chunks.
    
    chunk_size=512: Each chunk is ~512 characters
    chunk_overlap=64: Consecutive chunks share 64 characters
    
    WHY RecursiveCharacterTextSplitter?
    It tries to split on paragraph breaks first, then sentences,
    then words — always preferring natural boundaries over
    cutting mid-sentence.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
        # Tries each separator in order — paragraph first, then line, etc.
    )

    chunks = splitter.split_documents(documents)

    print(f"Split into {len(chunks)} chunks")
    print(f"Example chunk:\n{'-'*40}\n{chunks[0].page_content[:200]}\n{'-'*40}")

    return chunks# chunk size = 512 => each chunk is 512 characters/tokens
    # chunk overlap = 64 => consecutive chunks share 64 characters