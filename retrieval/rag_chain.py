# retrieval/rag_chain.py

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from typing import List


def format_docs(docs: List[Document]) -> str:
    """
    Joins retrieved chunks into a single context string.
    This gets inserted into the prompt as {context}.
    """
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vector_store: Chroma, model_name: str = "qwen2.5-coder:7b"):
    """
    Builds the RAG chain using LCEL (LangChain Expression Language).
    
    The pipe | operator connects components like assembly line:
    Input → Retriever → Prompt → LLM → Output Parser → Final Answer
    """

    # 1. Local LLM via Ollama
    llm = ChatOllama(
        model=model_name,
        temperature=0.1,
    )

    # 2. Retriever — fetches top 5 relevant chunks
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    # 3. Prompt template
    prompt = PromptTemplate.from_template("""You are ARIA, an intelligent research assistant.
Use ONLY the following context to answer the question.
If the answer is not in the context, say "I don't have enough information in my knowledge base to answer this."

Context:
{context}

Question: {question}

Answer (be specific and cite which part of the context supports your answer):""")

    # 4. Build the chain using LCEL pipe syntax
    # RunnablePassthrough() just passes the question through unchanged
    rag_chain = (
        {
            "context": retriever | format_docs,  # question → retrieve docs → format as string
            "question": RunnablePassthrough()     # question passes through as-is
        }
        | prompt       # both get inserted into the prompt template
        | llm          # prompt goes to the LLM
        | StrOutputParser()  # extracts plain text from LLM response object
    )

    return rag_chain, retriever  # return retriever too so we can show sources


def query_rag(chain_tuple, question: str) -> dict:
    """
    Ask ARIA a question. Returns answer + source documents.
    """
    rag_chain, retriever = chain_tuple

    print(f"\n{'='*50}")
    print(f"Question: {question}")
    print(f"{'='*50}")

    # Get the answer
    answer = rag_chain.invoke(question)

    # Separately fetch source docs to show the user
    source_docs = retriever.invoke(question)

    print(f"\nAnswer:\n{answer}")
    print(f"\nSources used:")
    for i, doc in enumerate(source_docs):
        print(f"  [{i+1}] {doc.metadata.get('source', 'unknown')}")
        print(f"       {doc.page_content[:120]}...")

    return {"result": answer, "source_documents": source_docs}