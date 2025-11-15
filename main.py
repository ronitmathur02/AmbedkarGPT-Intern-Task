"""
AmbedkarGPT-Intern-Task - main.py

Simple command-line Q&A prototype using:
- LangChain for orchestration
- ChromaDB as local vector store
- HuggingFaceEmbeddings (sentence-transformers/all-MiniLM-L6-v2)
- Ollama (Mistral 7B) as the LLM

Usage:
1. Make sure Ollama is installed and Mistral 7B is pulled locally (see README).
2. Install Python deps: pip install -r requirements.txt
3. Put speech.txt in same folder.
4. Run: python main.py
"""

import os
import sys
import argparse

from langchain.document_loaders import TextLoader
from langchain.text_splitters import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

def build_vectorstore(speech_path: str, persist_directory: str = "chroma_db", chunk_size: int = 500, chunk_overlap: int = 50):
    """
    1. Loads speech.txt
    2. Splits into chunks
    3. Generates embeddings using HuggingFaceEmbeddings
    4. Stores them into a local Chroma vectorstore (persist_directory)
    """
    # 1. Load text
    print(f"[INFO] Loading text from: {speech_path}")
    loader = TextLoader(speech_path, encoding="utf-8")
    docs = loader.load()

    # 2. Split text into chunks
    print(f"[INFO] Splitting text into chunks (chunk_size={chunk_size}, chunk_overlap={chunk_overlap})")
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        keep_separator=False
    )
    split_docs = splitter.split_documents(docs)
    print(f"[INFO] Created {len(split_docs)} chunks")

    # 3. Create embeddings (local, no API keys)
    print("[INFO] Initializing HuggingFace embeddings (all-MiniLM-L6-v2). This will download model if needed.")
    hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # 4. Persist to Chroma
    print(f"[INFO] Persisting embeddings to Chroma at '{persist_directory}' (this may create files locally)")
    vectordb = Chroma.from_documents(
        documents=split_docs,
        embedding=hf_embeddings,
        persist_directory=persist_directory,
        collection_name="ambedkar_speech"
    )
    vectordb.persist()
    print("[INFO] Vector store built and persisted.")
    return vectordb

def load_vectorstore(persist_directory: str = "chroma_db"):
    "Load an existing Chroma vectorstore from disk."
    if not os.path.exists(persist_directory):
        raise FileNotFoundError(f"Chroma persist directory '{persist_directory}' not found.")
    print(f"[INFO] Loading Chroma vector store from '{persist_directory}'")
    hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=persist_directory, embedding_function=hf_embeddings, collection_name="ambedkar_speech")
    return vectordb

def build_retrieval_qa(vectordb, top_k: int = 4, llm_model_name: str = "mistral"):
    """
    Create a RetrievalQA chain using Ollama (Mistral 7B) + Chroma retriever.
    Note: Ensure Ollama is installed and Mistral model is available locally.
    """
    print(f"[INFO] Creating retriever (top_k={top_k})")
    retriever = vectordb.as_retriever(search_kwargs={"k": top_k})

    # Initialize Ollama LLM wrapper.
    # If you need to set a custom base_url (e.g., remote Ollama server), pass base_url="http://localhost:11434"
    print(f"[INFO] Initializing Ollama LLM (model='{llm_model_name}') - ensure Ollama + mistral are installed locally")
    llm = Ollama(model=llm_model_name)

    # Build RetrievalQA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",     # "stuff" is simplest for small contexts
        retriever=retriever,
        return_source_documents=False
    )
    return qa_chain

def interactive_loop(qa_chain):
    print("\n=== AmbedkarGPT — Simple Q&A ===")
    print("Type your question and press Enter. Type 'exit' or 'quit' to stop.\n")
    try:
        while True:
            query = input("Q: ").strip()
            if not query:
                continue
            if query.lower() in {"exit", "quit"}:
                print("Exiting. Goodbye!")
                break
            print("[INFO] Retrieving answer...")
            try:
                answer = qa_chain.run(query)
                print("\nA:", answer.strip(), "\n")
            except Exception as e:
                print(f"[ERROR] Failed to get answer: {e}")
    except KeyboardInterrupt:
        print("\nInterrupted. Goodbye!")
        sys.exit(0)

def main():
    parser = argparse.ArgumentParser(description="AmbedkarGPT - simple LangChain + Chroma + Ollama Q&A")
    parser.add_argument("--build", action="store_true", help="(Re)build the vector store from speech.txt")
    parser.add_argument("--speech", type=str, default="speech.txt", help="Path to speech.txt file")
    parser.add_argument("--persist_dir", type=str, default="chroma_db", help="Chroma persist directory")
    parser.add_argument("--top_k", type=int, default=4, help="Number of chunks to retrieve")
    parser.add_argument("--model", type=str, default="mistral", help="Ollama model name to use (e.g., 'mistral')")
    args = parser.parse_args()

    # Check speech file exists when building
    if args.build:
        if not os.path.exists(args.speech):
            print(f"[ERROR] speech file not found at: {args.speech}")
            sys.exit(1)
        vectordb = build_vectorstore(speech_path=args.speech, persist_directory=args.persist_dir)
    else:
        vectordb = load_vectorstore(persist_directory=args.persist_dir)

    qa_chain = build_retrieval_qa(vectordb, top_k=args.top_k, llm_model_name=args.model)
    interactive_loop(qa_chain)

if __name__ == "__main__":
    main()
