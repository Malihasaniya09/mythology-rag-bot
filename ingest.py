import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader, UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

def run_indexing():
    print("Loading documents from ./data...")
    pdf_loader = DirectoryLoader('./data', glob="./*.pdf", loader_cls=PyPDFLoader)
    txt_loader = DirectoryLoader('./data', glob="./*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    docx_loader = DirectoryLoader('./data', glob="./*.docx", loader_cls=UnstructuredWordDocumentLoader)
    docs = pdf_loader.load() + txt_loader.load() + docx_loader.load()

    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(docs)

    print(f"Creating embeddings for {len(chunks)} chunks locally...")
    # Using local HuggingFace embeddings (free, runs on CPU)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # Batched Embedding
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Persist
    vector_store.save_local("mythology_db")
    print("Vector database saved to 'mythology_db'")

if __name__ == "__main__":
    run_indexing()