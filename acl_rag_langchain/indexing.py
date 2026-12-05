"""This file is for embedding"""
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from acl_rag_langchain.file_reader import read_multi_pdfs

embeddings = OllamaEmbeddings(model="nomic-embed-text")

vector_store = InMemoryVectorStore(embeddings)

DOCS_PATH=[
    "./pdfs/climate_change.pdf",
    "./pdfs/global_warming.pdf"
]
docs = read_multi_pdfs(DOCS_PATH)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

chunks = text_splitter.split_documents(docs)
print(f"Split documents into {len(chunks)} chunks")

vector_store.add_documents(documents=chunks)
print(f"Indexed {len(chunks)} chunks")

