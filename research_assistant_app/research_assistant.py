from typing import Dict

from langchain_chroma import Chroma
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter



class AIResearchAssistant:
    """AI Research Assistant with document ingestion and retrieval."""

    def __init__(
            self,
            persist_dir: str = "./research_db",
            chunk_size: int = 1000,
            chunk_overlap: int = 200,
    ):
        self.persist_dir = persist_dir
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.llm = ChatOllama(model="qwen2.5:3b", temperature=0)

        # Splitter chunking the docs
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        # Vector-store - stores, searches embeddings
        self.vectorstore = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings,
            collection_name="research_docs"
        )

        self.session_store: Dict[str, InMemoryChatMessageHistory] = {}

        print(f"Research Assistant initialized")
        print(f"  Vector store: {persist_dir}")
        print(f"  Documents indexed: {self.vectorstore._collection.count()}")


