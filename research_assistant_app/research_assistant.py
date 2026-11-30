from datetime import datetime
from typing import Dict, List, Optional

from langchain_chroma import Chroma
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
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

    def add_documents(self, documents: List[Document], source_name: Optional[str] = None) -> int:
        """Add documents to the database."""

        # Tag with source name
        if source_name:
            for doc in documents:
                doc.metadata["source"] = source_name

        # Split into chunks
        chunks = self.splitter.split_documents(documents)

        # Timestamp each chunk
        for chunk in chunks:
            chunk.metadata["indexed_at"] = datetime.now().isoformat()

        # Store them

        self.vectorstore.add_documents(chunks)
        print(f"Added {len(chunks)} chunks from {len(documents)} documents")
        return len(chunks)

    def add_text(self, text: str, source: str, metadata: dict = None) -> int:
        """Add a single text string as a document."""
        doc = Document(
            page_content=text, metadata={"source": source, **(metadata or {})}
        )
        return self.add_documents([doc])

    def add_texts(self, texts: List[str], source: str) -> int:
        """Add multiple text strings from the same source."""
        docs = [Document(page_content=t, metadata={"source": source}) for t in texts]
        return self.add_documents(docs)

    def get_document_count(self) -> int:
        """Get total number of indexed chunks."""
        return self.vectorstore._collection.count()

    def list_sources(self) -> List[str]:
        """List all unique sources in the database."""
        results = self.vectorstore._collection.get()
        sources: set[str] = set()
        for metadata in results.get("metadatas", []):
            if metadata is None:
                continue

            source = metadata.get("source")
            if isinstance(source, str):
                sources.add(source)
        return sorted(list(sources))

    def _build_retriever(self):
        """Build a basic similarity retriever."""

        return self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}, # Retrieve only 4 relevant documents
            )
    def _format_docs_for_context(self, docs) -> str:
        """Format retrieved documents into a string for the prompt"""

        if not docs:
            return "No relevant documents found"

        formatted_docs = []
        for i, doc in enumerate(docs,1):
            source = doc.metadata.get("source", "unknown")
            formatted_docs.append(f"[{i}: {source}]\n{doc.page_content}")
        return "\n\n".join(formatted_docs)
