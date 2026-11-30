from datetime import datetime
from typing import Dict, List, Optional, cast

from langchain_chroma import Chroma
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.chat_history import InMemoryChatMessageHistory, BaseChatMessageHistory
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from research_assistant_app.research_response_model import ResearchResponse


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

    def _build_retriever(self,  use_advanced: bool = False):
        """Build a basic similarity retriever."""

        # Base: simple similarity search
        base_retriever = self.vectorstore.as_retriever(
            search_type="similarity", search_kwargs={"k": 4}
        )

        if not use_advanced:
            return base_retriever

        multi_retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever,
            llm=self.llm
        )

        return multi_retriever

    def _format_docs_for_context(self, docs) -> str:
        """Format retrieved documents into a string for the prompt"""

        if not docs:
            return "No relevant documents found"

        formatted_docs = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "unknown")
            formatted_docs.append(f"[{i}: {source}]\n{doc.page_content}")
        return "\n\n".join(formatted_docs)

    def _get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        """Get or create session history."""
        if session_id not in self.session_store:
            self.session_store[session_id] = InMemoryChatMessageHistory()
        return self.session_store[session_id]

    def ask_structured(self, question: str, session_id: str="default", use_advanced: bool = True,) -> ResearchResponse:

        """Ask a question and get a structured response."""
        structured_llm = self.llm.with_structured_output(ResearchResponse)

        # Get memory
        history = self._get_session_history(session_id)

        # Retrieve
        retriever = self._build_retriever(use_advanced=use_advanced)
        docs = retriever.invoke(question)
        context = self._format_docs_for_context(docs)
        sources = list(set(d.metadata.get("source", "Unknown") for d in docs))

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an AI Research Assistant. Analyze the provided documents 
    and return a structured response.

    Rules:
    1. ONLY use information from the provided context
    2. If the context doesn't have the answer, say so in the answer field
    3. Set confidence: "high" if directly stated, "medium" if inferred, "low" if partial
    4. Include the source filenames you actually used
    5. Extract key quotes word-for-word from the context
    6. Suggest 2-3 follow-up questions the user might want to ask

    Use conversation history to understand follow-up questions.""",
                ),
                MessagesPlaceholder(variable_name="history"),
                (
                    "human",
                    """Context documents:

    {context}

    Available sources: {sources}

    Question: {question}""",
                ),
            ]
        )

        chain = prompt | structured_llm
        response: ResearchResponse = cast(ResearchResponse, chain.invoke(
            {
                "context": context,
                "question": question,
                "sources": ", ".join(sources),
                "history": (
                    history.messages[-10:]
                    if hasattr(history, "messages")
                    else history[-10:]
                ),
            }
        ))

        history.add_message(HumanMessage(content=question))
        history.add_message(AIMessage(content=response.answer))

        return response
    def ask(self, question: str, session_id: str = "default", use_advanced: bool = True) -> str:
        """Ask a question about research document"""

        history = self._get_session_history(session_id)

        # Step 1: Retrieve relevant chunks
        retriever = self._build_retriever()
        docs = retriever.invoke(question)

        # Step 2: Format into context
        context = self._format_docs_for_context(docs)

        # Step 3: Build the prompt
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """You are an AI Research Assistant. Answer questions
    based ONLY on the provided context documents.

    Rules:
    1. Only use information from the context below
    2. If the context doesn't have the answer, say so
    3. Cite which sources you used (e.g. "According to Source 1...")
    4. Rate your confidence: high, medium, or low""",
                ),
                MessagesPlaceholder(variable_name="history"),

                ("human", """Context documents:

    {context}

    Question: {question}

    Provide a clear answer with source citations.""",)
            ]
        )

        # Step 4: Chain them up
        chain = prompt | self.llm | StrOutputParser()

        response = chain.invoke(
            {"context": context, "question": question, "history": history.messages[-10:]}
        )

        # Save this Q&A to the history
        history.add_message(HumanMessage(content=question))
        history.add_message(AIMessage(content=response))

        return response

    def clear_session(self, session_id: str):
        if session_id in self.session_store:
            self.session_store[session_id].clear()
            print(f"Cleared session: {session_id}")
    def get_session_messages(self, session_id: str):
        """Get conversation history as readable dicts."""
        if session_id not in self.session_store:
            return []
        return [
            {
                "role": "human" if isinstance(m, HumanMessage) else "assistant",
                "content": m.content,
            }
            for m in self.session_store[session_id].messages
        ]

    def print_research_response(question: str, response: ResearchResponse):
        """Pretty print a structured research response."""

        print(f"\nQ: {question}")
        print(f"\n  Answer: {response.answer}")
        print(f"\n  Confidence: {response.confidence}")
        print(f"  Sources: {', '.join(response.sources)}")

        if response.key_quotes:
            print(f"\n  Key Quotes:")
            for q in response.key_quotes:
                print(f'    - "{q}"')

        print(f"\n  Follow-up Questions:")
        for fq in response.follow_up_questions:
            print(f"    - {fq}")
