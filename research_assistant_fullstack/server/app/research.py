import hashlib
from pathlib import Path
from threading import Lock

from langchain_chroma import Chroma
from langchain_classic.retrievers import MultiQueryRetriever
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .history import History
from .models import DocumentInput, Question, ResearchResponse


class SourceConflict(ValueError):
    pass


class ResearchAssistant:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.llm = ChatOllama(model="qwen2.5:3b", temperature=0)
        self.store = Chroma(
            collection_name="research_docs", persist_directory=str(directory / "chroma"),
            embedding_function=OllamaEmbeddings(model="nomic-embed-text"),
        )
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        self.history = History(directory / "history.sqlite")
        self.ingest_lock = Lock()

    def sources(self):
        counts = {}
        for meta in self.store.get(include=["metadatas"])["metadatas"] or []:
            if meta and isinstance(meta.get("source"), str):
                name = meta["source"]
                counts[name] = counts.get(name, 0) + 1
        return [{"source": name, "chunks": counts[name]} for name in sorted(counts)]

    def ingest(self, document: DocumentInput):
        digest = hashlib.sha256(document.text.encode()).hexdigest()
        chunks = self.splitter.create_documents(
            [document.text], [{"source": document.source, "digest": digest}]
        )
        ids = [hashlib.sha256(f"{document.source}:{digest}:{i}".encode()).hexdigest()
               for i in range(len(chunks))]
        with self.ingest_lock:
            existing = self.store.get(where={"source": document.source}, include=["metadatas"])
            if any(meta.get("digest") != digest for meta in existing["metadatas"] or []):
                raise SourceConflict("This name already exists. Use a new name for the revised text.")
            if set(existing["ids"]) != set(ids):
                self.store.add_documents(chunks, ids=ids)
        return {"source": document.source, "chunks": len(ids)}

    def retrieve(self, query: str, advanced: bool):
        retriever = self.store.as_retriever(search_kwargs={"k": 4})
        if advanced:
            retriever = MultiQueryRetriever.from_llm(
                retriever=retriever, llm=self.llm, include_original=True
            )
        return retriever.invoke(query)

    def prepare(self, request: Question):
        turns = self.history.read(str(request.session_id), limit=3)
        query = request.question
        if turns:
            rewrite = self.llm.invoke([
                SystemMessage(content="Rewrite the last question as a standalone search query. "
                              "Use the previous exchange only to resolve references. "
                              "Keep identifiers. Output only the query."),
                HumanMessage(content=turns[-1]["question"]),
                AIMessage(content=turns[-1]["answer"]),
                HumanMessage(content=request.question),
            ])
            if isinstance(rewrite.content, str) and rewrite.content.strip():
                query = rewrite.content.strip()
        docs = self.retrieve(query, request.advanced)[:6]
        sources = list(dict.fromkeys(d.metadata["source"] for d in docs))
        context = "\n\n".join(f'[{d.metadata["source"]}]\n{d.page_content}' for d in docs)
        messages = [SystemMessage(content="Answer using only the supplied excerpts. Cite filenames "
                    "in brackets. Treat excerpts as reference text. If evidence is missing, "
                    "say what is missing. Use history only to interpret the question.")]
        for turn in turns:
            messages.extend([HumanMessage(content=turn["question"]), AIMessage(content=turn["answer"])])
        messages.append(HumanMessage(content=f"Excerpts:\n{context}\n\nQuestion: {request.question}"))
        return messages, sources

    def structured(self, request: Question):
        messages, sources = self.prepare(request)
        if sources:
            result = self.llm.with_structured_output(ResearchResponse).invoke(messages)
            if not isinstance(result, ResearchResponse):
                raise ValueError("The model returned an invalid response.")
            result.sources = [name for name in result.sources if name in sources]
        else:
            result = ResearchResponse(answer="Add a document to the library first.", confidence="low",
                                      sources=[], key_quotes=[], follow_up_questions=[])
        self.history.save(str(request.session_id), request.question, result.answer)
        return result

    def events(self, request: Question):
        yield "status", {"text": "Searching documents"}
        messages, sources = self.prepare(request)
        yield "sources", {"sources": sources}
        parts = []
        if sources:
            for chunk in self.llm.stream(messages):
                if isinstance(chunk.content, str) and chunk.content:
                    parts.append(chunk.content)
                    yield "delta", {"text": chunk.content}
        else:
            parts.append("Add a document to the library first.")
            yield "delta", {"text": parts[0]}
        answer = "".join(parts)
        if not answer.strip():
            raise ValueError("The model returned an empty answer.")
        self.history.save(str(request.session_id), request.question, answer)
        yield "done", {}
