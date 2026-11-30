import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import UUID

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from .models import DocumentInput, Question, ResearchResponse
from .research import ResearchAssistant, SourceConflict

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    default = Path(__file__).resolve().parents[1] / "data"
    app.state.assistant = ResearchAssistant(Path(os.getenv("RESEARCH_DATA_DIR", str(default))))
    yield


app = FastAPI(title="AI research assistant", lifespan=lifespan)


@app.get("/api/documents")
def documents():
    return app.state.assistant.sources()


@app.post("/api/documents")
def add_document(document: DocumentInput):
    try:
        return app.state.assistant.ingest(document)
    except SourceConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except Exception as exc:
        log.exception("Indexing failed")
        raise HTTPException(503, "Indexing failed. Check Ollama and the embedding model.") from exc


@app.get("/api/sessions/{session_id}")
def conversation(session_id: UUID):
    return app.state.assistant.history.read(str(session_id))


@app.post("/api/research/ask", response_model=ResearchResponse)
def ask(request: Question):
    try:
        return app.state.assistant.structured(request)
    except Exception as exc:
        log.exception("Structured generation failed")
        raise HTTPException(503, "Unable to generate a structured answer. Check server logs.") from exc


@app.post("/api/research/compare")
def compare(request: Question):
    """Compare the same standalone question under both retrieval strategies."""
    results = {}
    try:
        for name, advanced in [("basic", False), ("multi_query", True)]:
            docs = app.state.assistant.retrieve(request.question, advanced)
            results[name] = [
                {"rank": rank, "source": doc.metadata.get("source"),
                 "preview": doc.page_content[:200], "characters": len(doc.page_content)}
                for rank, doc in enumerate(docs, start=1)
            ]
    except Exception as exc:
        log.exception("Retriever comparison failed")
        raise HTTPException(503, "Retrieval failed. Check server logs.") from exc
    return results


@app.post("/api/research/stream")
def stream(request: Question):
    def events():
        try:
            for name, payload in app.state.assistant.events(request):
                yield f"event: {name}\ndata: {json.dumps(payload)}\n\n"
        except Exception:
            log.exception("Research stream failed")
            yield 'event: error\ndata: {"text":"Request failed. Check Ollama and server logs."}\n\n'
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
