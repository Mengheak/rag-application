import uuid

from deepagents.backends import StateBackend
from langchain_core.tools import tool

from acl_rag_langchain.indexing import vector_store

backend = StateBackend()


@tool(parse_docstring=True)
def search_documents(query: str) -> str:
    """Search documents for information relevant to the query.

    Args:
        query: The question or terms to search for.
    """

    retrieved_docs = vector_store.similarity_search(query, k=4)
    batch_id = uuid.uuid4().hex[:8]
    uploads: list[tuple[str, bytes]] = []

    saved_paths: list[str] = []
    for idx, chunk in enumerate(retrieved_docs, start=1):
        path = f"/retrieved/{batch_id}/chunk_{idx}.md"
        content = (
            f"# Source: {chunk.metadata.get('source', 'unknown')}\n\n"
            f"{chunk.page_content}"
        )
        uploads.append((path, content.encode('utf-8')))
        saved_paths.append(path)
    backend.upload_files(uploads)
    return (
        f"saved{len(saved_paths)} documentation chunks \n"
        + "\n".join(saved_paths)
    )