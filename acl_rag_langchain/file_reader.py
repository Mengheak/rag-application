from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


def read_pdf_text(pdf_path: str | Path):
    """Read and return the text content of a PDF file"""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"File {pdf_path} does not exist")

    reader = PdfReader(str(path))
    text_parts = [
        page.extract_text() or "" for page in reader.pages
    ]
    return "\n".join(text_parts)

def read_multi_pdfs(pdf_paths: list[str | Path]) -> list[Document]:
    """Read multiple PDFs and returns a list of langchain Documents"""
    docs: list[Document] = []
    for pdf_path in pdf_paths:
        path = Path(pdf_path)
        text = read_pdf_text(path)
        docs.append(Document(page_content=text, metadata={"source": str(path)}))
    return docs

DOCS_PATH=[
    "./pdfs/climate_change.pdf",
    "./pdfs/global_warming.pdf"
]

if __name__ == "__main__":
    for read_doc in read_multi_pdfs(DOCS_PATH):
        print(read_doc.page_content)
