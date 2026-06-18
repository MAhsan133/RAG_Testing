"""
rag/loader.py

Reads a PDF and splits it into overlapping text chunks.

Why chunks?
  - LLMs have a context limit — you can't send the whole PDF
  - Smaller chunks = more precise retrieval
  - Overlap = no information lost at chunk boundaries
"""

import io
import pypdf


def load_pdf(file, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Extract text from a PDF and split into overlapping chunks.

    Args:
        file       : uploaded file object (from Streamlit or open())
        chunk_size : number of characters per chunk
        overlap    : characters shared between consecutive chunks

    Returns:
        List of text chunks
    """
    # Read PDF bytes
    reader = pypdf.PdfReader(io.BytesIO(file.read()))

    # Extract all text from every page
    full_text = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            full_text += text + "\n"

    # Split into overlapping chunks
    chunks = []
    start = 0
    while start < len(full_text):
        end = start + chunk_size
        chunk = full_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap  # move forward with overlap

    return chunks
