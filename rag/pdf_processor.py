from io import BytesIO
from pypdf import PdfReader


# ==========================================
# PDF PROCESSING CONFIGURATION
# ==========================================

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_PDF_PAGES = 100


# ==========================================
# EXTRACT TEXT FROM PDF
# ==========================================

def extract_pdf_text(pdf_bytes: bytes) -> list:
    """
    Extract text page by page from an uploaded PDF.

    Returns:
        List of dictionaries containing page number and text.
    """

    try:
        reader = PdfReader(BytesIO(pdf_bytes))

        if reader.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")

        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"PDFs are limited to {MAX_PDF_PAGES} pages.")

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""
            text = " ".join(text.split())

            if text:
                pages.append({
                    "page": page_number,
                    "text": text
                })

        if not pages:
            raise ValueError(
                "No readable text found in this PDF. "
                "It may contain scanned images instead of selectable text."
            )

        return pages

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            f"Unable to process PDF: {str(error)}"
        ) from error


# ==========================================
# SPLIT TEXT INTO SMALLER CHUNKS
# ==========================================

def split_text_into_chunks(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP
) -> list:
    """
    Split text into overlapping chunks.

    Overlap helps preserve context between chunks.
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + chunk_size, len(text))

        # Prefer splitting at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


# ==========================================
# PROCESS COMPLETE PDF
# ==========================================

def process_pdf(pdf_bytes: bytes, filename: str) -> list:
    """
    Extract PDF text and create chunks.

    Returns:
        [
            {
                "text": "...",
                "page": 1,
                "source": "example.pdf"
            }
        ]
    """

    if not filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are allowed.")

    pages = extract_pdf_text(pdf_bytes)

    processed_chunks = []

    for page_data in pages:

        page_number = page_data["page"]
        page_text = page_data["text"]

        chunks = split_text_into_chunks(page_text)

        for chunk in chunks:

            processed_chunks.append({
                "text": chunk,
                "page": page_number,
                "source": filename
            })

    if not processed_chunks:
        raise ValueError("Unable to generate text chunks from this PDF.")

    return processed_chunks
