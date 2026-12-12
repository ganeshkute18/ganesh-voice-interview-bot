import io
import re

import pdfplumber
from docx import Document


def extract_resume_text(file_bytes, filename):
    """Extract and normalize text from a PDF or DOCX resume."""
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == "pdf":
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            raw = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif suffix == "docx":
        document = Document(io.BytesIO(file_bytes))
        raw = "\n".join(paragraph.text for paragraph in document.paragraphs)
    else:
        raise ValueError("Unsupported file type")
    return re.sub(r"\s+", " ", raw).strip()
