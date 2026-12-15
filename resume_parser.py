import io
import re
import zipfile

import pdfplumber
from docx import Document


def validate_resume_content(file_bytes, filename):
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if suffix == "pdf":
        if not file_bytes.startswith(b"%PDF-"):
            raise ValueError("The file is not a valid PDF.")
        return
    if suffix == "docx":
        if not file_bytes.startswith(b"PK"):
            raise ValueError("The file is not a valid DOCX.")
        try:
            with zipfile.ZipFile(io.BytesIO(file_bytes), "r") as archive:
                names = set(archive.namelist())
                if "[Content_Types].xml" not in names or "word/document.xml" not in names:
                    raise ValueError("The DOCX package is missing required document parts.")
        except zipfile.BadZipFile as exc:
            raise ValueError("The file is not a valid DOCX.") from exc
        return
    raise ValueError("Unsupported file type")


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
