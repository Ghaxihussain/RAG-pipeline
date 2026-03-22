import fitz
import hashlib
import base64
import json
import io
import re
from openai import OpenAI
import psycopg2
from PIL import Image

client = OpenAI()
conn = psycopg2.connect("postgresql://user:password@localhost/parsebill")



def get_pdf_hash(pdf_path: str) -> str:
    with open(pdf_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def already_processed(doc_id: str) -> bool:
    cursor = conn.cursor()
    cursor.execute(
        "SELECT 1 FROM document_chunks WHERE doc_id = %s LIMIT 1",
        (doc_id,)
    )
    return cursor.fetchone() is not None


def render_page_as_image(doc, page_num: int) -> Image:
    page = doc[page_num]
    mat = fitz.Matrix(150/72, 150/72)  # 150 DPI
    pix = page.get_pixmap(matrix=mat)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def vision_extract_page(image: Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"}
                },
                {
                    "type": "text",
                    "text": """Extract all content from this page.
- For text: extract as-is
- For tables: preserve structure
- For flowcharts/diagrams: describe the flow step by step
Output plain text only."""
                }
            ]
        }]
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────
# EXTRACTION — one function, per page
# ─────────────────────────────────────────

def extract_page(doc, page_num: int) -> str:
    page = doc[page_num]
    text = page.get_text().strip()
    has_images = len(page.get_images()) > 0

    if has_images:
        print(f"  Page {page_num + 1} → Vision (has images)")
        image = render_page_as_image(doc, page_num)
        return vision_extract_page(image)

    elif text:
        print(f"  Page {page_num + 1} → fitz (text only)")
        return text

    else:
        print(f"  Page {page_num + 1} → skipped (blank)")
        return ""


def extract_pdf(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    full_text = ""

    for page_num in range(len(doc)):
        full_text += extract_page(doc, page_num) + "\n\n"

    return full_text


# ─────────────────────────────────────────
# CHUNKING
# ─────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        if end < len(text):
            last_period = chunk.rfind(".")
            if last_period != -1:
                end = start + last_period + 1
                chunk = text[start:end]

        chunks.append(chunk.strip())
        start = end - overlap

    return [c for c in chunks if c]

def chunk_by_heading(text: str, max_size: int = 500, overlap: int = 100) -> list[str]:
    pattern = r'(?=^#{1,3} )'
    sections = re.split(pattern, text, flags=re.MULTILINE)
    sections = [s.strip() for s in sections if s.strip()]

    chunks = []

    for section in sections:
        if len(section) <= max_size:
            # small enough — keep as one chunk
            chunks.append(section)
        else:
            # too long — fall back to size-based chunking
            # but keep the heading in every sub-chunk for context
            heading_line = section.split("\n")[0]  # e.g. "## Line Items"
            start = 0

            while start < len(section):
                end = start + max_size
                chunk = section[start:end]

                if start != 0:
                    # prepend heading so sub-chunks have context
                    chunk = heading_line + "\n" + chunk

                chunks.append(chunk.strip())
                start = end - overlap

    return chunks
# ─────────────────────────────────────────
# EMBED + STORE
# ─────────────────────────────────────────

def embed(text: str) -> list[float]:
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding


def store_chunks(chunks: list[str], doc_id: str):
    cursor = conn.cursor()

    for i, chunk in enumerate(chunks):
        embedding = embed(chunk)
        cursor.execute("""
            INSERT INTO document_chunks
            (doc_id, chunk_index, content, embedding, metadata)
            VALUES (%s, %s, %s, %s::vector, %s)
        """, (
            doc_id, i, chunk,
            embedding,
            json.dumps({"chunk_index": i, "doc_id": doc_id})
        ))

    conn.commit()
    print(f"✓ Stored {len(chunks)} chunks")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

def process_pdf(pdf_path: str):
    doc_id = get_pdf_hash(pdf_path)
    print(f"Processing: {pdf_path} (id: {doc_id[:8]}...)")

    if already_processed(doc_id):
        print("✓ Already processed, skipping")
        return

    text = extract_pdf(pdf_path)
    print(f"✓ Extracted {len(text)} characters")

    chunks = chunk_by_heading(text)
    print(f"✓ Created {len(chunks)} chunks")

    store_chunks(chunks, doc_id)
    print("✓ Done\n")


# ─────────────────────────────────────────
# RUN
# ─────────────────────────────────────────

process_pdf("invoice.pdf")