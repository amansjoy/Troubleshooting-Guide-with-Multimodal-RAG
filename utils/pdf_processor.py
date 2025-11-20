# utils/pdf_processor.py
import os
import fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict

def extract_text_and_images(pdf_path: str, image_dir: str = "images") -> List[Dict]:
    os.makedirs(image_dir, exist_ok=True)
    doc = fitz.open(pdf_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)

    # Build TOC from Tesla pages 3-4 (0-indexed: 2-3)
    toc = {}
    for page_num in range(2, 4):  # Pages 3-4
        if page_num >= len(doc):
            break
        page = doc.load_page(page_num)
        text = page.get_text()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        for line in lines:
            if '.......................................................' in line:  # Tesla TOC pattern
                parts = line.split('.......................................................')
                if len(parts) >= 2:
                    title = parts[0].strip()
                    page_ref = int(parts[1].strip()) if parts[1].strip().isdigit() else page_num + 1
                    toc[page_ref] = title  # e.g., "Overview": 3

    chunks = []
    current_section = "Unknown"

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        raw_text = page.get_text()
        page_number = page_num + 1

        if page_number in toc:
            current_section = toc[page_number]

        page_chunks = splitter.split_text(raw_text)
        for i, chunk in enumerate(page_chunks):
            chunks.append({
                "text": chunk,
                "page": page_number,
                "section": current_section,
                "image_path": None
            })

        # Extract images (Tesla diagrams)
        img_list = page.get_images(full=True)
        for img_idx, img in enumerate(img_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            img_bytes = base_image["image"]
            ext = base_image["ext"]
            img_path = os.path.join(image_dir, f"page_{page_number}_img_{img_idx}.{ext}")
            with open(img_path, "wb") as f:
                f.write(img_bytes)
            if chunks:
                chunks[-1]["image_path"] = img_path

    doc.close()
    return chunks