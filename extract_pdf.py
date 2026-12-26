import json
from pathlib import Path

import fitz
import pytesseract
from PIL import Image

PDF_PATH = Path(r"C:\Users\Madhav\it security policy.pdf")
OUTPUT_PATH = Path(r"C:\Users\Madhav\extracted_pages.jsonl")

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

def extract_page(page):
    # Prefer embedded text when the PDF contains usable text.
    text = page.get_text("text").strip()

    if len(text) >= 40:
        method = "native"
    else:
        # Render scanned page at 300 DPI, then OCR it.
        pix = page.get_pixmap(dpi=300, alpha=False)
        image = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )
        text = pytesseract.image_to_string(image, lang="eng").strip()
        method = "ocr"

    return text, method

def main():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    records = []

    with fitz.open(PDF_PATH) as pdf:
        print(f"Processing {len(pdf)} pages...")

        for index, page in enumerate(pdf):
            text, method = extract_page(page)

            record = {
                "source_file": PDF_PATH.name,
                "page_number": index + 1,
                "extraction_method": method,
                "char_count": len(text),
                "text": text,
            }
            records.append(record)

            print(
                f"Page {index + 1:02}: "
                f"{method:6} | {len(text):5} characters"
            )

    with OUTPUT_PATH.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")

    total_chars = sum(record["char_count"] for record in records)
    print(f"\nCompleted: {len(records)} pages")
    print(f"Total extracted characters: {total_chars}")
    print(f"Saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
