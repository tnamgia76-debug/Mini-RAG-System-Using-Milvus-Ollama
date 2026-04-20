import fitz  # PyMuPDF
from config import PDF_PATH

def clean_text(text: str) -> str:
    if not text:
        return ""
    replacements = {
        "\ufb01": "fi",   # ligature fi
        "\ufb02": "fl",   # ligature fl
        "\u2013": "-",    # en dash
        "\u2014": "-",    # em dash
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\xa0": " ",
        "￿": "",
        "�": "",          # fallback replacement char
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = " ".join(text.split())
    return text.strip()

def load_pdf_pages(pdf_path: str = PDF_PATH):
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        text = page.get_text("text")
        text = clean_text(text)
        if text:
            pages.append({
                "page": i + 1,
                "text": text
            })

    return pages

if __name__ == "__main__":
    pages = load_pdf_pages()
    print(f"So trang trich duoc text: {len(pages)}")
    print(pages[0]["text"][:1500])