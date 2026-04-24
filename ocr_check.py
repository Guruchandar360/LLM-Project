from pypdf import PdfReader
import os

pdf_folder = "data/campus"

for pdf_file in os.listdir(pdf_folder):
    if not pdf_file.endswith(".pdf"):
        continue
    path = os.path.join(pdf_folder, pdf_file)
    reader = PdfReader(path)
    
    # Check first 3 pages
    total_text = ""
    for page in reader.pages[:3]:
        total_text += page.extract_text() or ""
    
    char_count = len(total_text.strip())
    status = "✅ TEXT-BASED" if char_count > 100 else "❌ SCANNED/IMAGE (needs OCR)"
    print(f"{status} | {char_count} chars | {pdf_file}")