import os
import re
import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter


def sanitize_media_references(text: str) -> str:
    """Strips references to missing figures, tables, or video embeds."""
    text = re.sub(
        r'[\(\[]?\b(?:see|refer to|shown in)?\s*(?:figure|fig\.|table|video|diagram|image)\s*\d+[\.\d*]*[\)\]]?',
        '',
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r'\b(?:Figure|Fig\.|Table|Video|Diagram|Image)\s*\d+[\.\d*]*\s*[:-]',
        '',
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\[\s*\]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def process_pdf_folder(data_dir: str, chunk_size: int = 600, chunk_overlap: int = 120):
    """Extracts and chunks all PDFs in data_dir with canonical basename metadata."""
    if not os.path.exists(data_dir):
        print(f"[!] Directory '{data_dir}' does not exist.")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", " "],
        length_function=len,
    )

    all_chunks = []
    pdf_files = sorted(f for f in os.listdir(data_dir) if f.lower().endswith(".pdf"))
    if not pdf_files:
        print(f"[!] No PDF files found in '{data_dir}'.")
        return all_chunks

    print(f"[*] Found {len(pdf_files)} PDF file(s) to process.")
    for filename in pdf_files:
        canonical_name = os.path.basename(filename)
        pdf_path = os.path.join(data_dir, filename)
        doc = pymupdf.open(pdf_path)
        file_chunk_count = 0

        for page_num in range(len(doc)):
            raw_text = doc[page_num].get_text("text")
            cleaned_text = sanitize_media_references(raw_text)
            if len(cleaned_text) < 40:
                continue

            for idx, split_text in enumerate(text_splitter.split_text(cleaned_text)):
                file_chunk_count += 1
                all_chunks.append({
                    "chunk_id": f"{canonical_name}_p{page_num + 1}_c{idx + 1}",
                    "text": split_text,
                    "metadata": {
                        "source": canonical_name,
                        "page": page_num + 1,
                        "chunk_index": idx + 1,
                        "char_length": len(split_text),
                    },
                })
        doc.close()
        print(f"  -> {canonical_name}: {file_chunk_count} chunks")

    return all_chunks


if __name__ == "__main__":
    data_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    chunks = process_pdf_folder(data_folder)
    print(f"[+] Total chunks created: {len(chunks)}")
