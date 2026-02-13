import os
import re
import json
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from unstructured.staging.base import elements_to_json
from langchain_text_splitters import RecursiveCharacterTextSplitter



class UnstructuredSemanticChunker:
    """
    Optimized version for RAG:
    hi_res + cleaning + semantic + token-aware + overlap + dedup
    """

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.elements = []
        self.chunks = []

    # =========================================================
    # STEP 1 — Partition (same as before)
    # =========================================================
    def partition_document(self):

        print("Partitioning with Unstructured hi_res...")

        self.elements = partition(
            filename=self.pdf_path,
            strategy="hi_res",
            languages=["eng"],
            infer_table_structure=True,
            extract_images_in_pdf=False,
            include_page_breaks=True,
            include_metadata=True,
        )

        print(f"✓ Elements extracted: {len(self.elements)}")
        return self.elements


    # =========================================================
    # CLEANING HELPERS
    # =========================================================
    def clean_text(self, text: str):

        text = re.sub(r"\s+", " ", text)

        # remove weird OCR garbage
        text = re.sub(r"[^\w\s\.,;:()\-\+\=\%/]", "", text)

        return text.strip()


    # =========================================================
    # STEP 2 — SMART CHUNKING (NEW)
    # =========================================================
    def apply_semantic_chunking(self):

        print("\nApplying optimized semantic + token chunking...")

        # ---- Title based semantic grouping ----
        base_chunks = chunk_by_title(
            elements=self.elements,
            max_characters=5000,
            combine_text_under_n_chars=200,
            new_after_n_chars=4000,
            multipage_sections=True,
        )

        print(f"Title groups: {len(base_chunks)}")

        # ---- Clean ----
        cleaned = []
        for ch in base_chunks:
            txt = self.clean_text(str(ch))
            if len(txt) > 300:
                cleaned.append(txt)

        print(f"After cleaning: {len(cleaned)}")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,      
            chunk_overlap=200,    
            separators=["\n\n", "\n", ".", " "]
        )

        final_chunks = []

        for text in cleaned:
            parts = splitter.split_text(text)
            final_chunks.extend(parts)

        # ---- Remove duplicates ----
        final_chunks = list(dict.fromkeys(final_chunks))

        self.chunks = final_chunks

        print(f"✓ Final optimized chunks: {len(self.chunks)}")

        return self.chunks


    # =========================================================
    # STEP 3 — SAVE TXT (same format as your old one)
    # =========================================================
    def save_chunks_txt(self, output_file="unstructured_chunks_v2.txt"):

        print(f"\nSaving to {output_file}")

        with open(output_file, "w", encoding="utf-8") as f:

            for i, chunk in enumerate(self.chunks, 1):

                f.write("=" * 80 + "\n")
                f.write(f"CHUNK {i}/{len(self.chunks)}\n")
                f.write("=" * 80 + "\n")

                f.write(f"Chunk Size: {len(chunk)} characters\n")
                f.write("-" * 80 + "\n")
                f.write(chunk + "\n\n")

        print("✓ Saved successfully")


    # =========================================================
    # OPTIONAL JSON
    # =========================================================
    def save_chunks_json(self, output_file="unstructured_chunks_v2.json"):

        data = [{"chunk_id": i + 1, "text": ch} for i, ch in enumerate(self.chunks)]

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        print("✓ JSON saved")


# =========================================================
# MAIN
# =========================================================

def main():

    PDF_PATH = "m_113.pdf"

    if not os.path.exists(PDF_PATH):
        print("PDF not found")
        return

    chunker = UnstructuredSemanticChunker(PDF_PATH)

    chunker.partition_document()
    chunker.apply_semantic_chunking()

    chunker.save_chunks_txt()
    chunker.save_chunks_json()

    print("\nDONE ✓")


if __name__ == "__main__":
    main()
