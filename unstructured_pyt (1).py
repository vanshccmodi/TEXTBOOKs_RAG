import os
from typing import List
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
import json

class UnstructuredTesseractChunker:
    """
    Uses Unstructured library's auto partition with Tesseract OCR,
    then applies semantic chunking.
    """
    
    def __init__(self, pdf_path: str, max_characters: int = 1000):
        self.pdf_path = pdf_path
        self.max_characters = max_characters
        self.elements = []
        self.chunks = []
        
    def partition_document(self):
        print(f"Partitioning PDF with Unstructured + Tesseract OCR...")
        print(f"  - Strategy: auto (Smart regular/OCR fallback)")
        print(f"  - OCR Tool: Tesseract")
        print()
        
        # Partition with Tesseract specified
        self.elements = partition(
            filename=self.pdf_path,
            languages=["eng"],
            strategy="hi_res",
            # Explicitly ensuring Tesseract (unstructured default)
            # Some versions use ocr_tool="tesseract"
            ocr_languages="eng", 
            infer_table_structure=True,
            include_page_breaks=True,
            include_metadata=True,
        )
        
        print(f"✓ Partitioning complete! {len(self.elements)} elements found.")
        return self.elements
    
    def apply_semantic_chunking(self):
        print(f"Applying semantic chunking (title strategy)...")
        self.chunks = chunk_by_title(
            elements=self.elements,
            max_characters=self.max_characters,
            combine_text_under_n_chars=100,
            new_after_n_chars=800,
            multipage_sections=True,
        )
        print(f"✓ Created {len(self.chunks)} semantic chunks.")
        return self.chunks
    
    def save_to_pyt_txt(self, output_file: str = "pyt.txt"):
        print(f"Saving chunks to: {output_file}")
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(self.chunks, 1):
                f.write(f"{'='*80}\n")
                f.write(f"CHUNK {i}/{len(self.chunks)}\n")
                f.write(f"{'='*80}\n")
                
                metadata = chunk.metadata if hasattr(chunk, 'metadata') else None
                f.write(f"Type: {type(chunk).__name__}\n")
                f.write(f"Page: {getattr(metadata, 'page_number', 'N/A') if metadata else 'N/A'}\n")
                
                text = str(chunk)
                f.write(f"Size: {len(text)} characters\n")
                f.write(f"{'-'*80}\n")
                f.write(f"{text}\n\n")
        print(f"✓ Done!")

def main():
    PDF_PATH = "m_113.pdf"
    OUTPUT_FILE = "pyt.txt"
    
    if not os.path.exists(PDF_PATH):
        print(f"Error: {PDF_PATH} not found.")
        return
        
    chunker = UnstructuredTesseractChunker(pdf_path=PDF_PATH)
    chunker.partition_document()
    chunker.apply_semantic_chunking()
    chunker.save_to_pyt_txt(OUTPUT_FILE)

if __name__ == "__main__":
    main()
