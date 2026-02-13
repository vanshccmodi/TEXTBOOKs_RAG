import os
from typing import List
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from unstructured.staging.base import elements_to_json
import json

class UnstructuredSemanticChunker:
    """
    Uses Unstructured library's auto partition with high-res OCR,
    then applies semantic chunking on top.
    """
    
    def __init__(self, pdf_path: str, max_characters: int = 1000):
        """
        Initialize the chunker.
        
        Args:
            pdf_path: Path to the PDF file
            max_characters: Maximum characters per chunk
        """
        self.pdf_path = pdf_path
        self.max_characters = max_characters
        self.elements = []
        self.chunks = []
        
    def partition_document(self):
        """
        Use Unstructured's auto partition. 
        Uses 'fast' (regular) for selectable text and 'hi_res' (OCR/Inference) fallback.
        """
        print(f"Partitioning PDF with Unstructured...")
        print(f"  - Strategy: auto (Fast for text, Hi-Res for images/tables)")
        print(f"  - Features: Table Extraction enabled")
        print()
        
        # Partition with automatic strategy selection
        self.elements = partition(
            filename=self.pdf_path,
            
            # Use 'languages' instead of deprecated 'ocr_languages'
            languages=["eng"],
            
            # 'auto' correctly does "regular else OCR"
            strategy="hi_res",    
            
            # Structure extraction
            infer_table_structure=True,  # Extract tables
            extract_images_in_pdf=False, # We usually want text/tables; set True if you want image files
            
            # Additional settings
            include_page_breaks=True,
            include_metadata=True,
        )
        
        print(f"✓ Partitioning complete!")
        print(f"  Total elements extracted: {len(self.elements)}")
        
        # Count element types
        element_types = {}
        for element in self.elements:
            element_type = type(element).__name__
            element_types[element_type] = element_types.get(element_type, 0) + 1
        
        print(f"\n  Element breakdown:")
        for elem_type, count in sorted(element_types.items()):
            print(f"    - {elem_type}: {count}")
        
        return self.elements
    
    def apply_semantic_chunking(self):
        """
        Apply semantic chunking on top of partitioned elements.
        Uses Unstructured's chunk_by_title for intelligent chunking.
        """
        print(f"\nApplying semantic chunking...")
        print(f"  - Strategy: chunk_by_title (groups content by sections)")
        print(f"  - Max characters: {self.max_characters}")
        print()
        
        # Apply semantic chunking
        self.chunks = chunk_by_title(
            elements=self.elements,
            max_characters=self.max_characters,
            combine_text_under_n_chars=100,  # Combine small elements
            new_after_n_chars=800,  # Prefer breaking after this many chars
            multipage_sections=True,  # Allow sections to span pages
        )
        
        print(f"✓ Semantic chunking complete!")
        print(f"  Total chunks created: {len(self.chunks)}")
        
        return self.chunks
    
    def save_chunks_txt(self, output_file: str = "unstructured_chunks.txt"):
        """
        Save chunks to a text file with metadata.
        
        Args:
            output_file: Path to output file
        """
        print(f"\nSaving chunks to: {output_file}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(self.chunks, 1):
                f.write(f"{'='*80}\n")
                f.write(f"CHUNK {i}/{len(self.chunks)}\n")
                f.write(f"{'='*80}\n")
                
                # Extract metadata using attribute access
                metadata = chunk.metadata if hasattr(chunk, 'metadata') else None
                
                f.write(f"Type: {type(chunk).__name__}\n")
                f.write(f"Page: {getattr(metadata, 'page_number', 'N/A') if metadata else 'N/A'}\n")
                f.write(f"Filename: {getattr(metadata, 'filename', 'N/A') if metadata else 'N/A'}\n")
                
                # Additional metadata if available
                if metadata and hasattr(metadata, 'text_as_html'):
                    f.write(f"Contains HTML: Yes\n")
                if metadata and hasattr(metadata, 'is_continuation'):
                    f.write(f"Is Continuation: {getattr(metadata, 'is_continuation', False)}\n")
                
                # Get text content
                text = str(chunk)
                f.write(f"Chunk Size: {len(text)} characters\n")
                f.write(f"{'-'*80}\n")
                f.write(f"{text}\n")
                f.write(f"\n\n")
        
        print(f"✓ Chunks saved to {output_file}")
        print(f"  Total chunks: {len(self.chunks)}")
    
    def save_chunks_json(self, output_file: str = "unstructured_chunks.json"):
        """
        Save chunks to JSON format with full metadata.
        
        Args:
            output_file: Path to output JSON file
        """
        print(f"\nSaving chunks to JSON: {output_file}")
        
        # Convert elements to JSON-serializable format
        chunks_data = []
        for i, chunk in enumerate(self.chunks, 1):
            metadata = chunk.metadata if hasattr(chunk, 'metadata') else None
            chunk_dict = {
                "chunk_id": i,
                "type": type(chunk).__name__,
                "text": str(chunk),
                "metadata": metadata.to_dict() if metadata else {}
            }
            chunks_data.append(chunk_dict)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Chunks saved to {output_file}")
    
    def save_elements_json(self, output_file: str = "unstructured_elements.json"):
        """
        Save raw partitioned elements to JSON.
        
        Args:
            output_file: Path to output JSON file
        """
        print(f"\nSaving raw elements to JSON: {output_file}")
        
        # Use Unstructured's built-in JSON serialization
        elements_to_json(self.elements, filename=output_file)
        
        print(f"✓ Elements saved to {output_file}")


def main():
    """Main execution function."""
    
    # Configuration
    PDF_PATH = "m_113.pdf"
    OUTPUT_TXT = "unstructured_chunks.txt"
    OUTPUT_JSON = "unstructured_chunks.json"
    OUTPUT_ELEMENTS = "unstructured_elements.json"
    MAX_CHARACTERS = 1000
    
    # Check if PDF exists
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found at {PDF_PATH}")
        return
    
    print("="*80)
    print("UNSTRUCTURED AUTO PARTITION + SEMANTIC CHUNKING")
    print("="*80)
    print(f"Configuration:")
    print(f"  - PDF: {PDF_PATH}")
    print(f"  - Max Characters per Chunk: {MAX_CHARACTERS}")
    print(f"  - OCR: High-resolution Tesseract")
    print(f"  - Features: Tables ✓, Images ✓, Text ✓")
    print("="*80)
    print()
    
    # Create chunker
    chunker = UnstructuredSemanticChunker(
        pdf_path=PDF_PATH,
        max_characters=MAX_CHARACTERS
    )
    
    # Step 1: Partition document with Unstructured
    elements = chunker.partition_document()
    
    # Step 2: Apply semantic chunking
    chunks = chunker.apply_semantic_chunking()
    
    # Step 3: Save outputs
    chunker.save_chunks_txt(OUTPUT_TXT)
    chunker.save_chunks_json(OUTPUT_JSON)
    chunker.save_elements_json(OUTPUT_ELEMENTS)
    
    # Display sample chunks
    print("\n" + "="*80)
    print("SAMPLE CHUNKS (First 3)")
    print("="*80)
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ---")
        print(f"Type: {type(chunk).__name__}")
        metadata = chunk.metadata if hasattr(chunk, 'metadata') else None
        print(f"Page: {getattr(metadata, 'page_number', 'N/A') if metadata else 'N/A'}")
        text = str(chunk)
        print(f"Size: {len(text)} chars")
        print(f"Preview: {text[:200]}...")
        print()
    
    print("="*80)
    print("PROCESSING COMPLETE!")
    print("="*80)
    print(f"Output files created:")
    print(f"  1. {OUTPUT_TXT} - Human-readable chunks")
    print(f"  2. {OUTPUT_JSON} - Chunks with metadata (JSON)")
    print(f"  3. {OUTPUT_ELEMENTS} - Raw partitioned elements (JSON)")
    print("="*80)


if __name__ == "__main__":
    main()
