import os
from pathlib import Path
from typing import List, Dict
import pytesseract
from PIL import Image
import io
import re
import fitz  # PyMuPDF
from langchain_core.documents import Document

class StructureAwareChunker:
    """
    A chunker that performs TRUE structure-aware chunking based on document semantics.
    Identifies headings, sections, paragraphs, lists, and other structural elements.
    Uses Tesseract OCR for unselectable text in images.
    """
    
    def __init__(self, pdf_path: str, max_chunk_size: int = 1000):
        """
        Initialize the chunker.
        
        Args:
            pdf_path: Path to the PDF file
            max_chunk_size: Maximum size of each chunk in characters
        """
        self.pdf_path = pdf_path
        self.max_chunk_size = max_chunk_size
        self.chunks = []
        
    def extract_text_with_ocr(self, page) -> str:
        """
        Extract text from a page, using OCR for images if text is not selectable.
        """
        # 1. Try regular text extraction first
        text = page.get_text("text")
        
        # 2. Check if the page has actual text content
        # We check both length and the presence of text blocks
        blocks = page.get_text("blocks")
        has_text_blocks = any(b[6] == 0 for b in blocks) # type 0 is text
        
        if has_text_blocks and len(text.strip()) > 50:
            print(f"  → Page {page.number + 1}: Using regular selectable text")
            return text
        else:
            # 3. Fallback to High-Resolution OCR
            print(f"  → Page {page.number + 1}: Using High-Res OCR (unselectable/image content)")
            
            # 300 DPI is standard for high-quality OCR (300/72 = 4.166)
            zoom = 300 / 72
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            
            # Perform OCR with Tesseract
            ocr_text = pytesseract.image_to_string(img, config='--psm 3')
            return ocr_text
    
    def identify_structure(self, text: str) -> List[Dict]:
        """
        Identify structural elements in the text (headings, sections, paragraphs, lists).
        
        Args:
            text: Text to analyze
            
        Returns:
            List of structural elements with type and content
        """
        elements = []
        lines = text.split('\n')
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            if not line:
                i += 1
                continue
            
            # Detect headings (all caps, short lines, or numbered sections)
            if (line.isupper() and len(line) < 100) or \
               re.match(r'^(Chapter|Section|Part|Unit)\s+\d+', line, re.IGNORECASE) or \
               re.match(r'^\d+\.(\d+\.)*\s+[A-Z]', line):
                elements.append({'type': 'heading', 'content': line})
                i += 1
            
            # Detect numbered/bulleted lists
            elif re.match(r'^[\d\-\•\*\+]\s+', line) or re.match(r'^\([a-z0-9]+\)\s+', line):
                list_items = [line]
                i += 1
                while i < len(lines) and re.match(r'^[\d\-\•\*\+]\s+', lines[i].strip()):
                    list_items.append(lines[i].strip())
                    i += 1
                elements.append({'type': 'list', 'content': '\n'.join(list_items)})
            
            # Detect paragraphs (collect until empty line or structural break)
            else:
                paragraph_lines = [line]
                i += 1
                while i < len(lines):
                    next_line = lines[i].strip()
                    if not next_line:
                        break
                    # Check if next line is a heading or list
                    if (next_line.isupper() and len(next_line) < 100) or \
                       re.match(r'^[\d\-\•\*\+]\s+', next_line) or \
                       re.match(r'^(Chapter|Section|Part|Unit)\s+\d+', next_line, re.IGNORECASE):
                        break
                    paragraph_lines.append(next_line)
                    i += 1
                elements.append({'type': 'paragraph', 'content': ' '.join(paragraph_lines)})
        
        return elements
    
    def create_semantic_chunks(self, elements: List[Dict], page_num: int) -> List[Document]:
        """
        Create chunks based on semantic structure, keeping related elements together.
        
        Args:
            elements: List of structural elements
            page_num: Page number for metadata
            
        Returns:
            List of Document chunks
        """
        chunks = []
        current_chunk = []
        current_size = 0
        current_heading = None
        
        for element in elements:
            content = element['content']
            element_type = element['type']
            
            # Track current section heading
            if element_type == 'heading':
                current_heading = content
            
            # If adding this element exceeds max size, save current chunk
            if current_size + len(content) > self.max_chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(Document(
                    page_content=chunk_text,
                    metadata={
                        'source': self.pdf_path,
                        'page': page_num,
                        'section': current_heading,
                        'chunk_type': 'semantic'
                    }
                ))
                current_chunk = []
                current_size = 0
                
                # Keep heading in next chunk for context
                if current_heading and element_type != 'heading':
                    current_chunk.append(f"[Context: {current_heading}]")
                    current_size += len(current_heading) + 12
            
            # Add element to current chunk
            current_chunk.append(content)
            current_size += len(content) + 2  # +2 for newlines
        
        # Add remaining chunk
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(Document(
                page_content=chunk_text,
                metadata={
                    'source': self.pdf_path,
                    'page': page_num,
                    'section': current_heading,
                    'chunk_type': 'semantic'
                }
            ))
        
        return chunks
    
    def load_and_chunk(self) -> List[Document]:
        """
        Load PDF and perform structure-aware chunking.
        
        Returns:
            List of Document chunks
        """
        print(f"Loading PDF: {self.pdf_path}")
        
        # Open PDF with PyMuPDF for OCR capability
        pdf_document = fitz.open(self.pdf_path)
        
        print(f"\nProcessing {len(pdf_document)} pages with structure analysis...")
        
        # Process each page
        all_chunks = []
        for page_num in range(len(pdf_document)):
            page = pdf_document[page_num]
            text = self.extract_text_with_ocr(page)
            
            # Identify structural elements
            elements = self.identify_structure(text)
            print(f"  → Page {page_num + 1}: Found {len(elements)} structural elements")
            
            # Create semantic chunks from elements
            page_chunks = self.create_semantic_chunks(elements, page_num + 1)
            all_chunks.extend(page_chunks)
        
        pdf_document.close()
        
        self.chunks = all_chunks
        print(f"\nTotal semantic chunks created: {len(self.chunks)}")
        
        return self.chunks
    
    def save_chunks(self, output_file: str = "chunks.txt"):
        """
        Save chunks to a text file.
        
        Args:
            output_file: Path to output file
        """
        print(f"\nSaving chunks to: {output_file}")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(self.chunks, 1):
                f.write(f"{'='*80}\n")
                f.write(f"CHUNK {i}/{len(self.chunks)}\n")
                f.write(f"{'='*80}\n")
                f.write(f"Source: {chunk.metadata.get('source', 'N/A')}\n")
                f.write(f"Page: {chunk.metadata.get('page', 'N/A')}\n")
                f.write(f"Section: {chunk.metadata.get('section', 'N/A')}\n")
                f.write(f"Type: {chunk.metadata.get('chunk_type', 'N/A')}\n")
                f.write(f"Chunk Size: {len(chunk.page_content)} characters\n")
                f.write(f"{'-'*80}\n")
                f.write(f"{chunk.page_content}\n")
                f.write(f"\n\n")
        
        print(f"✓ Chunks saved successfully!")
        print(f"  Total chunks: {len(self.chunks)}")
        print(f"  Output file: {output_file}")


def main():
    """Main execution function."""
    
    # Configuration
    PDF_PATH = "m_113.pdf"
    OUTPUT_FILE = "chunks.txt"
    MAX_CHUNK_SIZE = 1000  # Maximum characters per chunk
    
    # Check if PDF exists
    if not os.path.exists(PDF_PATH):
        print(f"Error: PDF file not found at {PDF_PATH}")
        return
    
    print("="*80)
    print("SEMANTIC STRUCTURE-AWARE PDF CHUNKER WITH OCR")
    print("="*80)
    print(f"Configuration:")
    print(f"  - PDF: {PDF_PATH}")
    print(f"  - Max Chunk Size: {MAX_CHUNK_SIZE} characters")
    print(f"  - Output: {OUTPUT_FILE}")
    print(f"  - Chunking Strategy: Semantic (respects headings, sections, lists, paragraphs)")
    print("="*80)
    print()
    
    # Create chunker and process
    chunker = StructureAwareChunker(
        pdf_path=PDF_PATH,
        max_chunk_size=MAX_CHUNK_SIZE
    )
    
    # Load and chunk the PDF
    chunks = chunker.load_and_chunk()
    
    # Save chunks to file
    chunker.save_chunks(OUTPUT_FILE)
    
    # Display sample chunks
    print("\n" + "="*80)
    print("SAMPLE CHUNKS (First 3)")
    print("="*80)
    for i, chunk in enumerate(chunks[:3], 1):
        print(f"\n--- Chunk {i} ---")
        print(f"Page: {chunk.metadata.get('page', 'N/A')}")
        print(f"Section: {chunk.metadata.get('section', 'N/A')}")
        print(f"Preview: {chunk.page_content[:200]}...")
        print()


if __name__ == "__main__":
    main()
