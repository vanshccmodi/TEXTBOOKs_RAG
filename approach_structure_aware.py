import os
import time
import mlflow
import json
from pathlib import Path
from typing import List, Dict
import pytesseract
from PIL import Image
import io
import re
import fitz  # PyMuPDF
from langchain_core.documents import Document
from logger_config import setup_logger

# Setup Logger
logger = setup_logger("StructureAware", "structure_aware_deep.log")

class StructureAwareChunker:
    def __init__(self, pdf_path: str, max_chunk_size: int = 1000):
        self.pdf_path = pdf_path
        self.max_chunk_size = max_chunk_size
        self.chunks = []
        
    def extract_text_with_ocr(self, page) -> str:
        text = page.get_text("text")
        blocks = page.get_text("blocks")
        has_text_blocks = any(b[6] == 0 for b in blocks)
        
        if has_text_blocks and len(text.strip()) > 50:
            logger.info(f"[Page {page.number + 1}] Selectable text detected. Length: {len(text)}. Blocks: {len(blocks)}")
            return text
        else:
            logger.warning(f"[Page {page.number + 1}] No selectable text or very short ({len(text)} chars). FORCING OCR...")
            zoom = 300 / 72
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_data))
            ocr_text = pytesseract.image_to_string(img, config='--psm 3')
            logger.info(f"[Page {page.number + 1}] OCR Complete. Extracted length: {len(ocr_text)}")
            return ocr_text
    
    def identify_structure(self, text: str) -> List[Dict]:
        elements = []
        lines = text.split('\n')
        logger.debug(f"Identifying structure from {len(lines)} lines of text")
        i = 0
        stats = {"heading": 0, "list": 0, "paragraph": 0}
        
        while i < len(lines):
            line = lines[i].strip()
            if not line:
                i += 1
                continue
            if (line.isupper() and len(line) < 100) or \
               re.match(r'^(Chapter|Section|Part|Unit)\s+\d+', line, re.IGNORECASE) or \
               re.match(r'^\d+\.(\d+\.)*\s+[A-Z]', line):
                elements.append({'type': 'heading', 'content': line})
                stats["heading"] += 1
                i += 1
            elif re.match(r'^[\d\-\•\*\+]\s+', line) or re.match(r'^\([a-z0-9]+\)\s+', line):
                list_items = [line]
                i += 1
                while i < len(lines) and re.match(r'^[\d\-\•\*\+]\s+', lines[i].strip()):
                    list_items.append(lines[i].strip())
                    i += 1
                elements.append({'type': 'list', 'content': '\n'.join(list_items)})
                stats["list"] += 1
            else:
                paragraph_lines = [line]
                i += 1
                while i < len(lines):
                    next_line = lines[i].strip()
                    if not next_line: break
                    if (next_line.isupper() and len(next_line) < 100) or \
                       re.match(r'^[\d\-\•\*\+]\s+', next_line) or \
                       re.match(r'^(Chapter|Section|Part|Unit)\s+\d+', next_line, re.IGNORECASE):
                        break
                    paragraph_lines.append(next_line)
                    i += 1
                elements.append({'type': 'paragraph', 'content': ' '.join(paragraph_lines)})
                stats["paragraph"] += 1
        
        logger.info(f"Structure analysis: {stats['heading']} headings, {stats['list']} lists, {stats['paragraph']} paragraphs")
        return elements
    
    def create_semantic_chunks(self, elements: List[Dict], page_num: int) -> List[Document]:
        chunks = []
        current_chunk = []
        current_size = 0
        current_heading = None
        for element in elements:
            content = element['content']
            element_type = element['type']
            if element_type == 'heading':
                current_heading = content
            if current_size + len(content) > self.max_chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(Document(
                    page_content=chunk_text,
                    metadata={'source': self.pdf_path, 'page': page_num, 'section': current_heading, 'chunk_type': 'semantic'}
                ))
                current_chunk = []
                current_size = 0
                if current_heading and element_type != 'heading':
                    current_chunk.append(f"[Context: {current_heading}]")
                    current_size += len(current_heading) + 12
            current_chunk.append(content)
            current_size += len(content) + 2
        if current_chunk:
            chunk_text = '\n\n'.join(current_chunk)
            chunks.append(Document(
                page_content=chunk_text,
                metadata={'source': self.pdf_path, 'page': page_num, 'section': current_heading, 'chunk_type': 'semantic'}
            ))
        return chunks
    
    def load_and_chunk(self) -> List[Document]:
        logger.info(f"==== STARTING PDF LOAD: {self.pdf_path} ====")
        pdf_document = fitz.open(self.pdf_path)
        all_chunks = []
        total_pages = len(pdf_document)
        logger.info(f"PDF holds {total_pages} pages")
        
        for page_num in range(total_pages):
            page = pdf_document[page_num]
            logger.info(f"Processing Page {page_num+1}/{total_pages}...")
            text = self.extract_text_with_ocr(page)
            elements = self.identify_structure(text)
            page_chunks = self.create_semantic_chunks(elements, page_num + 1)
            logger.info(f"Page {page_num+1} produced {len(page_chunks)} chunks")
            all_chunks.extend(page_chunks)
            
        pdf_document.close()
        self.chunks = all_chunks
        logger.info(f"==== FINISHED PDF: Produced {len(self.chunks)} total chunks ====")
        return self.chunks

    def save_chunks_txt(self, output_file: str):
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(self.chunks, 1):
                f.write(f"CHUNK {i}\n{chunk.page_content}\n\n")

def main():
    devices = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            devices.append("cuda")
    except ImportError:
        pass

    for device in devices:
        logger.info("\n" + "#"*60 + f"\n### RUNNING EXPERIMENT: {device.upper()} ###\n" + "#"*60)
        mlflow.set_experiment(f"Structure Aware Experiment V2 ({device})")
        with mlflow.start_run(run_name=f"DeepLog_Run_{device}"):
            PDF_FOLDER = "data"
            MAX_CHUNK_SIZE = 1000
            
            mlflow.log_param("max_chunk_size", MAX_CHUNK_SIZE)
            mlflow.log_param("approach", "StructureAware")
            mlflow.log_param("device", device)
            
            pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
            total_chunks = 0
            start_time = time.time()
            
            reports_dir = "reports_deep"
            os.makedirs(reports_dir, exist_ok=True)
            report_path = os.path.join(reports_dir, f"structure_aware_deep_report_{device}.md")
            
            with open(report_path, "w") as report:
                report.write(f"# Deep Structure Aware Chunking Report ({device})\n\n")
                
                for pdf_file in pdf_files:
                    pdf_path = os.path.join(PDF_FOLDER, pdf_file)
                    logger.info(f"Starting file: {pdf_file} ON {device}")
                    
                    chunker = StructureAwareChunker(pdf_path=pdf_path, max_chunk_size=MAX_CHUNK_SIZE)
                    chunks = chunker.load_and_chunk()
                    
                    # Save chunks for evaluation
                    chunks_eval_dir = "chunks_for_eval"
                    os.makedirs(chunks_eval_dir, exist_ok=True)
                    chunker.save_chunks_txt(f"{chunks_eval_dir}/structure_aware_{pdf_file.replace('.pdf', '')}.txt")
                    
                    total_chunks += len(chunks)
                    report.write(f"## File: {pdf_file}\n")
                    report.write(f"- Chunks created: {len(chunks)}\n")
                    
                end_time = time.time()
                duration = end_time - start_time
                
                report.write(f"\n# Summary\n")
                report.write(f"- Total Files: {len(pdf_files)}\n")
                report.write(f"- Total Chunks: {total_chunks}\n")
                report.write(f"- Total Duration: {duration:.2f} seconds\n")
                report.write(f"- Device: {device}\n")
            
            mlflow.log_metric("total_chunks", total_chunks)
            mlflow.log_metric("execution_time", duration)
            mlflow.log_artifact(report_path)
            logger.info(f"Final summary for {device}: {total_chunks} chunks in {duration:.2f}s")

if __name__ == "__main__":
    main()
