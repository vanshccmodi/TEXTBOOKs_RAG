import os
import time
import mlflow
import json
from typing import List
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from logger_config import setup_logger

# Setup Logger
logger = setup_logger("UnstructuredTesseract", "unstructured_tesseract_deep.log")

class UnstructuredTesseractChunker:
    def __init__(self, pdf_path: str, max_characters: int = 1000):
        self.pdf_path = pdf_path
        self.max_characters = max_characters
        self.elements = []
        self.chunks = []
        
    def partition_document(self):
        logger.info(f"==== PARTITIONING PDF (TESSERACT FORCE): {self.pdf_path} ====")
        start_part = time.time()
        self.elements = partition(
            filename=self.pdf_path,
            languages=["eng"],
            strategy="hi_res",
            ocr_languages="eng", 
            infer_table_structure=True,
            include_page_breaks=True,
            include_metadata=True,
        )
        duration = time.time() - start_part
        logger.info(f"Partitioning (forced OCR) complete in {duration:.2f}s. Found {len(self.elements)} elements.")
        return self.elements
    
    def apply_semantic_chunking(self):
        logger.info(f"Applying semantic chunking. Max chars: {self.max_characters}")
        start_chunk = time.time()
        self.chunks = chunk_by_title(
            elements=self.elements,
            max_characters=self.max_characters,
            combine_text_under_n_chars=100,
            new_after_n_chars=800,
            multipage_sections=True,
        )
        duration = time.time() - start_chunk
        logger.info(f"Produced {len(self.chunks)} semantic chunks in {duration:.2f}s")
        return self.chunks

    def save_chunks_txt(self, output_file: str):
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(self.chunks, 1):
                f.write(f"CHUNK {i}\n{str(chunk)}\n\n")

def main():
    devices = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            devices.append("cuda")
    except ImportError:
        pass

    for device in devices:
        logger.info("\n" + "#"*60 + f"\n### STARTING UNSTRUCTURED TESSERACT: {device.upper()} ###\n" + "#"*60)
        mlflow.set_experiment(f"Unstructured Tesseract Experiment V2 ({device})")
        with mlflow.start_run(run_name=f"DeepLog_Run_{device}"):
            PDF_FOLDER = "data"
            MAX_CHARACTERS = 1000
            
            mlflow.log_param("max_characters", MAX_CHARACTERS)
            mlflow.log_param("approach", "UnstructuredTesseract")
            mlflow.log_param("device", device)
            
            pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
            total_chunks = 0
            start_time = time.time()
            
            reports_dir = "reports_deep"
            os.makedirs(reports_dir, exist_ok=True)
            report_path = os.path.join(reports_dir, f"unstructured_tesseract_deep_report_{device}.md")
            
            with open(report_path, "w") as report:
                report.write(f"# Deep Unstructured Tesseract Chunking Report ({device})\n\n")
                
                for pdf_file in pdf_files:
                    pdf_path = os.path.join(PDF_FOLDER, pdf_file)
                    logger.info(f"Starting processing file: {pdf_file} ON {device}")
                    
                    chunker = UnstructuredTesseractChunker(pdf_path=pdf_path, max_characters=MAX_CHARACTERS)
                    chunker.partition_document()
                    chunks = chunker.apply_semantic_chunking()
                    
                    # Save chunks for evaluation
                    chunks_eval_dir = "chunks_for_eval"
                    chunker.save_chunks_txt(f"{chunks_eval_dir}/unstructured_tesseract_{pdf_file.replace('.pdf', '')}.txt")
                    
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
            logger.info(f"Final logging for {device}: {total_chunks} chunks in {duration:.2f}s")

if __name__ == "__main__":
    main()
