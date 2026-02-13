import os
import time
import mlflow
import json
import re
from typing import List
from unstructured.partition.auto import partition
from unstructured.chunking.title import chunk_by_title
from langchain_text_splitters import RecursiveCharacterTextSplitter
from logger_config import setup_logger

# Setup Logger
logger = setup_logger("OptimizedRAG", "optimized_rag_deep.log")

class OptimizedSemanticChunker:
    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.elements = []
        self.chunks = []

    def partition_document(self):
        logger.info(f"==== OPTIMIZED PARTITIONING: {self.pdf_path} ====")
        start_part = time.time()
        self.elements = partition(
            filename=self.pdf_path,
            strategy="hi_res",
            languages=["eng"],
            infer_table_structure=True,
            extract_images_in_pdf=False,
            include_page_breaks=True,
            include_metadata=True,
        )
        duration = time.time() - start_part
        logger.info(f"Hi-Res partitioning finished in {duration:.2f}s. Elements found: {len(self.elements)}")
        return self.elements

    def clean_text(self, text: str):
        # Specific cleanup for RAG
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s\.,;:()\-\+\=\%/]", "", text)
        return text.strip()

    def apply_semantic_chunking(self):
        logger.info(f"Phase 2: Semantic grouping + LangChain recursive split")
        start_group = time.time()
        base_chunks = chunk_by_title(
            elements=self.elements,
            max_characters=5000,
            combine_text_under_n_chars=200,
            new_after_n_chars=4000,
            multipage_sections=True,
        )
        logger.info(f"Created {len(base_chunks)} base semantic groups.")

        cleaned = []
        for ch in base_chunks:
            txt = self.clean_text(str(ch))
            if len(txt) > 300:
                cleaned.append(txt)
        logger.info(f"After cleaning and filtering short groups (<300), {len(cleaned)} groups remain.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,      
            chunk_overlap=200,    
            separators=["\n\n", "\n", ".", " "]
        )

        final_chunks = []
        for text in cleaned:
            parts = splitter.split_text(text)
            final_chunks.extend(parts)

        # Remove duplicates while keeping order
        final_chunks = list(dict.fromkeys(final_chunks))
        self.chunks = final_chunks
        duration = time.time() - start_group
        logger.info(f"Final retrieval-optimized chunking produced {len(self.chunks)} chunks in {duration:.2f}s")
        return self.chunks

    def save_chunks_txt(self, output_file: str):
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, chunk in enumerate(self.chunks, 1):
                f.write(f"CHUNK {i}\n{chunk}\n\n")

def main():
    devices = ["cpu"]
    try:
        import torch
        if torch.cuda.is_available():
            devices.append("cuda")
    except ImportError:
        pass

    for device in devices:
        logger.info("\n" + "#"*60 + f"\n### STARTING OPTIMIZED RAG: {device.upper()} ###\n" + "#"*60)
        mlflow.set_experiment(f"Optimized RAG Experiment V2 ({device})")
        with mlflow.start_run(run_name=f"DeepLog_Run_{device}"):
            PDF_FOLDER = "data"
            mlflow.log_param("approach", "OptimizedRAG")
            mlflow.log_param("chunk_size", 1000)
            mlflow.log_param("chunk_overlap", 200)
            mlflow.log_param("device", device)
            
            pdf_files = [f for f in os.listdir(PDF_FOLDER) if f.endswith(".pdf")]
            total_chunks = 0
            start_time = time.time()
            
            reports_dir = "reports_deep"
            os.makedirs(reports_dir, exist_ok=True)
            report_path = os.path.join(reports_dir, f"optimized_rag_deep_report_{device}.md")
            
            with open(report_path, "w") as report:
                report.write(f"# Deep Optimized RAG Chunking Report ({device})\n\n")
                
                for pdf_file in pdf_files:
                    pdf_path = os.path.join(PDF_FOLDER, pdf_file)
                    logger.info(f"Processing {pdf_file} ON {device}")
                    
                    chunker = OptimizedSemanticChunker(pdf_path)
                    chunker.partition_document()
                    chunks = chunker.apply_semantic_chunking()
                    
                    # Save chunks for evaluation
                    chunks_eval_dir = "chunks_for_eval"
                    chunker.save_chunks_txt(f"{chunks_eval_dir}/optimized_rag_{pdf_file.replace('.pdf', '')}.txt")
                    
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
            logger.info(f"Finished Optimized RAG on {device}: {total_chunks} chunks in {duration:.2f}s")

if __name__ == "__main__":
    main()
