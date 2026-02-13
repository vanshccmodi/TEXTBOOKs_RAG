import os
import time
import json
import torch
import numpy as np
import mlflow
from typing import List, Dict
from sentence_transformers import SentenceTransformer
from logger_config import setup_logger

# Setup Logger
logger = setup_logger("EmbeddingBenchmark", "benchmark_deep.log")

# Configuration - HYPER FAST CORE 5 MODELS
CHUNKS_DIR = "chunks_for_eval"
MODELS_TO_TEST = {
    "BGE-Small-V1.5": "BAAI/bge-small-en-v1.5",
    "Nomic-V1.5": "nomic-ai/nomic-embed-text-v1.5",
    "GTE-Large": "thenlper/gte-large",
    "BGE-Large-V1.5": "BAAI/bge-large-en-v1.5",
    "E5-Base-V2": "intfloat/e5-base-v2"
}

DEFAULT_QUESTIONS = [
    {"question": "What is the atomic mass of Carbon?", "expected_file": "c_111", "category": "Chemistry"},
    {"question": "Explain the concept of mole in chemistry.", "expected_file": "c_111", "category": "Chemistry"},
    {"question": "What are the rules for IUPAC naming?", "expected_file": "c_111", "category": "Chemistry"},
    {"question": "How to calculate the derivative of x^2?", "expected_file": "m_113", "category": "Maths"},
    {"question": "Define the Taylor series expansion.", "expected_file": "m_113", "category": "Maths"},
    {"question": "What are Newton's laws of motion?", "expected_file": "phy_chpq", "category": "Physics"},
    {"question": "Explain the photoelectric effect.", "expected_file": "phy_chpq", "category": "Physics"}
]

def load_chunks_from_file(filepath: str) -> List[str]:
    if not os.path.exists(filepath): return []
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    raw_chunks = content.split("CHUNK ")[1:]
    return [rc.split("\n", 1)[1].strip() for rc in raw_chunks if "\n" in rc]

def calculate_metrics(top_k_indices, expected_substring, chunks_data):
    hit_1 = 0
    mrr = 0
    for i, idx in enumerate(top_k_indices):
        if expected_substring.lower() in chunks_data[idx]['file'].lower():
            if i == 0: hit_1 = 1
            mrr = 1.0 / (i + 1)
            break 
    return hit_1, mrr

def run_benchmark():
    logger.info("\n" + "="*60 + "\nTURBO MODE: RUNNING CORE 5 MODELS ON CUDA\n" + "="*60)
    mlflow.set_experiment("Master AI Benchmark (HYPER-FAST)")
    
    # 1. Load Chunks & Deduplicate
    chunk_source_files = [f for f in os.listdir(CHUNKS_DIR) if f.endswith(".txt")]
    # Skip 'unstructured_tesseract' if 'unstructured_semantic' exists
    files_to_load = []
    seen_prefixes = set()
    for f in sorted(chunk_source_files):
        parts = f.split("_")
        prefix = f"{parts[0]}_{parts[-1]}" # e.g. optimized_c_111.txt
        if prefix not in seen_prefixes:
            files_to_load.append(f)
            seen_prefixes.add(prefix)
    
    approaches = {}
    for cf in files_to_load:
        approach_name = cf.split("_")[0]
        if approach_name not in approaches: approaches[approach_name] = []
        chunks = load_chunks_from_file(os.path.join(CHUNKS_DIR, cf))
        for c in chunks: approaches[approach_name].append({"text": c, "file": cf})
    
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for model_label, model_path in MODELS_TO_TEST.items():
        logger.info(f"\n[LOADING] Model: {model_label}")
        try:
            model = SentenceTransformer(model_path, device=device, trust_remote_code=True)
        except Exception as e:
            logger.error(f"Error {model_label}: {e}")
            continue
        
        for approach, chunks in approaches.items():
            if not chunks: continue
            with mlflow.start_run(run_name=f"{approach}_{model_label}_{device}"):
                texts = [c['text'] for c in chunks]
                corpus_embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
                
                cat_results = {}
                for q_item in DEFAULT_QUESTIONS:
                    cat = q_item['category']
                    if cat not in cat_results: cat_results[cat] = {"h1": 0, "mrr": 0, "count": 0}
                    
                    query_emb = model.encode(q_item['question'], convert_to_tensor=True)
                    scores = torch.nn.functional.cosine_similarity(query_emb.unsqueeze(0), corpus_embeddings)
                    _, indices = torch.topk(scores, k=min(5, len(scores)))
                    
                    h1, mrr = calculate_metrics(indices.cpu().numpy(), q_item['expected_file'], chunks)
                    cat_results[cat]["h1"] += h1
                    cat_results[cat]["mrr"] += mrr
                    cat_results[cat]["count"] += 1

                for cat, s in cat_results.items():
                    h1, mrr = s["h1"]/s["count"], s["mrr"]/s["count"]
                    mlflow.log_metrics({f"subject_{cat}_hit_1": h1, f"subject_{cat}_mrr": mrr})
                    logger.info(f"   [{cat:<10}] Hit_1={h1:.2f} | MRR={mrr:.2f}")

    logger.info("\n*** HYPER-FAST BENCHMARK COMPLETE ***\n")

if __name__ == "__main__":
    run_benchmark()
