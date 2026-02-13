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
logger = setup_logger("ConsensusBenchmark", "benchmark_consensus.log")

# Configuration - THE FULL SHOWDOWN
CHUNKS_DIR = "chunks_for_eval"
MODELS_TO_TEST = {
    "gte-large": "thenlper/gte-large",
    "gte-small": "thenlper/gte-small",
    "gte-base": "thenlper/gte-base",
    "e5-small-v2": "intfloat/e5-small-v2",
    "e5-base-v2": "intfloat/e5-base-v2",
    "e5-large-v2": "intfloat/e5-large-v2",
    "nomic-embed-v1.5": "nomic-ai/nomic-embed-text-v1.5",
    "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5",
    "bge-base-en-v1.5": "BAAI/bge-base-en-v1.5",
    "bge-large-en-v1.5": "BAAI/bge-large-en-v1.5"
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

def calculate_metrics(query_emb, corpus_embeddings, top_k_indices, expected_substring, chunks_data):
    hit_1 = 0
    mrr = 0
    max_cosine = 0.0
    
    # Calculate Max Cosine Similarity for the top result
    if len(top_k_indices) > 0:
        top_idx = top_k_indices[0]
        # We need to re-calculate similarity for the specific top result to be precise, 
        # or we can extract it if we had the scores. 
        # For efficiency in this script, we'll use the score from the bulk calculation if possible,
        # but here we simply re-compute the dot product for the top 1.
        # normalized embeddings -> dot product = cosine similarity
        max_cosine = torch.nn.functional.cosine_similarity(query_emb.unsqueeze(0), corpus_embeddings[top_idx].unsqueeze(0)).item()

    for i, idx in enumerate(top_k_indices):
        if expected_substring.lower() in chunks_data[idx]['file'].lower():
            if i == 0: hit_1 = 1
            mrr = 1.0 / (i + 1)
            break 
            
    return hit_1, mrr, max_cosine

def run_benchmark():
    logger.info("\n" + "="*80 + "\nFINAL RANKING BENCHMARK: 10 MODELS x COSINE SIMILARITY\n" + "="*80)
    mlflow.set_experiment("Final Ranking Benchmark")
    
    # 1. Load Chunks for 'structure_aware' primarily as it's the winner, but we can do all.
    # For the ranking request, we need a consistent dataset. Let's use 'structure_aware' chunks.
    chunk_source_files = [f for f in os.listdir(CHUNKS_DIR) if f.startswith("structure_aware") and f.endswith(".txt")]
    
    all_chunks = []
    for cf in chunk_source_files:
        chunks = load_chunks_from_file(os.path.join(CHUNKS_DIR, cf))
        for c in chunks: all_chunks.append({"text": c, "file": cf})
    
    if not all_chunks:
        logger.error("No structure_aware chunks found!")
        return

    logger.info(f"Loaded {len(all_chunks)} chunks from Structure Aware strategy.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model_results = []

    for model_label, model_path in MODELS_TO_TEST.items():
        logger.info(f"\n[BENCHMARKING]: {model_label}")
        try:
            # Measure Load Time
            model = SentenceTransformer(model_path, device=device, trust_remote_code=True)
        except Exception as e:
            logger.error(f"Error {model_label}: {e}")
            continue
            
        # Encode Corpus
        texts = [c['text'] for c in all_chunks]
        start_e = time.time()
        corpus_embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=False)
        
        # Run Queries
        total_cosine = 0.0
        query_count = 0
        
        # Measure Inference Time (Average per query)
        q_times = []
        
        for q_item in DEFAULT_QUESTIONS:
            start_q = time.time()
            query_emb = model.encode(q_item['question'], convert_to_tensor=True)
            scores = torch.nn.functional.cosine_similarity(query_emb.unsqueeze(0), corpus_embeddings)
            vals, indices = torch.topk(scores, k=1)
            end_q = time.time()
            
            q_times.append(end_q - start_q)
            
            # Metric: Max Cosine Similarity (Confidence)
            max_sim = vals.item()
            total_cosine += max_sim
            query_count += 1
            
        avg_cosine = total_cosine / query_count if query_count > 0 else 0
        avg_time = sum(q_times) / len(q_times) if q_times else 0
        
        model_results.append({
            "model": model_label,
            "avg_cosine": avg_cosine,
            "avg_time": avg_time
        })
        
        # Log to MLflow
        with mlflow.start_run(run_name=f"rank_{model_label}"):
            mlflow.log_param("model", model_label)
            mlflow.log_metric("avg_cosine", avg_cosine)
            mlflow.log_metric("avg_latency_s", avg_time)
        
        logger.info(f"   -> Avg Cosine: {avg_cosine:.4f} | Avg Time: {avg_time:.3f}s")

    # Sort and Print Leaderboard
    model_results.sort(key=lambda x: x["avg_cosine"], reverse=True)
    
    logger.info("\n" + "="*80)
    logger.info("FINAL LEADERBOARD (By Avg Max Cosine Similarity)")
    logger.info("="*80)
    logger.info(f"{'Rank':<5} {'Model':<25} {'Avg Score':<10} {'Latency':<10}")
    logger.info("-" * 55)
    
    for i, res in enumerate(model_results):
        logger.info(f"{i+1:<5} {res['model']:<25} {res['avg_cosine']:.4f}     ({res['avg_time']:.3f}s)")
        
    logger.info("-" * 55)
    logger.info("\n Benchmark Complete.")

if __name__ == "__main__":
    run_benchmark()
