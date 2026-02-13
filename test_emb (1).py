import time
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import json


# ======================================================
# CONFIG
# ======================================================

CHUNKS_FILE = "maths_results/unstructured_chunks_v2.txt"
QUESTIONS_FILE = "m_questions.json"


MODELS = {
    "nomic": "nomic-ai/nomic-embed-text-v1.5",

    "gte-small": "thenlper/gte-small",
    "gte-base": "thenlper/gte-base",
    "gte-large": "thenlper/gte-large",

    "e5-small": "intfloat/e5-small-v2",
    "e5-base": "intfloat/e5-base-v2",
    "e5-large": "intfloat/e5-large-v2",

    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-large": "BAAI/bge-large-en-v1.5"
}


# ======================================================
# HELPERS
# ======================================================

def parse_chunks(path):
    text = Path(path).read_text(encoding="utf-8")
    parts = text.split("CHUNK")

    chunks = []
    for p in parts:
        p = p.strip()
        if len(p) > 50:
            chunks.append(p)

    return chunks


def embed(model, texts):
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


# ======================================================
# CORE FUNCTION (YOU ASKED)
# ======================================================

def evaluate_avg_cosine(model_name, model_path, chunks, questions):

    model = SentenceTransformer(model_path, trust_remote_code=True)

    doc_embs = embed(model, chunks)

    total_sim = 0
    total_time = 0

    for q in questions:

        start = time.time()

        q_emb = embed(model, [q["question"]])[0]

        sims = cosine_similarity([q_emb], doc_embs)[0]

        best_sim = np.max(sims)

        total_sim += best_sim
        total_time += time.time() - start

    avg_sim = total_sim / len(questions)
    latency = total_time / len(questions)

    return avg_sim, latency


# ======================================================
# MAIN
# ======================================================

def run_similarity_benchmark():

    chunks = parse_chunks(CHUNKS_FILE)
    questions = json.loads(Path(QUESTIONS_FILE).read_text(encoding="utf-8"))

    print("\nEmbedding cosine similarity comparison\n")

    header = f"{'Model':<12} {'AvgCosine':<12} {'Latency':<10}"
    print(header)
    print("-"*len(header))

    for name, path in MODELS.items():

        print(f"Testing {name}...")

        avg_sim, latency = evaluate_avg_cosine(name, path, chunks, questions)

        print(f"{name:<12} {avg_sim:<12.4f} {latency:<10.3f}")


if __name__ == "__main__":
    run_similarity_benchmark()
