import time
import json
import re
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================
# CONFIG
# =========================================

MODEL_NAME = "intfloat/e5-base-v2"

TOP_K = 10

CHUNK_FILES = {
    "structureaware": "maths_results/chunks.txt",
    "unstructured": "maths_results/unstructured_chunks.txt",
    "tesseract": "maths_results/pyt.txt",
    "semantic_v2": "maths_results/unstructured_chunks_v2.txt"
}

QUESTIONS_FILE = "m_questions.json"


# =========================================
# TEXT CLEANING / FUZZY MATCHING
# =========================================

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s\.]", " ", text)   # remove symbols
    text = re.sub(r"\s+", " ", text)
    return text


def fuzzy_contains(text, keyword):
    """
    soft matching:
    - lowercase
    - remove symbols
    - tolerate spacing
    - number tolerant
    """
    t = normalize(text)
    k = normalize(keyword)

    if k in t:
        return True

    # allow flexible spacing
    pattern = ".*".join(k.split())
    return re.search(pattern, t) is not None


def match_any(chunk, keywords):
    for k in keywords:
        if fuzzy_contains(chunk, k):
            return True
    return False


# =========================================
# CHUNK PARSER
# =========================================

def parse_chunks(file_path):
    text = Path(file_path).read_text(encoding="utf-8")
    parts = text.split("CHUNK")

    chunks = []
    for p in parts:
        p = p.strip()
        if len(p) > 50:
            chunks.append(p)

    return chunks


# =========================================
# EMBEDDING / RETRIEVAL
# =========================================

def embed_texts(model, texts):
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


def retrieve(query_emb, doc_embs, k=10):
    sims = cosine_similarity([query_emb], doc_embs)[0]
    idxs = np.argsort(-sims)[:k]
    return idxs


# =========================================
# EVALUATION
# =========================================

def evaluate_strategy(name, file_path, model, questions):

    print(f"\n===== Testing {name} =====")

    chunks = parse_chunks(file_path)

    doc_embs = embed_texts(model, ["passage: " + c for c in chunks])

    hit1 = hit3 = hit5 = hit10 = 0
    mrr = 0
    total_rank = 0
    total_time = 0

    for q in questions:

        question = q["question"]

        if "answer_keywords" in q:
            keywords = q["answer_keywords"]
        else:
            keywords = [q["answer_keyword"]]

        start = time.time()

        q_emb = embed_texts(model, ["query: " + question])[0]
        idxs = retrieve(q_emb, doc_embs, k=TOP_K)

        total_time += time.time() - start

        found_rank = None

        for rank, idx in enumerate(idxs, 1):
            if match_any(chunks[idx], keywords):
                found_rank = rank
                break

        if found_rank:
            if found_rank == 1:
                hit1 += 1
            if found_rank <= 3:
                hit3 += 1
            if found_rank <= 5:
                hit5 += 1
            if found_rank <= 10:
                hit10 += 1

            mrr += 1 / found_rank
            total_rank += found_rank

    n = len(questions)

    print(f"Hit@1   : {hit1/n:.3f}")
    print(f"Hit@3   : {hit3/n:.3f}")
    print(f"Hit@5   : {hit5/n:.3f}")
    print(f"Hit@10  : {hit10/n:.3f}")
    print(f"MRR     : {mrr/n:.3f}")
    print(f"AvgRank : {(total_rank/max(1,hit10)):.2f}")
    print(f"Latency : {total_time/n:.3f} sec/query")


# =========================================
# MAIN
# =========================================

def main():

    model = SentenceTransformer(MODEL_NAME)

    questions = json.loads(Path(QUESTIONS_FILE).read_text(encoding="utf-8"))

    for name, path in CHUNK_FILES.items():
        evaluate_strategy(name, path, model, questions)


if __name__ == "__main__":
    main()
