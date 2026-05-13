"""
build_index.py — Calcola gli embedding e costruisce l'indice FAISS.

Esegui questo script UNA SOLA VOLTA dopo aver configurato l'ambiente.
Tempo stimato su CPU: < 1 minuto per il dataset di esempio.

Con il dataset Yelp completo (~120k frasi): ~5 minuti su CPU.

Output:
  data/processed/sentences.parquet  — frasi segmentate
  data/processed/embeddings.npy     — vettori 384-dim
  data/processed/faiss.index        — indice FAISS per la ricerca
"""

import os
import sys
import numpy as np
import faiss
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# Aggiungi la root del progetto al path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import run as preprocess
from src.config import EMBEDDING_MODEL, EMBEDDINGS_FILE, FAISS_INDEX_FILE, PROCESSED_DIR


def build_index():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # ── Step 1: preprocessing (segmentazione in frasi) ──────────────────────
    print("\n[1/3] Preprocessing: caricamento e segmentazione in frasi...")
    _, _, sentences_df = preprocess()

    # ── Step 2: calcolo embeddings ───────────────────────────────────────────
    print(f"\n[2/3] Calcolo embedding con '{EMBEDDING_MODEL}'...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    sentence_texts = sentences_df["sentence"].tolist()
    print(f"  Frasi da codificare: {len(sentence_texts)}")

    embeddings = model.encode(
        sentence_texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True  # normalizzazione per cosine similarity
    )
    embeddings = embeddings.astype("float32")

    np.save(EMBEDDINGS_FILE, embeddings)
    print(f"  Embedding salvati: {EMBEDDINGS_FILE}")
    print(f"  Shape: {embeddings.shape}")  # (n_frasi, 384)

    # ── Step 3: costruzione indice FAISS ────────────────────────────────────
    print("\n[3/3] Costruzione indice FAISS...")
    dim = embeddings.shape[1]  # 384 per MiniLM

    # IndexFlatIP = inner product su vettori normalizzati = cosine similarity
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    faiss.write_index(index, FAISS_INDEX_FILE)

    print(f"  Indice FAISS salvato: {FAISS_INDEX_FILE}")
    print(f"  Vettori nell'indice: {index.ntotal}")
    print("\n✅ Build index completato.")


if __name__ == "__main__":
    build_index()
