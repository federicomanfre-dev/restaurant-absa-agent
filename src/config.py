"""
config.py — Costanti e lessico degli aspetti.

Il lessico degli aspetti è il cuore "explainable" del sistema:
ogni aspetto ha una lista di parole chiave. Quando una frase contiene
una di queste parole, sappiamo di quale aspetto si parla — e possiamo
dirlo chiaramente al prof senza parlare di black box.
"""

import os

# ── Percorsi ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

REVIEWS_FILE    = os.path.join(DATA_DIR, "sample_reviews.json")
SENTENCES_FILE  = os.path.join(PROCESSED_DIR, "sentences.parquet")
EMBEDDINGS_FILE = os.path.join(PROCESSED_DIR, "embeddings.npy")
FAISS_INDEX_FILE = os.path.join(PROCESSED_DIR, "faiss.index")
ABSA_RESULTS_FILE = os.path.join(PROCESSED_DIR, "absa_results.parquet")

# ── Modelli ───────────────────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ABSA_MODEL      = "nlptown/bert-base-multilingual-uncased-sentiment"

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K = 20          # numero massimo di frasi recuperate per query
ABSA_CONFIDENCE_THRESHOLD = 0.5  # ignoriamo predizioni poco sicure

# ── Lessico degli aspetti ─────────────────────────────────────────────────────
# Per ogni aspetto definiamo le parole chiave (case-insensitive).
# Se una frase contiene almeno una di queste parole, viene analizzata
# per quell'aspetto. Approccio semplice ma completamente trasparente.
ASPECT_LEXICON = {
    "cibo": [
        "cibo", "piatto", "piatti", "pasto", "sapore", "sapori", "gusto",
        "delizioso", "gustoso", "insipido", "fresco", "scadente", "cucinato",
        "chef", "cucina", "menu", "pasta", "pizza", "risotto", "pesce",
        "carne", "dessert", "tiramisù", "antipasto", "porzione", "porzioni",
        "ingrediente", "ingredienti", "ricetta", "riso", "sugo", "salsa",
        "secondo", "primo", "dolce", "fritto", "grigliato", "arrosto",
        "bistecca", "carbonara", "amatriciana", "lasagna", "gnocchi",
        "bruschetta", "impasto", "condimento", "boccone", "mangiare", "mangiato"
    ],
    "servizio": [
        "servizio", "cameriere", "camerieri", "personale", "staff",
        "attento", "gentile", "scortese", "lento", "veloce", "rapido",
        "disponibile", "professionale", "cordiale", "maleducato",
        "disattento", "premuroso", "efficiente", "caldo", "freddo",
        "servito", "aspettato", "aspettare", "attesa", "ordinare", "ordine"
    ],
    "atmosfera": [
        "atmosfera", "ambiente", "locale", "arredamento", "decorazione",
        "rumoroso", "rumore", "silenzioso", "tranquillo", "romantico",
        "accogliente", "elegante", "rustico", "caotico", "affollato",
        "spazioso", "confortevole", "bello", "brutto", "pulito", "sporco",
        "musica", "tavolo", "tavoli", "illuminazione", "intimo", "vivace"
    ],
    "prezzo": [
        "prezzo", "prezzi", "caro", "costoso", "economico", "conveniente",
        "esagerato", "esorbitante", "accessibile", "valore", "qualità prezzo",
        "spendere", "speso", "euro", "costo", "pagare", "pagato",
        "rapporto", "onesto", "giusto", "troppo", "budget", "portafoglio"
    ]
}
