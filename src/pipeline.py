"""
pipeline.py — Orchestrazione end-to-end.

Supporta due modalità:
  - use_llm=False (default): risposta template, istantanea
  - use_llm=True: risposta generata da llama3.2 via Ollama, in prosa naturale
"""

import pandas as pd
from src.retriever  import Retriever
from src.aggregator import aggregate
from src.config     import ABSA_RESULTS_FILE, TOP_K


class Pipeline:
    def __init__(self, use_llm: bool = False):
        self.use_llm = use_llm
        self.retriever = Retriever()
        print("Caricamento risultati ABSA precalcolati...")
        self.absa_results = pd.read_parquet(ABSA_RESULTS_FILE)
        print("  Pipeline pronta.\n")

    def ask(self, query: str, k: int = TOP_K) -> str:
        """
        Query in linguaggio naturale → risposta.

        Flusso:
          1. Fuzzy match del ristorante nella query
          2. Retrieval frasi rilevanti (cosine similarity FAISS)
          3. Lookup risultati ABSA pre-calcolati
          4. Aggregazione per aspetto
          5. Risposta: template (veloce) o LLM (prosa naturale)
        """
        # Step 1
        business_id, restaurant_name = self.retriever.find_restaurant(query)
        if business_id is None:
            return (
                "Non ho trovato nessun ristorante corrispondente alla tua query.\n"
                f"Ristoranti disponibili: {', '.join(self.retriever.list_restaurants())}"
            )

        # Step 2
        retrieved = self.retriever.search(business_id, query, k=k)
        if retrieved.empty:
            return f"Nessuna recensione trovata per {restaurant_name}."

        # Step 3 + 4
        summary = aggregate(retrieved, self.absa_results)

        # Step 5
        if self.use_llm:
            from src.llm_responder import render
            return render(restaurant_name, summary, n_sentences_retrieved=len(retrieved), query=query)
        else:
            from src.responder import render
            return render(restaurant_name, summary, n_sentences_retrieved=len(retrieved))

    def list_restaurants(self) -> list[str]:
        return self.retriever.list_restaurants()
