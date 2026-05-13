"""
pipeline.py — Orchestrazione end-to-end.

Questa classe è la "facade" del sistema: mette insieme
retriever, absa, aggregator e responder in un'unica chiamata.

Uso:
    pipeline = Pipeline()
    risposta = pipeline.ask("How is the food at Lucca Ristorante?")
    print(risposta)
"""

import pandas as pd
from src.retriever  import Retriever
from src.aggregator import aggregate
from src.responder  import render
from src.config     import ABSA_RESULTS_FILE, TOP_K


class Pipeline:
    def __init__(self):
        self.retriever = Retriever()
        print("Caricamento risultati ABSA precalcolati...")
        self.absa_results = pd.read_parquet(ABSA_RESULTS_FILE)
        print("  Pipeline pronta.\n")

    def ask(self, query: str, k: int = TOP_K) -> str:
        """
        Query in linguaggio naturale → risposta strutturata.

        Flusso completo:
          1. Fuzzy match del ristorante nella query
          2. Retrieval delle frasi più rilevanti (cosine similarity)
          3. Lookup risultati ABSA dalle cache precalcolate
          4. Aggregazione per aspetto
          5. Rendering della risposta
        """
        # Step 1: trova il ristorante
        business_id, restaurant_name = self.retriever.find_restaurant(query)
        if business_id is None:
            return (
                "Non ho trovato nessun ristorante corrispondente alla tua query.\n"
                f"Ristoranti disponibili: {', '.join(self.retriever.list_restaurants())}"
            )

        # Step 2: retrieval delle frasi pertinenti
        retrieved = self.retriever.search(business_id, query, k=k)
        if retrieved.empty:
            return f"Nessuna recensione trovata per {restaurant_name}."

        # Step 3 + 4: aggregazione ABSA (usa risultati precalcolati)
        summary = aggregate(retrieved, self.absa_results)

        # Step 5: rendering
        response = render(restaurant_name, summary, n_sentences_retrieved=len(retrieved))
        return response

    def list_restaurants(self) -> list[str]:
        return self.retriever.list_restaurants()
