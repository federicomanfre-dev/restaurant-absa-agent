"""
run_agent.py — Agente conversazionale interattivo (CLI).

Avvia una sessione interattiva in cui puoi fare domande sui ristoranti
in linguaggio naturale.

Uso:
    python scripts/run_agent.py

Comandi speciali:
    :restaurants  — mostra la lista dei ristoranti disponibili
    :help         — mostra questo messaggio
    :quit         — esci
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import Pipeline


HELP_TEXT = """
Comandi disponibili:
  :restaurants  — lista dei ristoranti nel dataset
  :help         — mostra questo messaggio
  :quit         — esci

Esempi di query:
  "How is the food at Lucca Ristorante?"
  "Tell me about the service at Pho Saigon"
  "Is Taco Fiesta expensive?"
  "What do people say about Sushi Palace?"
"""


def main():
    print("\n" + "="*55)
    print("  Restaurant Review Agent — ABSA + RAG")
    print("  Progetto Data Mining and Text Analytics")
    print("="*55)
    print("\nCaricamento pipeline (potrebbe richiedere qualche secondo)...\n")

    pipeline = Pipeline()

    print("Agente pronto! Scrivi la tua domanda in inglese.")
    print("Digita ':help' per i comandi disponibili.\n")

    while True:
        try:
            query = input("Tu: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nArrivederci!")
            break

        if not query:
            continue

        if query == ":quit":
            print("Arrivederci!")
            break
        elif query == ":help":
            print(HELP_TEXT)
        elif query == ":restaurants":
            names = pipeline.list_restaurants()
            print("\nRistoranti disponibili:")
            for name in names:
                print(f"  • {name}")
            print()
        else:
            response = pipeline.ask(query)
            print(response)
            print()


if __name__ == "__main__":
    main()
