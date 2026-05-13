"""
run_agent.py — Agente conversazionale interattivo (CLI).

All'avvio chiede se usare la modalità veloce (template) o LLM (llama3.2).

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

Esempi di domande:
  "Com'è il cibo da Trattoria da Mario?"
  "Il servizio da Pizzeria Bella Napoli è buono?"
  "Quanto costa mangiare da Ristorante Borghese?"
  "Com'è l'atmosfera da Osteria del Porto?"
"""


def scegli_modalita() -> str:
    print("\n" + "="*55)
    print("  Restaurant Review Agent — ABSA + RAG")
    print("  Progetto Data Mining and Text Analytics")
    print("="*55)
    print()
    print("  Scegli la modalità di risposta:")
    print("  [1] Veloce   — risposta immediata (template)")
    print("  [2] LLM      — risposta in prosa con llama3.2 (più lenta)")
    print()

    while True:
        scelta = input("  Scelta (1/2): ").strip()
        if scelta == "1":
            return "template"
        elif scelta == "2":
            return "llm"
        else:
            print("  Inserisci 1 o 2.")


def main():
    modalita = scegli_modalita()

    print(f"\nModalità selezionata: {'Veloce (template)' if modalita == 'template' else 'LLM (llama3.2)'}")
    print("\nCaricamento pipeline...\n")

    pipeline = Pipeline(use_llm=(modalita == "llm"))

    print("Agente pronto! Fai la tua domanda.")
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
