# Restaurant Review Agent — ABSA + RAG

Agente conversazionale che risponde a domande sui ristoranti italiani analizzando recensioni reali con **Aspect-Based Sentiment Analysis (ABSA)** e **Retrieval-Augmented Generation (RAG)**.

**Studente**: Federico Manfre  
**Corso**: Data Mining and Text Analytics — Prof. Alessandro Bruno, IULM 2025/2026

---

## Demo

```
Tu: Com'è il cibo da Trattoria da Mario?

=======================================================
  Trattoria da Mario
  (analizzate 18 frasi da recensioni reali)
=======================================================

🍽️  Cibo
  Sentiment: ✅ per lo più positivo (78.6% positivo, 7.1% negativo, su 14 menzioni)
  Cosa dicono di buono:
    + "La pasta è fatta a mano ed è semplicemente deliziosa, si sente la qualità."
    + "Il risotto era cremoso e perfettamente condito, uno dei migliori che abbia mai mangiato."
  Critiche:
    - "Il dolce era nella media, niente di speciale."

=======================================================
ℹ️  Le citazioni sono frasi reali dalle recensioni. Nessuna risposta è generata o inventata.
```

---

## Architettura della pipeline

```
Query utente ("Com'è il cibo da Trattoria da Mario?")
        │
        ▼
[1] QUERY UNDERSTANDING     ← fuzzy match del nome ristorante (rapidfuzz)
        │
        ▼
[2] RETRIEVAL               ← embedding query + cosine similarity su FAISS
        │                      → top-20 frasi più rilevanti
        ▼
[3] ABSA LOOKUP             ← risultati pre-calcolati (BERT multilingue)
        │                      → polarità per ogni (frase, aspetto)
        ▼
[4] AGGREGATION             ← group by aspetto → % pos/neg/neu + citazioni
        │
        ▼
[5] RESPONSE                ← template deterministico (no LLM, no allucinazioni)
```

Ogni stadio è ispezionabile e difendibile. La risposta è completamente tracciabile alle recensioni originali.

---

## Stack tecnologico

| Componente | Libreria/Modello | Motivazione |
|---|---|---|
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` | Supporto nativo italiano, 50+ lingue |
| Retrieval | FAISS `IndexFlatIP` | Cosine similarity efficiente su CPU |
| Fuzzy match | rapidfuzz | Tollerante a errori di battitura nel nome |
| Segmentazione | NLTK `sent_tokenize` | Split affidabile delle recensioni in frasi |
| Sentiment | `nlptown/bert-base-multilingual-uncased-sentiment` | Addestrato su recensioni reali, supporta italiano |
| Aggregazione | pandas | Trasparente e ispezionabile |
| Risposta | Template deterministico | Zero allucinazioni, provenance garantita |

---

## Quickstart

### Prerequisiti
- Python 3.10+ installato
- ~2 GB di spazio libero su disco

### Installazione e primo avvio

```bash
# 1. Clona il repo
git clone https://github.com/TUO_USERNAME/restaurant-absa-agent.git
cd restaurant-absa-agent

# 2. Crea ambiente virtuale e installa dipendenze (una volta sola)
python -m venv absa
absa\Scripts\activate        # Windows
pip install -r requirements.txt

# 3. Build indice embedding (una volta sola, < 1 min)
python scripts/build_index.py

# 4. Pre-calcola ABSA (una volta sola, 2-5 min su CPU)
python scripts/run_absa.py

# 5. Avvia l'agente
python scripts/run_agent.py
```

### Comandi disponibili nell'agente

```
:restaurants   → mostra i ristoranti disponibili
:help          → mostra i comandi
:quit          → esci
```

---

## Dataset

Il progetto usa un **dataset di esempio** con 5 ristoranti italiani e 75 recensioni in italiano, costruite per coprire tutti gli aspetti analizzati.

| Ristorante | Città |
|---|---|
| Trattoria da Mario | Roma |
| Pizzeria Bella Napoli | Napoli |
| Osteria del Porto | Genova |
| Ristorante Borghese | Milano |
| Trattoria La Nonna | Firenze |

La pipeline è identica a quella che si userebbe su un dataset reale (es. TripAdvisor, Google Reviews): basta sostituire `data/sample_reviews.json` con dati reali nello stesso formato JSON.

---

## Aspetti analizzati

Il lessico degli aspetti è definito in `src/config.py` ed è completamente trasparente:

- **cibo**: cibo, piatto, pasta, pizza, risotto, chef, cucina, sapore, ...
- **servizio**: servizio, cameriere, personale, attesa, gentile, scortese, ...
- **atmosfera**: atmosfera, ambiente, rumoroso, tranquillo, elegante, accogliente, ...
- **prezzo**: prezzo, caro, economico, conveniente, valore, spendere, ...

---

## Struttura del repository

```
restaurant-absa-agent/
├── data/
│   ├── sample_reviews.json         ← dataset di esempio (75 recensioni italiane)
│   └── processed/                  ← generato dagli script (gitignored)
├── src/
│   ├── config.py                   ← costanti, percorsi e lessico aspetti
│   ├── preprocessing.py            ← segmentazione recensioni in frasi (NLTK)
│   ├── retriever.py                ← fuzzy match + ricerca FAISS
│   ├── absa.py                     ← wrapper BERT sentiment multilingue
│   ├── aggregator.py               ← aggregazione risultati per aspetto
│   ├── responder.py                ← generazione risposta template
│   └── pipeline.py                 ← orchestrazione end-to-end
├── scripts/
│   ├── build_index.py              ← calcola embedding + FAISS (run once)
│   ├── run_absa.py                 ← pre-calcola sentiment (run once)
│   └── run_agent.py                ← CLI interattiva
├── requirements.txt
├── LICENSE
└── ACKNOWLEDGMENTS
```

---

## Scelte progettuali

**Perché ABSA + RAG invece di un LLM end-to-end?**  
Un LLM end-to-end (es. dare tutte le recensioni a GPT-4) sarebbe una black box: non sapremmo quale recensione supporta quale claim. Il nostro approccio garantisce *provenance*: ogni sentiment è ancorato a una frase specifica e tracciabile.

**Perché il lessico statico per gli aspetti?**  
Chiarezza e ripetibilità: possiamo spiegare esattamente perché una frase è associata a un aspetto. È una scelta progettuale difendibile e trasparente.

**Perché template e non LLM per la risposta finale?**  
Determinismo: la risposta è identica a parità di input. Zero allucinazioni. Ogni claim è ancorato a una citazione reale estratta dalle recensioni.

**Perché pre-calcolare i risultati ABSA?**  
Per la demo: il modello BERT impiega ~1 secondo per frase. Pre-calcolando tutto offline, l'agente risponde in <1 secondo durante l'utilizzo.

---

## Limitazioni note

- Il lessico degli aspetti è fisso — non cattura aspetti inusuali (es. "parcheggio", "menu bambini")
- Il modello BERT tende a sbagliare su frasi sarcastiche o doppie negazioni
- Dataset di esempio ridotto: con più recensioni i risultati aggregati sono più stabili

---

## Modelli e librerie

- [nlptown/bert-base-multilingual-uncased-sentiment](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment)
- [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
- [FAISS](https://github.com/facebookresearch/faiss) — Facebook AI Research
- [sentence-transformers](https://www.sbert.net/), [transformers](https://huggingface.co/docs/transformers), [rapidfuzz](https://github.com/maxbachmann/RapidFuzz), [NLTK](https://www.nltk.org/)
