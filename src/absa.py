"""
absa.py — Sentiment Analysis multilingue con BERT multilingue.

Modello: nlptown/bert-base-multilingual-uncased-sentiment
  - Supporta italiano (e altre 5 lingue: EN, DE, FR, ES, NL)
  - Output: da 1 a 5 stelle
  - Noi convertiamo: 1-2 stelle → negativo, 3 → neutro, 4-5 → positivo

Come si integra con ABSA:
  Il modello analizza il sentiment di una frase intera.
  L'aspetto (cibo, servizio, ecc.) viene identificato PRIMA
  tramite il lessico in config.py — il modello poi dice se
  quella frase è positiva o negativa riguardo a quell'aspetto.

Perché questo modello?
  - Stabile e ben testato su Python 3.13
  - Addestrato su recensioni reali (perfetto per il nostro caso d'uso)
  - Supporta l'italiano nativamente
  - Nessuna dipendenza problematica
"""

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.config import ABSA_MODEL


def stars_to_polarity(star_label: str) -> str:
    """
    Converte l'output del modello (1-5 stelle) in polarità.

    Il modello restituisce label tipo "1 star", "2 stars", ecc.
    Noi mappiamo:
      1-2 stelle → negative  (recensione negativa)
      3 stelle   → neutral   (recensione mista)
      4-5 stelle → positive  (recensione positiva)
    """
    stars = int(star_label.split()[0])
    if stars <= 2:
        return "negative"
    elif stars == 3:
        return "neutral"
    else:
        return "positive"


class ABSAAnalyzer:
    def __init__(self):
        print(f"Caricamento modello sentiment ({ABSA_MODEL})...")
        self.tokenizer = AutoTokenizer.from_pretrained(ABSA_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(ABSA_MODEL)
        self.model.eval()
        # Le label del modello: ["1 star", "2 stars", "3 stars", "4 stars", "5 stars"]
        self.id2label = self.model.config.id2label
        print("  Modello pronto.")

    def predict(self, sentence: str, aspect: str = None) -> dict:
        """
        Predice il sentiment di una frase.

        'aspect' è ignorato dal modello ma mantenuto per compatibilità
        con il resto della pipeline (viene usato solo dal lessico
        in run_absa.py per decidere QUALI frasi analizzare).

        Restituisce:
          {
            "polarity":   "positive" | "neutral" | "negative",
            "confidence": float tra 0 e 1,
            "scores":     {"positive": ..., "neutral": ..., "negative": ...}
          }
        """
        inputs = self.tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        )

        with torch.no_grad():
            logits = self.model(**inputs).logits

        probs = F.softmax(logits, dim=-1)[0]
        pred_idx = probs.argmax().item()
        star_label = self.id2label[pred_idx]
        polarity = stars_to_polarity(star_label)

        # Raggruppa le probabilità per polarità
        pos_score = (probs[3] + probs[4]).item()   # 4 e 5 stelle
        neu_score = probs[2].item()                 # 3 stelle
        neg_score = (probs[0] + probs[1]).item()   # 1 e 2 stelle

        score_map = {"positive": pos_score, "neutral": neu_score, "negative": neg_score}
        confidence = score_map[polarity]

        return {
            "polarity":   polarity,
            "confidence": confidence,
            "scores":     score_map
        }

    def predict_batch(self, pairs: list) -> list:
        """Versione batch: lista di (sentence, aspect) → lista di risultati."""
        results = []
        for sentence, aspect in pairs:
            results.append(self.predict(sentence, aspect))
        return results
