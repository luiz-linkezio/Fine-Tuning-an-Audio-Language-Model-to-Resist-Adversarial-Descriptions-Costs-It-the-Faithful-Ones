"""Closed answer sets and candidate scoring.

Answer sets per task:
    AQA: yes, no
    SER: sad, happy, fearful, angry, surprised, disgusted, neutral
    VSC: Laughter, Sigh, Cough, Throat clearing, Sneeze, Sniff

Several answers span more than one token, and in VSC "Sigh" and "Sneeze" share their
first token, so first-token logits are not enough. Each candidate is scored by the sum of
its token log-probabilities given the prompt (teacher forcing on top of the prompt KV
cache), then normalised over the answer set. The candidate order is fixed here and saved
in the run manifest so that score columns can be decoded later.
"""
