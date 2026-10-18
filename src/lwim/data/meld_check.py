"""Consistency check for the SER subset against the original MELD annotations.

The SER audio files are named `diaX_uttY.wav`. Dialogue ids span 0-279 (MELD test) and
all labels match either MELD test or MELD dev, and 53 files appear twice, 38 of them with
different labels. This module compares each item's label and audio duration with the
official MELD CSVs (`StartTime`/`EndTime`) to flag items whose audio probably belongs to
a different utterance. See decision P03 in `docs/decisoes.md`.
"""
