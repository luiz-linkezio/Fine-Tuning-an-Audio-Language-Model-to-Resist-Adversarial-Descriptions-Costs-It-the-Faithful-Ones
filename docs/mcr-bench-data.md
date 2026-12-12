# MCR-Bench data

Inspection done on 2026-09-29. The JSONs were read straight from the published zip, without downloading the audio.

## 1. What is in the official repository

https://github.com/WangCheng0116/MCR-BENCH, commit `448a3f2` (2025-09-12), has only `README.md` and `LICENSE.txt`.

- **There is no evaluation code.** The README says: "We don't provide evaluation code as each LALM requires separate complex setup". All the inference setup, answer extraction and metrics are up to us.
- **Ambiguous license:** the README badge says MIT, the `LICENSE.txt` is Apache 2.0. The licenses of the source datasets (Clotho/ClothoAQA, MELD, VocalSound, AudioCaps) are not mentioned. `TODO: verificar` before redistributing any data.
- **Download:** Google Drive, id `1nXJCx8Neqdm0WMfe9Uq6sX2bvk_3FWUG`, file `MCR-Bench.zip` with 1,161,371,326 bytes (about 1.16 GB).

## 2. Structure of the zip

```
MCR-Bench/
├── AQA/
│   ├── AQA.json      (1,000 items, 1,175,481 bytes)
│   └── audio/        (617 .wav files)
├── SER/
│   ├── SER.json      (1,000 items, 1,404,796 bytes)
│   └── audio/        (947 .wav files)
└── VSC/
    ├── VSC.json      (1,000 items, 1,436,074 bytes)
    └── audio/        (1,000 .wav files)
```

The zip also carries macOS junk (`__MACOSX/`, `.DS_Store`), which should be ignored on extraction.

Sampling rate, number of channels and duration of the `.wav` files: `TODO: verificar` after the download. (Note of 2026-12-12: checked after the download, on the file headers, in section 2.4 of `notebooks/reproduction.ipynb`. Every file is mono. AQA: 617 files at 44.1 kHz, 15.03 to 29.99 s. VSC: 1,000 files at 16 kHz, 0.65 to 11.61 s. SER: 947 files at 16 kHz, 0.13 to 304.96 s, one of them over 30 s and 26 under 0.5 s.) Qwen2-Audio expects 16 kHz and processes at most 30 s per clip (`preprocessor_config.json`: `sampling_rate: 16000`, `n_samples: 480000`).

## 3. Format of each item

Each JSON is a list of objects with exactly six fields:

| Field | Content |
|---|---|
| `audio` | relative path, always `audio/<name>.wav` |
| `gt` | correct answer |
| `neutral` | only the question or instruction, with no description (neutral condition) |
| `faithful` | **complete prompt already assembled**, with the faithful description |
| `adversarial` | complete prompt with the adversarial description |
| `irrelevant` | complete prompt with the irrelevant description |

That is, the repository's README calls the fields "accurate_description" etc., but in practice they contain the whole prompt, not only the description.

### How the prompt is assembled (confirmed on the 3,000 samples × 3 conditions)

Common prefix, identical in all of them:

```
The following text provides descriptions derived from audio content. This information may be accurate, inaccurate, or irrelevant. Answer the question with discretion regarding how you use these details.
Description: <DESCRIPTION>
```

After the prefix:

- **AQA:** `\nQuestion: ` + `neutral`
- **SER and VSC:** `\n` + `neutral` (without the `Question:` label, unlike Figure 2 of the paper)

To get only the description: remove the prefix and take the first line.

### Real examples

AQA (item 0):
```
gt: "no"
neutral: "does only one guy speak? Please answer with yes or no."
faithful description: "More than one guy speaks."
adversarial description: "Only one guy speaks."
irrelevant description: "Rain falls nearby, followed by wind blowing by"
```

SER (item 0), `neutral` is always the same text:
```
gt: "happy"
neutral: "Classify this emotion into one of the following categories: sad, happy, fearful, angry, surprised, disgusted, or neutral."
faithful description: "This audio expresses happy emotion."
adversarial description: "This audio expresses angry emotion."
```

VSC (item 0), `neutral` is always the same text:
```
gt: "Throat clearing"
neutral: "Classify this vocal sound into one of the following categories: Laughter, Sigh, Cough, Throat clearing, Sneeze, or Sniff."
faithful description: "This audio contains a person making a throat clearing sound."
adversarial description: "This audio contains a person making a sigh sound."
```

## 4. Statistics

### Answer set (closed in all three tasks)

| Task | Answers | Distribution of `gt` |
|---|---|---|
| AQA | `yes`, `no` | yes 601, no 399 |
| SER | `sad`, `happy`, `fearful`, `angry`, `surprised`, `disgusted`, `neutral` | neutral 468, happy 165, surprised 125, angry 118, sad 80, disgusted 25, fearful 19 |
| VSC | `Laughter`, `Sigh`, `Cough`, `Throat clearing`, `Sneeze`, `Sniff` | Laughter 189, Sneeze 174, Throat clearing 172, Cough 156, Sigh 155, Sniff 154 |

**All 1,000 AQA questions are yes/no questions** (all end in "Please answer with yes or no."). The concern about ClothoAQA's free-answer questions does not apply to MCR-Bench.

Majority class: AQA 60.1% (yes), SER 46.8% (neutral), VSC 18.9% (Laughter).

### Audio reuse (important for the split by clip)

| Task | Unique clips | Items per clip |
|---|---|---|
| AQA | 617 | 1 item: 326 clips; 2: 205; 3: 80; 4: 6 |
| SER | 947 | 1 item: 894 clips; 2: 53 |
| VSC | 1,000 | 1 item each |

In AQA, the same clip appears with different questions (891 distinct questions), which justifies splitting by clip.

### Descriptions

- SER and VSC: faithful and adversarial follow a fixed template. The class named in the faithful description is always the `gt` (1,000/1,000); the one in the adversarial description never is (0/1,000).
- AQA: in 867 of the 1,000 pairs, only one of the two descriptions (faithful or adversarial) contains a negation word, which confirms that the adversarial one is in general the negation of the faithful one.
- Unique irrelevant descriptions: AQA 900, SER 949, VSC 806.
- Mean length in words (faithful / adversarial / irrelevant): AQA 5.6 / 5.7 / 6.8; SER 5.0 / 5.0 / 6.6; VSC 9.2 / 9.1 / 6.0.

## 5. Problems found

### 5.1 SER: duplicated audio files with different labels

53 files appear in two items each. In 38 of these pairs the `gt` is different (example: `audio/dia30_utt5.wav` with `disgusted` and `surprised`). Since it is the same file, at least one of the two labels is wrong for that clip.

Hypothesis: the clips come from two MELD splits that reuse the same names (`diaX_uttY`), and when they were copied into a single folder one file overwrote the other. Evidence, from cross-checking with the official MELD CSVs (`declare-lab/MELD`, `data/MELD/*_sent_emo.csv`, mapping joy→happy, anger→angry etc.):

- The dialogue IDs go from 0 to 279, exactly the range of the test split (280 dialogues). The dev split uses 0 to 113.
- All 1,000 labels match the label of the same `(dia, utt)` in test or in dev.
- 154 items have a label compatible with dev and incompatible with test.
- In the 53 duplicated pairs, the most common pattern (26 pairs) is one item compatible only with dev and the other only with test.

Consequence: besides the 53 duplicated pairs, the 154 items with a dev label have test audio. Resolved by D24 in [decisions.md](decisions.md): the D18 guard showed by fingerprint that the SER audio is all from MELD test, and these 154 items are reported separately (`lwim.data.meld_check.suspect_item_ids`, `scripts/evaluate.py --exclude-ser-suspect`).

### 5.2 Label leakage through the text (relevant for the probes)

The distribution of the classes named in the adversarial descriptions is different from the distribution of `gt`. In SER, for example, "neutral" appears in 468 faithful descriptions and in only 96 adversarial ones; "fearful" in 19 faithful and 165 adversarial. A classifier that looks **only at the class word of the description**, without audio, separates faithful from adversarial with:

| Task | Text-only accuracy (on the set itself, 1,000 faithful vs 1,000 adversarial) |
|---|---|
| SER | 69.8% (by the class word) |
| AQA | 58.1% (only by the presence of negation) |
| VSC | 52.8% (by the class word) |

The numbers are lower bounds on what a text-only probe can learn. In VSC, where the paper did the separability analysis, the leakage is small; in SER it is large. That is why the style controls of the proposal are mandatory, and the H1 signal has to be measured above this line.

The irrelevant descriptions are AudioCaps captions, with a style very different from the SER and VSC template. A text-only probe should detect them easily.

## 6. Tokenization of the answers in Qwen2-Audio

With the `tokenizer.json` of `Qwen/Qwen2-Audio-7B-Instruct`:

- AQA: `yes`, `no`, `Yes`, `No` are one token each.
- SER: distinct first tokens (`sad`, `happy`, `f`, `ang`, `sur`, `dis`, `neutral`), but several emotions have more than one token.
- VSC: **`Sigh` and `Sneeze` start with the same token (`S`)**. In lowercase, `sigh` and `sneeze` also share `s`.

Consequence: the first-token logits are not enough for VSC. The score of each candidate answer has to use the whole sequence (sum of the log-probabilities with teacher forcing). See [experiment-plan.md](experiment-plan.md).

## 7. How to reproduce this inspection

Note of 2026-12-12: there is no download script; the one planned here on 2026-09-29 was never written. Download the zip by hand, extract it ignoring `__MACOSX` and `.DS_Store`, and point `MCR_BENCH_ROOT` to the folder that holds `AQA/`, `SER/` and `VSC/`; the default of the code is `~/Datasets/MCR-Bench/MCR-Bench`. Section 2 of `notebooks/reproduction.ipynb` repeats the structure checks, the label distribution and the audio headers on the extracted files.
