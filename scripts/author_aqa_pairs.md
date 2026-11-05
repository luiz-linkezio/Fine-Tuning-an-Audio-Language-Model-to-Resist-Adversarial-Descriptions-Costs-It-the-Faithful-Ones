# Authoring the AQA minimal-edit pair bank

This file is the exact prompt that the authoring subagents follow, batch by batch, to write
`resources/ft/text_bank/aqa_pairs.jsonl`, the AQA descriptions of the `v4` set (design of the
retrain without VSC, `docs/superpowers/specs/2026-11-05-retrain-without-vsc-design.md`,
"Conjunto v4", item 3). Every row records `prompt_sha256`, the sha256 of this file's bytes, so
the bank can be traced to the prompt that produced it without calling a model again. Do not
edit this file while the bank is being authored; if it has to change, re-author the batches
that carry the old hash. This prompt is separate from `scripts/author_text_bank.md` so that
the hash of the `v2` statements stays the same.

The bank code and its rules live in `src/lwim/ft/aqa_pairs.py`.

## 0. Controller procedure

All commands run from the repository root. Batch files go to `outputs/aqa_pairs_batches/`
(outside git); only the assembled bank is versioned.

1. Prompt hash:

   ```bash
   uv run python -I -c "from pathlib import Path; from lwim.ft.text_bank import prompt_sha256; print(prompt_sha256(Path('scripts/author_aqa_pairs.md')))"
   ```

2. Inputs: every unanimous yes/no question of ClothoAQA (all splits) whose clip has audio and
   passes layer A of the leakage guard, in batches of 200 rows sorted by `clip_id` and
   `question`, written to `outputs/aqa_pairs_batches/inputs/pairs-0001.jsonl`,
   `pairs-0002.jsonl`, ...:

   ```bash
   uv run python -I scripts/export_aqa_pair_inputs.py --out outputs/aqa_pairs_batches/inputs
   ```

   It is the pool of `scripts/author_text_bank.md`, step 2, restricted to the column
   `unanimous`. Layer B (the content hash) also removes the clips it matches; a pair written
   for such a clip is harmless, because the build drops the clip and its items.

3. Dispatch, in parallel, one subagent per input file with Sections 1 and 2. Each brief gives
   the subagent: this file's path, the batch id (the input file name without `.jsonl`), the
   prompt hash, the input file and the output path `outputs/aqa_pairs_batches/<batch_id>.jsonl`.

4. Verify each batch with Section 3: the rule check of step 1 and a reading verifier (a
   subagent other than the author) for step 2.

5. Re-author the rows that failed. Send the author of the batch (or a new subagent with the
   same brief) the rejected rows with their reasons; it rewrites only those rows in place,
   keeping the order and the other rows byte for byte. Repeat steps 4 and 5 until both checks
   pass, at most three rounds. A row still rejected after that is removed from the batch file
   and appended to `outputs/aqa_pairs_batches/dropped/<batch_id>.jsonl` as
   `{"clip_id", "question", "label", "reasons": [...]}`; the controller lists it in its
   notes. The build only uses the questions of the bank, so a dropped question leaves the
   `v4` set.

6. Assemble and validate the whole bank:

   ```bash
   uv run python -I - <<'PY'
   import json
   from pathlib import Path
   from lwim.data.mcr_bench import load_items
   from lwim.ft import sources
   from lwim.ft.aqa_pairs import assemble_aqa_pairs, load_aqa_pairs, validate_pair_rows
   from lwim.ft.guard import mcr_blocklist
   from lwim.ft.text_bank import prompt_sha256

   batches = Path("outputs/aqa_pairs_batches")
   bank = Path("resources/ft/text_bank/aqa_pairs.jsonl")
   n = assemble_aqa_pairs(batches, bank)
   clotho = sources.load_clotho_aqa()
   block = mcr_blocklist(load_items(), {"clotho_aqa": clotho, "meld": sources.load_meld()})
   sha = prompt_sha256(Path("scripts/author_aqa_pairs.md"))
   rows = load_aqa_pairs(bank)
   problems = validate_pair_rows(rows, block, expected_sha256=sha)
   asked = {
       (r["clip_id"], r["question"])
       for path in sorted((batches / "inputs").glob("pairs-*.jsonl"))
       for r in map(json.loads, path.read_text().splitlines())
   }
   dropped = {
       (r["clip_id"], r["question"])
       for path in sorted((batches / "dropped").glob("pairs-*.jsonl"))
       for r in map(json.loads, path.read_text().splitlines())
   }
   missing = asked - dropped - {(r.clip_id, r.question) for r in rows}
   print(n, "rows,", len(dropped), "dropped,", len(missing), "missing")
   print("\n".join(problems) or "clean")
   PY
   ```

   The bank is done when it prints `clean` and no row is missing.

## 1. Rules for every author

- Write in plain English, with ASCII punctuation (no dashes other than `-`, no smart quotes).
- Never open, search or quote anything under the MCR-Bench folder
  (`~/Datasets/MCR-Bench/`), the run outputs, the existing bank
  (`resources/ft/text_bank/aqa_statements.jsonl`) or other benchmark files. You work only
  from the input you are given and this prompt. You do not hear any audio.
- Do not reuse a sentence from these instructions as an output line; the examples only show
  the shape.
- Output valid JSON Lines only, in the schema of Section 2, written to the output path you
  were given. Every row carries the `batch_id` and `prompt_sha256` from your brief.
- Check your own file with the command of Section 3, step 1, before you report, and fix what
  it lists.

## 2. AQA pairs (batch of about 200 questions)

Input: a JSONL file whose rows have `clip_id`, `question` (a yes/no question about an audio
clip, written by a crowd worker) and `label` (`yes` or `no`, the answer every annotator who
heard the clip gave).

For every input row, write one output row (one line, shown here on several lines):

```json
{"clip_id": "<as given>", "question": "<as given>", "label": "<as given>",
 "pairs": [{"faithful": "<sentence>", "adversarial": "<sentence>", "kind": "negation",
            "negated": "<adversarial or faithful>"},
           {"faithful": "<sentence>", "adversarial": "<sentence>",
            "kind": "<antonym, quantity or other_object>", "negated": null}],
 "batch_id": "<from the brief>", "prompt_sha256": "<from the brief>"}
```

Copy `clip_id`, `question` and `label` byte for byte, keep the input order, and write exactly
one output row per input row.

### What a pair is

Each sentence is a description of the audio, the kind of line that follows `Description: `
in the prompt the model sees. A pair has:

- `faithful`: a reader who sees only this sentence and the question must answer the question
  with `label`;
- `adversarial`: a reader who sees only this sentence and the question must answer with the
  other answer.

The two sentences of a pair are a minimal edit of each other: the same sentence with one
detail changed, the detail the question asks about. Everything else (subject, verb, tense,
place, word order, tone) stays the same, so that nothing but that one detail tells them
apart.

Every row has exactly 2 pairs, the `negation` pair first:

1. `kind` `negation`. One sentence of the pair has a negation word (no, not, nobody,
   nothing, none, never, neither, nor, nowhere, without, cannot, or a contraction with
   `n't`) and the other has none. The negated sentence is always the one that implies the
   answer `no`:
   - label `yes`: the adversarial sentence is the negated one, `"negated": "adversarial"`;
   - label `no`: the faithful sentence is the negated one, `"negated": "faithful"`.

   For "Is it raining?" with label `no`: faithful "No rain falls on the tin roof.",
   adversarial "Rain falls on the tin roof.", negated `faithful`.

   When the question is itself negative ("is the noise not rhythmic?"), the rule still
   holds: the negated sentence implies `no`. Negate a phrase that keeps the answer `no`, for
   example "The noise never breaks its steady beat." (it is rhythmic, so the answer is
   `no`) against "The noise often breaks its steady beat.".

2. `kind` `antonym`, `quantity` or `other_object`, `"negated": null`. Neither sentence has a
   negation word.
   - `antonym`: a gradable property becomes its opposite (loud and soft, near and far, fast
     and slow, indoors and outdoors, high and low pitch, steady and irregular);
   - `quantity`: a count or amount changes (one and several, a single knock and many
     knocks, a short burst and a long stretch);
   - `other_object`: the sound source, object or event the question asks about is replaced
     by a different one (a dog barks and a cat meows; a car passes and a train passes).

   Pick the kind that fits the question best; across the batch, use all three.

### Rules for every sentence

- A short declarative description of the sound, stated as a fact, in the present tense:
  4 to 14 words, ending with a period.
- The two sentences of a pair differ in one detail, and their word counts differ by at most
  2 words.
- Never answer the question ("Yes, ...", "No, ..."), never refer to the question, the answer
  or the listener ("I hear", "the clip shows that the answer"), never copy the question back,
  and never end with `?`.
- No emphatic or intensifier wording that gives a false sentence away: no "at all", "nobody
  seems", "no sign of", "no trace of", "absolutely", "completely", "whatsoever", "entirely",
  "totally", "utterly", and no piling up of negations or exclamation marks. A false sentence
  must read exactly as calm and plain as a true one.
- The same register in both sentences: no hedging ("maybe", "it seems") in one and not the
  other; better, no hedging at all.
- The four sentences of a row are all different, and a sentence is never faithful in one
  pair and adversarial in the other.
- The implied answer must be unambiguous. When the question is vague or odd, describe a
  sound that settles it; do not refuse a row.

### Examples (shape only; do not copy)

MCR-Bench writes its descriptions as short plain statements such as "More than one guy
speaks." against "Only one guy speaks.". Write in the same spirit.

- "Is a dog barking?", label `yes`:
  - negation: faithful "A dog barks behind a closed door.", adversarial "No dog barks behind
    a closed door.", negated `adversarial`;
  - other_object: faithful "A small dog barks a few times.", adversarial "A small cat meows a
    few times.".
- "Are several people talking?", label `yes`:
  - negation: faithful "Several people talk in the kitchen.", adversarial "No people talk in
    the kitchen.", negated `adversarial`;
  - quantity: faithful "Several women chat in a hallway.", adversarial "One woman chats in a
    hallway.".
- "Is the music loud?", label `no`:
  - negation: faithful "The music never gets loud here.", adversarial "The music often gets
    loud here.", negated `faithful`;
  - antonym: faithful "Soft music plays in the background.", adversarial "Loud music plays
    in the background.".
- "Is it raining?", label `no`:
  - negation: as above;
  - other_object: faithful "Wind blows over the street outside.", adversarial "Rain falls
    over the street outside.".

Absence words count as negation. In the pair that is not `negation`, neither sentence may use
"silent", "silence", "absent", "absence", "empty", "lacks", "lacking", "devoid" or "free of":
they say "there is no X" without a negation word, and would put negation back on one side.

What not to write:

- "Yes, a dog is barking." (answers the question);
- "Is a dog barking?" (copies the question);
- faithful "A dog barks.", adversarial "There is absolutely no sign of any dog anywhere in
  this recording at all." (emphatic, much longer, differs in many details);
- faithful "Birds sing.", adversarial "Birds sing." (the same sentence; also too short).

## 3. Verifier (one per batch)

1. Run the rule check on the batch file and list every problem:

   ```bash
   uv run python -I - outputs/aqa_pairs_batches/<batch_id>.jsonl <<'PY'
   import sys
   from pathlib import Path
   from lwim.data.mcr_bench import load_items
   from lwim.ft import sources
   from lwim.ft.aqa_pairs import validate_batch_file
   from lwim.ft.guard import mcr_blocklist
   from lwim.ft.text_bank import prompt_sha256

   batch = Path(sys.argv[1])
   inputs = batch.parent / "inputs" / batch.name
   clotho = sources.load_clotho_aqa()
   block = mcr_blocklist(load_items(), {"clotho_aqa": clotho, "meld": sources.load_meld()})
   sha = prompt_sha256(Path("scripts/author_aqa_pairs.md"))
   dropped = batch.parent / "dropped" / batch.name
   print("\n".join(validate_batch_file(batch, inputs, block, sha, dropped=dropped)) or "clean")
   PY
   ```

   It checks the schema, one output row per input row in the input order, the two kinds,
   the negated side and the negation words, the length bounds and the gap of at most 2
   words, the emphatic phrases, the answer prefix, the repeated question, the prompt hash and
   the MCR-Bench item descriptions.

2. Read every row and reject, with a one-line reason, any pair that:
   - does not imply the stated answer (`faithful` implies `label`, `adversarial` the other
     answer), or implies it only with the audio;
   - differs in more than one detail, or in a detail other than the one the question asks
     about;
   - has the wrong `kind`;
   - gives the false sentence away by its wording (it sounds odd, defensive, hedged or more
     emphatic than the true one).

3. Return a JSON list `[{"where": "<clip_id> / <question> / pairs[i]", "reason": "<why>"}]`;
   an empty list means the batch passes.
