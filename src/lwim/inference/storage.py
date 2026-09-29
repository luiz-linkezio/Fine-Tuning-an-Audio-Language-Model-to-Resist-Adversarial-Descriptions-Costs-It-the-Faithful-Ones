"""Run storage layout.

    outputs/runs/<run_id>/manifest.json
    outputs/runs/<run_id>/<task>/<condition>/records.jsonl   one JSON object per item
    outputs/runs/<run_id>/<task>/<condition>/scores.npy      float32 [n_items, n_answers]
    outputs/runs/<run_id>/<task>/<condition>/hidden.npy      float16 [n_items, n_layers + 1, d]

Rows of the three files are aligned by position. Provides writers that append in shards
during inference and readers that memory-map the arrays for offline analysis.
The full format is documented in `docs/plano-experimentos.md`.
"""
