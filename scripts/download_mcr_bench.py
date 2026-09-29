"""Download and extract MCR-Bench into `data/raw/MCR-Bench/`.

Fetches `MCR-Bench.zip` (Google Drive id 1nXJCx8Neqdm0WMfe9Uq6sX2bvk_3FWUG, about 1.16 GB),
skips `__MACOSX/` and `.DS_Store` entries, and runs the dataset validation from
`lwim.data.mcr_bench`.

Usage:
    python scripts/download_mcr_bench.py [--out data/raw]
"""
