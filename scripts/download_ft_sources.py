"""Download the fine-tuning training sources into `SOURCES_ROOT/<source>/`.

Sources (see docs/superpowers/specs/2026-10-28-adversarial-finetuning-design.md, Section 5.2):

* clotho_aqa: Zenodo record 6473207 (audio_files.zip, the split CSVs, the metadata CSV, LICENSE.txt).
* meld: HF dataset ajyy/MELD_audio (archive/{train,dev,test}.tar.gz, 16 kHz FLAC) plus the
  official MELD CSVs from the declare-lab/MELD GitHub repository.
* vocalsound: the 16 kHz zip linked from the YuanGongND/vocalsound README (the zip contains
  datafiles/{tr,val,te}.json).
* audiocaps: the caption CSVs from the cdjkim/audiocaps GitHub repository.
* ravdess: Audio_Speech_Actors_01-24.zip from Zenodo record 1188976 (speech audio only, no song or
  video), candidate extra SER data.
* crema_d: the AudioWAV clips plus the label and metadata CSVs of the official
  CheyneyComputerScience/CREMA-D GitHub repository at a pinned commit, candidate extra SER data. The
  clips are Git LFS objects, fetched from media.githubusercontent.com.
* clotho_captions: Zenodo record 4783391 (Clotho v2.1), only the caption CSVs, the metadata
  CSVs and LICENSE; the audio archives are not downloaded.

Every source gets its own fresh directory. Each file is checked against the size and checksum its
host publishes (Zenodo md5, Hugging Face and GitHub LFS sha256, git blob sha1) and the run writes
`SOURCES_ROOT/<source>/DOWNLOAD.json` with the url, size, sha256, md5 and date of every file.
Archives are extracted next to the downloaded files. A finished source is skipped on re-runs.

Usage:
    uv run python -I scripts/download_ft_sources.py [--root DIR] [--only SOURCE ...] [--no-extract]
"""

import argparse
import datetime
import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lwim.ft.sources import SOURCES_ROOT

ZENODO_API = "https://zenodo.org/api/records/6473207"
CLOTHO_API = "https://zenodo.org/api/records/4783391"
CLOTHO_SPLITS = ("development", "validation", "evaluation")
CLOTHO_FILES = (
    *(f"clotho_captions_{split}.csv" for split in CLOTHO_SPLITS),
    *(f"clotho_metadata_{split}.csv" for split in CLOTHO_SPLITS),
    "LICENSE",
)
HF_REPO = "ajyy/MELD_audio"
MELD_CSV_URL = (
    "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/{split}_sent_emo.csv"
)
VOCALSOUND_URL = "https://www.dropbox.com/s/c5ace70qh1vbyzb/vs_release_16k.zip?dl=1"
AUDIOCAPS_URL = "https://raw.githubusercontent.com/cdjkim/audiocaps/master/dataset/{split}.csv"
RAVDESS_API = "https://zenodo.org/api/records/1188976"
RAVDESS_FILE = "Audio_Speech_Actors_01-24.zip"
CREMA_D_REPO = "CheyneyComputerScience/CREMA-D"
CREMA_D_API = f"https://api.github.com/repos/{CREMA_D_REPO}"
CREMA_D_RAW = f"https://raw.githubusercontent.com/{CREMA_D_REPO}/{{commit}}/{{path}}"
CREMA_D_MEDIA = f"https://media.githubusercontent.com/media/{CREMA_D_REPO}/{{commit}}/{{path}}"
CREMA_D_FILES = (  # label and metadata files next to the audio (not the raw rating logs)
    "LICENSE.txt",
    "README.md",
    "SentenceFilenames.csv",
    "VideoDemographics.csv",
    "processedResults/summaryTable.csv",
    "processedResults/tabulatedVotes.csv",
)
CHUNK = 1 << 20
BLOCK = 32 * CHUNK  # block size of the parallel download
CONNECTIONS = 8  # Zenodo serves about 0.1 to 1 MB/s per connection, so one connection takes hours
SOURCES = (
    "clotho_aqa",
    "meld",
    "vocalsound",
    "audiocaps",
    "clotho_captions",
    "ravdess",
    "crema_d",
)


def now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, dest, expected_size=None):
    """Download `url` to `dest` (resuming a `.part` file) and return the final size."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        return dest.stat().st_size
    part = dest.with_name(dest.name + ".part")
    for _ in range(3):  # a cut connection resumes from the .part file
        have = part.stat().st_size if part.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if have and response.status != 206:  # the host ignored the range
                    have = 0
                with open(part, "ab" if have else "wb") as out:
                    shutil.copyfileobj(response, out, CHUNK)
        except OSError as error:
            print(f"  interrupted ({error}); retrying", file=sys.stderr)
            continue
        if expected_size is None or part.stat().st_size == expected_size:
            break
    size = part.stat().st_size
    if expected_size is not None and size != expected_size:
        raise RuntimeError(f"{dest.name}: got {size} bytes, expected {expected_size}")
    part.rename(dest)
    return size


def fetch_blocks(url, dest, size, connections=CONNECTIONS):
    """Download a file of known size in parallel ranges, resuming from a `.blocks` ledger.

    The `.part` file is preallocated and each finished block is appended to the ledger, so an
    interrupted run only repeats the blocks that were in flight.
    """
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size == size:
        return size
    part = dest.with_name(dest.name + ".part")
    ledger = dest.with_name(dest.name + ".blocks")
    done = set(map(int, ledger.read_text().split())) if ledger.exists() else set()
    if not part.exists() or part.stat().st_size != size:
        done = set()
        with open(part, "wb") as f:
            f.truncate(size)
    blocks = [i for i in range((size + BLOCK - 1) // BLOCK) if i not in done]

    def get(index):
        lo = index * BLOCK
        hi = min(lo + BLOCK, size) - 1
        for attempt in range(8):
            try:
                request = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206:
                        raise RuntimeError(f"range request answered {response.status}")
                    data = response.read()
                if len(data) != hi - lo + 1:
                    raise OSError(f"short block {index}: {len(data)} bytes")
                with open(part, "r+b") as out:
                    out.seek(lo)
                    out.write(data)
                with open(ledger, "a") as f:
                    f.write(f"{index}\n")
                return
            except (OSError, RuntimeError) as error:
                print(f"  block {index} attempt {attempt + 1} failed: {error}", file=sys.stderr)
        raise RuntimeError(f"block {index} of {dest.name} failed 8 times")

    with ThreadPoolExecutor(connections) as pool:
        for finished, _ in enumerate(pool.map(get, blocks), 1):
            if finished % 10 == 0:
                print(f"  {finished}/{len(blocks)} blocks", flush=True)
    part.rename(dest)
    ledger.unlink()
    return size


def record(path, url, expected_md5=None, expected_sha256=None, name=None, **extra):
    """The DOWNLOAD.json entry of one file, after checking the checksum the host publishes."""
    entry = {
        "file": name or path.name,
        "url": url,
        "size": path.stat().st_size,
        "sha256": digest(path, "sha256"),
        "md5": digest(path, "md5"),
        "downloaded": now(),
        **extra,
    }
    if expected_md5 and entry["md5"] != expected_md5:
        raise RuntimeError(f"{path}: md5 {entry['md5']} != published {expected_md5}")
    if expected_sha256 and entry["sha256"] != expected_sha256:
        raise RuntimeError(f"{path}: sha256 {entry['sha256']} != published {expected_sha256}")
    entry["checksum_verified"] = "md5" if expected_md5 else "sha256" if expected_sha256 else None
    return entry


def extract_zip(archive, target):
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith("__MACOSX/") or name.endswith(".DS_Store"):
                continue
            z.extract(info, target)  # ZipFile.extract drops absolute and '..' components


def extract_tar(archive, target):
    with tarfile.open(archive) as t:
        t.extractall(target, filter="data")  # refuses links and paths outside `target`


def write_manifest(directory, files, **extra):
    manifest = {"source_dir": str(directory), "files": files, **extra}
    (directory / "DOWNLOAD.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def prepare(directory):
    """A source directory is either complete (has DOWNLOAD.json) or resumed in place."""
    directory.mkdir(parents=True, exist_ok=True)
    return (directory / "DOWNLOAD.json").exists()


def download_clotho_aqa(root, extract):
    directory = root / "clotho_aqa"
    if prepare(directory):
        return print("clotho_aqa: already done")
    with urllib.request.urlopen(ZENODO_API, timeout=60) as response:
        api = json.load(response)
    files = []
    for item in sorted(api["files"], key=lambda f: f["size"]):
        url = item["links"]["self"]
        print(f"clotho_aqa: {item['key']} ({item['size']:,} B)")
        fetch_blocks(url, directory / item["key"], item["size"])
        algorithm, value = item["checksum"].split(":")
        assert algorithm == "md5", item["checksum"]
        files.append(record(directory / item["key"], url, expected_md5=value))
    if extract:
        extract_zip(directory / "audio_files.zip", directory)
    write_manifest(
        directory,
        files,
        zenodo_record=api["id"],
        doi=api.get("doi"),
        zenodo_license=api["metadata"].get("license"),
        extracted=extract,
    )


def download_meld(root, extract):
    from huggingface_hub import HfApi, hf_hub_download

    directory = root / "meld"
    if prepare(directory):
        return print("meld: already done")
    api = HfApi()
    info = api.dataset_info(HF_REPO, files_metadata=True)
    published = {s.rfilename: s for s in info.siblings}
    files = []
    for split in ("train", "dev", "test"):
        name = f"archive/{split}.tar.gz"
        meta = published[name]
        print(f"meld: {name} ({meta.size:,} B)")
        local = hf_hub_download(
            HF_REPO, name, repo_type="dataset", revision=info.sha, local_dir=directory
        )
        assert meta.size == Path(local).stat().st_size
        files.append(
            record(
                Path(local),
                f"hf://datasets/{HF_REPO}/{name}",
                expected_sha256=meta.lfs.sha256,
                name=name,
                hf_revision=info.sha,
            )
        )
        if extract:
            extract_tar(Path(local), directory / "audio" / split)
    for split in ("train", "dev", "test"):
        url = MELD_CSV_URL.format(split=split)
        name = f"{split}_sent_emo.csv"
        print(f"meld: {name}")
        fetch(url, directory / "csv" / name)
        files.append(record(directory / "csv" / name, url, name=f"csv/{name}"))
    write_manifest(directory, files, hf_repo=HF_REPO, hf_revision=info.sha, extracted=extract)


def download_vocalsound(root, extract):
    directory = root / "vocalsound"
    if prepare(directory):
        return print("vocalsound: already done")
    # The host publishes no checksum; the size comes from the response header.
    with urllib.request.urlopen(VOCALSOUND_URL, timeout=60) as response:
        size = int(response.headers["Content-Length"])
    print(f"vocalsound: vs_release_16k.zip ({size:,} B)")
    archive = directory / "vs_release_16k.zip"
    fetch(VOCALSOUND_URL, archive, size)
    entry = record(archive, VOCALSOUND_URL)
    if extract:
        extract_zip(archive, directory)
    write_manifest(directory, [entry], extracted=extract, license="CC BY-SA 4.0")


def download_audiocaps(root, extract):
    directory = root / "audiocaps"
    if prepare(directory):
        return print("audiocaps: already done")
    files = []
    for split in ("train", "val", "test"):
        url = AUDIOCAPS_URL.format(split=split)
        print(f"audiocaps: {split}.csv")
        fetch(url, directory / f"{split}.csv")
        files.append(record(directory / f"{split}.csv", url))
    write_manifest(directory, files)


def download_clotho_captions(root, extract):
    """The Clotho v2.1 captions (five per clip) and metadata; no audio, so `extract` is unused."""
    directory = root / "clotho_captions"
    if prepare(directory):
        return print("clotho_captions: already done")
    with urllib.request.urlopen(CLOTHO_API, timeout=60) as response:
        api = json.load(response)
    published = {item["key"]: item for item in api["files"]}
    files = []
    for name in CLOTHO_FILES:
        item = published[name]
        url = item["links"]["self"]
        print(f"clotho_captions: {name} ({item['size']:,} B)")
        fetch(url, directory / name, item["size"])
        algorithm, value = item["checksum"].split(":")
        assert algorithm == "md5", item["checksum"]
        files.append(record(directory / name, url, expected_md5=value))
    write_manifest(
        directory,
        files,
        zenodo_record=api["id"],
        doi=api.get("doi"),
        zenodo_version=api["metadata"].get("version"),
        zenodo_license=api["metadata"].get("license"),
        skipped=sorted(set(published) - set(CLOTHO_FILES)),
    )


def download_ravdess(root, extract):
    directory = root / "ravdess"
    if prepare(directory):
        return print("ravdess: already done")
    with urllib.request.urlopen(RAVDESS_API, timeout=60) as response:
        api = json.load(response)
    item = next(f for f in api["files"] if f["key"] == RAVDESS_FILE)
    url = item["links"]["self"]
    print(f"ravdess: {item['key']} ({item['size']:,} B)")
    fetch_blocks(url, directory / item["key"], item["size"])
    algorithm, value = item["checksum"].split(":")
    assert algorithm == "md5", item["checksum"]
    entry = record(directory / item["key"], url, expected_md5=value)
    if extract:
        extract_zip(directory / item["key"], directory / "Audio_Speech_Actors_01-24")
    write_manifest(
        directory,
        [entry],
        zenodo_record=api["id"],
        doi=api.get("doi"),
        zenodo_version=api["metadata"].get("version"),
        zenodo_license=api["metadata"].get("license"),
        skipped=sorted(f["key"] for f in api["files"] if f["key"] != RAVDESS_FILE),
        extracted=extract,
    )


def read_url(url, attempts=5):
    for _ in range(attempts):  # the GitHub API answers 504 now and then
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                return response.read()
        except OSError as error:
            print(f"  {url}: {error}; retrying", file=sys.stderr)
    raise RuntimeError(f"{url} failed {attempts} times")


def git_blob_sha1(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def download_crema_d(root, extract):
    """The CREMA-D AudioWAV clips and label CSVs from GitHub, pinned to the current commit.

    Every file is checked against the git tree of that commit: the CSVs by their git blob sha1, and
    each clip by the sha1 of its LFS pointer and then by the sha256 and size the pointer holds.
    The clips are single files, not an archive, so `extract` is unused.
    """
    directory = root / "crema_d"
    if prepare(directory):
        return print("crema_d: already done")
    commit = json.loads(read_url(f"{CREMA_D_API}/git/ref/heads/master"))["object"]["sha"]
    tree_sha = json.loads(read_url(f"{CREMA_D_API}/git/commits/{commit}"))["tree"]["sha"]

    def listing(sha):  # the recursive tree of this repository times out, so one level at a time
        tree = json.loads(read_url(f"{CREMA_D_API}/git/trees/{sha}"))
        assert not tree["truncated"], sha
        return {t["path"]: t for t in tree["tree"]}

    top = listing(tree_sha)
    blobs = {name: t for name, t in top.items() if t["type"] == "blob"}
    results = listing(top["processedResults"]["sha"])
    blobs |= {f"processedResults/{name}": t for name, t in results.items()}
    wavs = {f"AudioWAV/{n}": t for n, t in listing(top["AudioWAV"]["sha"]).items()}
    print(f"crema_d: commit {commit}, {len(wavs)} clips in AudioWAV")
    files = []
    for path in CREMA_D_FILES:
        url = CREMA_D_RAW.format(commit=commit, path=path)
        data = read_url(url)
        if git_blob_sha1(data) != blobs[path]["sha"]:
            raise RuntimeError(f"{path}: git blob sha1 does not match the tree")
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_bytes(data)
        entry = record(directory / path, url, name=path, git_blob=blobs[path]["sha"])
        files.append(entry | {"checksum_verified": "git_blob_sha1"})

    def get(item):
        path, tree_entry = item
        pointer = read_url(CREMA_D_RAW.format(commit=commit, path=path))
        if git_blob_sha1(pointer) != tree_entry["sha"]:
            raise RuntimeError(f"{path}: LFS pointer does not match the tree")
        fields = dict(line.split(" ", 1) for line in pointer.decode().splitlines() if line)
        algorithm, oid = fields["oid"].split(":")
        assert algorithm == "sha256", fields["oid"]
        url = CREMA_D_MEDIA.format(commit=commit, path=path)
        fetch(url, directory / path, int(fields["size"]))
        return record(directory / path, url, expected_sha256=oid, name=path)

    with ThreadPoolExecutor(16) as pool:
        for done, entry in enumerate(pool.map(get, sorted(wavs.items())), 1):
            files.append(entry)
            if done % 500 == 0:
                print(f"  {done}/{len(wavs)} clips", flush=True)
    write_manifest(
        directory,
        files,
        github_repo=CREMA_D_REPO,
        git_commit=commit,
        license="ODbL 1.0 (database), DbCL 1.0 (contents); text in LICENSE.txt",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=SOURCES_ROOT)
    parser.add_argument("--only", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    root = args.root.expanduser()
    jobs = {
        "clotho_aqa": download_clotho_aqa,
        "meld": download_meld,
        "vocalsound": download_vocalsound,
        "audiocaps": download_audiocaps,
        "clotho_captions": download_clotho_captions,
        "ravdess": download_ravdess,
        "crema_d": download_crema_d,
    }
    for name in args.only:
        jobs[name](root, not args.no_extract)


if __name__ == "__main__":
    main()
