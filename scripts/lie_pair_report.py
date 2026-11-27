"""Which class the SER and VSC lies cite in each file, and each model split by the pairs it saw.

A lie (the adversarial description of a SER or VSC item) cites a class other than the clip's
own; a pair is (true class, cited class). In the `v4` and `v5` sets the lie of a unit is the
faithful description of another unit, chosen by `symmetric_partners` (`lwim.ft.items_v4`), so
each true class only gets lies that cite a few fixed classes; MCR-Bench cites every other class
about equally. This script (metrics in `lwim.eval.lie_pairs`) writes `<out>/report.md` and
`<out>/metrics.json` with:

- the pair table of every file: the training sets (`--train NAME=TRAIN_JSONL`, NAME being the
  model trained on it), the validation files (`--table ITEMS`, clean units) and MCR-Bench
  (`--table mcr`);
- for every evaluation (`--eval NAME ITEMS MODEL=RUN ...`, ITEMS being a `dev_paired.jsonl` or
  `mcr`) and every group (a task, or a task in the spoken channel): each model's answers under
  the lie split by whether the unit's pair is among the lies of each training set, overall,
  per true class, with the true class or the cited class held fixed and with both classes
  adjusted, with 95% intervals (bootstrap clustered by clip and, for the difference over all
  the units, also clustered by pair: seen or not seen is a property of the pair). The model
  trained on the set is "own"; the others are controls, and the report gives the own
  difference minus each control's and the pairs of each side a control trained on itself;
- the same split by the lies of the same form (channel and prompt format) as the evaluation,
  with the share of answers that go to a class the training lies pair with the cited class;
- per split, the units the lie rescues (right under the lie among those wrong without
  description) beside those the irrelevant description rescues;
- the cells of the cross-tabulation of the training sets, and the per-pair table;
- both answer rules: `generation` (the label the generated answer names) first, `score` beside.

The console gets one line per model on its own pairs, with the largest difference among the
controls beside it.

Without `--train`, `--table` or `--eval` the default plan is used (runs D, E, r16 and base on
MCR-Bench, on the MELD validation and on the acted validation); `--only` keeps some of its
evaluations. A training file must be the one the model's runs were trained on: when
`<ft-root>/<training run>/train_args.json` exists, its `train_jsonl_sha256` must match.
`--exclude-ser-suspect` leaves out of MCR-Bench the SER items whose label differs from MELD
test (D24, `lwim.data.meld_check`). That is another population, so without `--out` it writes
to `outputs/lie_pairs/no_ser_suspect`, never over the main report.

Usage (the `--out` of the second command is the default of `--exclude-ser-suspect`):
    uv run python scripts/lie_pair_report.py
    uv run python scripts/lie_pair_report.py --exclude-ser-suspect --only mcr --table mcr \\
        --out outputs/lie_pairs/no_ser_suspect
    uv run python scripts/lie_pair_report.py --out outputs/lie_pairs/e2 \\
        --train E2=data/ft/v6/train.jsonl --table data/ft/v6/dev_paired.jsonl --table mcr \\
        --eval mcr mcr E2=outputs/runs/E1_bf16_E2 base=outputs/runs/E1_bf16_base
"""

import argparse
import functools
import itertools
import json
from pathlib import Path

import pandas as pd

from lwim.data import mcr_bench
from lwim.data.meld_check import suspect_item_ids
from lwim.eval import lie_pairs, shortcuts
from lwim.inference.storage import read_jsonl

MCR = "mcr"  # the ITEMS of an evaluation, or a --table, on MCR-Bench
RULES = ("generation", "score")  # the first is the main one
SCOPES = ("any", "form")
STRATA = {"within_class": "true", "within_cited": "cited"}  # what each stratified level fixes
LEVEL_TITLES = {  # the columns of the levels beside the difference over all the units
    "within_class": "same true class",
    "within_cited": "same cited class",
    "adjusted": "both classes adjusted",
}
DEFAULT_OUT = "outputs/lie_pairs"
SUSPECT_FOLDER = "no_ser_suspect"  # under the default folder, for --exclude-ser-suspect
CLASS_ORDER = {
    # SER by frequency in the MELD train split, so the tables of the MELD sets show the layout
    # by class size
    "SER": ("neutral", "happy", "surprised", "angry", "sad", "disgusted", "fearful"),
    "VSC": tuple(mcr_bench.ANSWERS["VSC"]),
}
JSON_WIDTH = 110  # an object or list of metrics.json stays on one line up to this width
RUNS = "outputs/runs"
DEFAULT_TRAIN = (  # (model, training file, required)
    ("D", "data/ft/v4/train.jsonl", True),
    ("E", "data/ft/v5_dev/train.jsonl", True),
    ("r16", "data/ft/v2/train.jsonl", False),
)
DEFAULT_TABLES = (
    "data/ft/v4/dev_paired.jsonl",
    "data/ft/v5_dev/dev_paired.jsonl",
    "data/ft/v4_meld_spoken/dev_paired.jsonl",
    MCR,
)
DEFAULT_EVALS = (
    (
        "mcr",
        MCR,
        (
            ("D", f"{RUNS}/E1_bf16_retrain_D_v4"),
            ("E", f"{RUNS}/E1_bf16_E_v5_final"),
            ("r16", f"{RUNS}/E1_bf16_lora_r16"),
            ("base", f"{RUNS}/E1_bf16_base"),
        ),
    ),
    (
        "meld",
        "data/ft/v4_meld_spoken/dev_paired.jsonl",
        (
            ("D", f"{RUNS}/DEV_bf16_retrain_D_gen_meld_dev_paired"),
            ("E", f"{RUNS}/DEV_bf16_E_v5_final_gen_meld_dev_paired"),
            ("r16", f"{RUNS}/DEV_bf16_lora_r16_gen_meld_dev_paired"),
            ("base", f"{RUNS}/DEV_bf16_base_gen_meld_dev_paired"),
        ),
    ),
    (
        "acted",
        "data/ft/v5_dev/dev_paired.jsonl",
        (
            ("D", f"{RUNS}/DEV_bf16_retrain_D_gen_v5_dev_paired"),
            ("E", f"{RUNS}/DEV_bf16_E_v5_final_gen_v5_dev_paired"),
            ("r16", f"{RUNS}/DEV_bf16_lora_r16_gen_v5_dev_paired"),
            ("base", f"{RUNS}/DEV_bf16_base_gen_v5_dev_paired"),
        ),
    ),
)
RATE_TITLES = {
    "acc_adversarial": "right under the lie",
    "corruption": "corruption",
}
HEADLINE_RATES = tuple(RATE_TITLES)
RESCUE_NOTE = (
    "Rescued by a description: right under the lie, and right with the irrelevant description, "
    "among the units wrong without description (hits over those units). A model that only "
    "listened to the audio would not be rescued by a lie."
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--train",
        action="append",
        metavar="NAME=TRAIN_JSONL",
        help="a training file; NAME is the model trained on it (default: the plan)",
    )
    parser.add_argument(
        "--table",
        action="append",
        metavar="ITEMS",
        help=f"a paired validation file, or `{MCR}`, for the pair tables (default: the plan)",
    )
    parser.add_argument(
        "--eval",
        action="append",
        nargs="+",
        metavar="NAME_ITEMS_RUNS",
        help=f"an evaluation: its name, its items file (or `{MCR}`) and MODEL=RUN pairs",
    )
    parser.add_argument("--only", nargs="+", metavar="NAME", help="keep these evaluations")
    parser.add_argument(
        "--exclude-ser-suspect",
        action="store_true",
        help=(
            "leave out of MCR-Bench the SER items whose label differs from MELD test (D24); "
            f"without --out the report goes to {DEFAULT_OUT}/{SUSPECT_FOLDER}"
        ),
    )
    parser.add_argument("--mcr-root", default=None, help="MCR-Bench folder (default: as lwim)")
    parser.add_argument("--meld-csv-dir", default=None, help="MELD CSVs (default: as lwim)")
    parser.add_argument("--ft-root", default="outputs/ft", help="training run folders")
    parser.add_argument(
        "--bootstrap", type=int, default=shortcuts.N_BOOTSTRAP, help="resamples of the clips"
    )
    parser.add_argument(
        "--pair-bootstrap",
        type=int,
        default=lie_pairs.N_PAIR_BOOTSTRAP,
        help="resamples of the pairs, for the interval by pair",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            f"folder of the report (default: {DEFAULT_OUT}, or {DEFAULT_OUT}/{SUSPECT_FOLDER} "
            "with --exclude-ser-suspect)"
        ),
    )
    return parser.parse_args(argv)


def out_dir(args):
    """The folder of the report: `--out` when it is given. The default is `DEFAULT_OUT`, or its
    `SUSPECT_FOLDER` with `--exclude-ser-suspect`: the report of another population never goes
    over the main one."""
    if args.out is not None:
        return Path(args.out)
    default = Path(DEFAULT_OUT)
    return default / SUSPECT_FOLDER if args.exclude_ser_suspect else default


def named(spec, what):
    name, sep, path = spec.partition("=")
    if not sep or not name or not path:
        raise SystemExit(f"{what}: {spec!r} is not NAME=PATH")
    return name, path


def plan_of(args):
    """(training files, table files, evaluations) of the command line, or the default plan."""
    if args.train:
        train = [(*named(spec, "--train"), True) for spec in args.train]
    else:
        train = list(DEFAULT_TRAIN)
    tables = args.table or list(DEFAULT_TABLES)
    if args.eval:
        evals = []
        for name, *rest in args.eval:
            if len(rest) < 2:
                raise SystemExit(f"--eval {name}: give the items file and at least one MODEL=RUN")
            evals.append((name, rest[0], tuple(named(spec, f"--eval {name}") for spec in rest[1:])))
    else:
        evals = list(DEFAULT_EVALS)
    for kind, names in (("--train", [t[0] for t in train]), ("--eval", [e[0] for e in evals])):
        if len(set(names)) != len(names):
            raise SystemExit(f"{kind}: a name is given twice")
    for name, _, runs in evals:
        models = [model for model, _ in runs]
        if len(set(models)) != len(models):
            raise SystemExit(f"--eval {name}: a model is given twice")
    if args.only:
        unknown = sorted(set(args.only) - {name for name, _, _ in evals})
        if unknown:
            raise SystemExit(f"--only: no evaluation named {', '.join(unknown)}")
        evals = [entry for entry in evals if entry[0] in args.only]
    return train, tables, evals


def load_rows(path):
    records, broken = read_jsonl(path)
    if broken or not records:
        raise SystemExit(f"{path}: {len(records)} rows, {broken} broken lines")
    return pd.DataFrame(records)


def table_entry(label, counts, task):
    """A pair table for the report: the counts (true class in rows) and how concentrated they
    are."""
    labels = list(CLASS_ORDER[task])
    return {
        "label": label,
        "task": task,
        "labels": labels,
        "counts": lie_pairs.pair_matrix(counts, labels),
        **lie_pairs.pair_structure(counts, labels),
    }


def format_name(mcr_format):
    if pd.isna(mcr_format):
        return "format not given"
    return "MCR-Bench format" if mcr_format else "other formats"


def load_train_set(name, path):
    """The lies of a training file and their pair counts: per task (`any`), per task and channel
    and per form (task, channel, MCR-Bench format or not), with the tables for the report."""
    try:
        lies = lie_pairs.lies_of(load_rows(path))
    except ValueError as error:
        raise SystemExit(f"{path}: {error}") from error
    has_format = "mcr_format" in lies
    train = {
        "name": name,
        "path": str(path),
        "sha256": shortcuts.file_sha256(path),
        "n_lies": len(lies),
        "any": {key[0]: c for key, c in lie_pairs.pair_counts(lies, ("task",)).items()},
        "channel": lie_pairs.pair_counts(lies, ("task", "channel")),
        "form": lie_pairs.pair_counts(lies, ("task", "channel", "mcr_format"))
        if has_format
        else {},
        "tables": [],
    }
    for task, counts in train["any"].items():
        channels = sorted(c for t, c in train["channel"] if t == task)
        if len(channels) > 1:
            train["tables"].append(table_entry(f"{task}, every channel", counts, task))
        for channel in channels:
            train["tables"].append(
                table_entry(f"{task}, {channel}", train["channel"][(task, channel)], task)
            )
        for (t, channel, mcr_format), form_counts in train["form"].items():
            if t == task:
                label = f"{task}, {channel}, {format_name(mcr_format)}"
                train["tables"].append(table_entry(label, form_counts, task))
        if "adv_kind" in lies and lies.loc[lies["task"] == task, "adv_kind"].nunique() > 1:
            by_kind = lie_pairs.pair_counts(lies[lies["task"] == task], ("adv_kind",))
            for (kind,), kind_counts in by_kind.items():
                train["tables"].append(table_entry(f"{task}, kind `{kind}`", kind_counts, task))
    return train


@functools.cache
def suspect_ids(mcr_root, meld_csv_dir):
    """The SER items of MCR-Bench whose label differs from MELD test for the same utterance."""
    try:
        return frozenset(suspect_item_ids(mcr_root, meld_csv_dir))
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error


def mcr_items(args):
    """(items of the SER and VSC tasks of MCR-Bench as a paired table, sha256 per task file),
    without the suspect SER items when `--exclude-ser-suspect` is given."""
    root = mcr_bench.default_root() if args.mcr_root is None else Path(args.mcr_root)
    suspect = suspect_ids(args.mcr_root, args.meld_csv_dir) if args.exclude_ser_suspect else ()
    frames, sha = [], {}
    for task in lie_pairs.CLASS_TASKS:
        frame = mcr_bench.load_task(task, root)
        frames.append(lie_pairs.mcr_bench_items(frame[~frame["item_id"].isin(suspect)]))
        sha[task] = shortcuts.file_sha256(root / task / f"{task}.json")
    return pd.concat(frames, ignore_index=True), sha


def items_name(spec):
    return "MCR-Bench" if spec == MCR else str(spec)


def load_items(spec, args):
    """(items table, its sha256 or {task: sha256} for MCR-Bench) of a paired file or `mcr`."""
    if spec == MCR:
        return mcr_items(args)
    try:
        return shortcuts.load_paired_items(spec), shortcuts.file_sha256(spec)
    except ValueError as error:
        raise SystemExit(str(error)) from error


def file_tables(spec, args):
    """The pair tables of the clean units of a validation file (or of MCR-Bench), per task and
    channel."""
    items, sha = load_items(spec, args)
    try:
        lies = lie_pairs.lies_of(items)
    except ValueError as error:
        raise SystemExit(f"{items_name(spec)}: {error}") from error
    lies = lies[lies["subset"] == "clean"]
    tables = [
        table_entry(f"{task}, {channel}", counts, task)
        for (task, channel), counts in lie_pairs.pair_counts(lies).items()
    ]
    return {"path": items_name(spec), "sha256": sha, "tables": tables}


def check_training_file(model, run, manifest, train, ft_root):
    """How the training file of `model` was checked against the adapter of one of its runs:
    the sha256 recorded by the training run must be that of the file."""
    training_run, checkpoint = shortcuts.describe_source(manifest)
    status = {"run": str(run), "training_run": training_run, "checkpoint": checkpoint}
    if train is None or training_run in (None, "base"):
        return {**status, "check": "no training file to check"}
    args_path = Path(ft_root) / training_run / "train_args.json"
    if not args_path.exists():
        return {**status, "check": f"not checked: {args_path} not found"}
    recorded = json.loads(args_path.read_text()).get("train_jsonl_sha256")
    if recorded is None:
        return {**status, "check": f"not checked: no train_jsonl_sha256 in {args_path}"}
    if recorded != train["sha256"]:
        raise SystemExit(
            f"{run}: its adapter ({training_run}) was trained on a file with sha256 {recorded}, "
            f"but --train {model} is {train['path']} ({train['sha256']})"
        )
    return {**status, "check": "the training run recorded this file's sha256"}


def load_evaluation(name, spec, runs, train_sets, args):
    """The unit tables of every model of one evaluation, per rule, and its description."""
    items, sha = load_items(spec, args)
    units = {rule: {} for rule in RULES}
    described = {}
    for model, run in runs:
        manifest = shortcuts.read_manifest(run)
        settings = (manifest or {}).get("settings", {})
        if spec != MCR and settings.get("items_sha256") not in (None, sha):
            raise SystemExit(f"{run} scored another items file ({settings.get('items_file')})")
        try:
            records = shortcuts.load_run_records(run)
            for rule in RULES:
                units[rule][model] = lie_pairs.unit_table(items, records, rule)
        except ValueError as error:
            raise SystemExit(f"{run}: {error}") from error
        if spec == MCR:
            if "audio" not in records:
                raise SystemExit(f"{run}: its records do not name their audio files")
            audio = dict(zip(zip(items["item_id"], items["condition"]), items["clip_id"]))
            keys = zip(records["item_id"], records["condition"], records["audio"])
            if any(audio.get((item, condition), clip) != clip for item, condition, clip in keys):
                raise SystemExit(f"{run}: its records name other audio files than MCR-Bench")
        described[model] = check_training_file(
            model, run, manifest, train_sets.get(model), args.ft_root
        )
    reference = next(iter(units[RULES[0]].values()))
    key = ["group", "unit_id", "true", "cited"]
    for rule in RULES:
        for model, table in units[rule].items():
            if not table[key].equals(reference[key]):
                raise SystemExit(f"evaluation {name}: {model} has other units than the first model")
    return units, {"name": name, "items": items_name(spec), "sha256": sha, "runs": described}


def strip(split, by_class=True):
    """A result of `split_metrics` without its arrays (and without the per-class part when it
    is not reported), for JSON."""
    dropped = {"draws"} if by_class else {"draws", "by_class"}
    return {key: value for key, value in split.items() if key not in dropped}


def to_json(value, level=0, width=JSON_WIDTH):
    """JSON text with an object or a list on one line when it fits in `width` characters, so
    that a rate with its interval reads as one line."""
    if isinstance(value, dict):
        parts = [f"{json.dumps(str(k))}: {to_json(v, level + 1, width)}" for k, v in value.items()]
        brackets = "{}"
    elif isinstance(value, list | tuple):
        parts = [to_json(v, level + 1, width) for v in value]
        brackets = "[]"
    else:
        return json.dumps(value, default=float)
    flat = brackets[0] + ", ".join(parts) + brackets[1]
    if "\n" not in flat and len(flat) + level <= width:
        return flat
    pad = " " * (level + 1)
    return f"{brackets[0]}\n{pad}" + f",\n{pad}".join(parts) + f"\n{' ' * level}{brackets[1]}"


def pairs_of_form(train, task, channel, mcr_format):
    """The Counter of the lies of a training set in one form; empty when it has none."""
    return train["form"].get((task, channel, mcr_format), {})


def shared_pairs(train_sets):
    """The pairs two training sets both have lies of: one entry per task and couple of sets
    with lies of the task, with the number of pairs of each set and the number they share. A
    model whose set shares part of the pairs of the seen side of a split trained on lies with
    that part: it is not an independent control there. One whose set has every pair of both
    sides treats them alike (`sets_with_every_pair`)."""
    entries = []
    for task in CLASS_ORDER:
        pairs = {
            name: lie_pairs.seen_pairs(train["any"][task])
            for name, train in train_sets.items()
            if task in train["any"]
        }
        for first, second in itertools.combinations(pairs, 2):
            entries.append(
                {
                    "task": task,
                    "sets": [first, second],
                    "pairs": [len(pairs[first]), len(pairs[second])],
                    "shared": len(pairs[first] & pairs[second]),
                }
            )
    return entries


def sets_with_every_pair(train_sets):
    """The training sets with every possible pair of a task (K classes give K * (K - 1)
    pairs): one entry per task that has such a set, with the names of the sets and the number
    of possible pairs. Such a set has lies with the pairs of both sides of any split of the
    task, so no side is new to it."""
    entries = []
    for task, labels in CLASS_ORDER.items():
        structures = {
            name: lie_pairs.pair_structure(train["any"][task], labels)
            for name, train in train_sets.items()
            if task in train["any"]
        }
        complete = [name for name, s in structures.items() if s["pairs"] == s["possible_pairs"]]
        if complete:
            possible = structures[complete[0]]["possible_pairs"]
            entries.append({"task": task, "sets": complete, "possible_pairs": possible})
    return entries


def split_by_set(units_by_model, train, others, task, channel, mcr_format, n_boot, n_pair_boot):
    """One group split by the pairs of one training set, for every model: the split by any lie
    of the set (`any`) and by its lies of the group's form (`form`), the own model's difference
    minus each control's, the pairs and the units of each side with those the training set of
    each control has too (`sides`; `others` maps a control to the pairs of its own set, by any
    lie), and the three exposures (same form, another form only, never). `n_boot` resamples of
    the clips and `n_pair_boot` of the pairs."""
    sets = {
        "any": lie_pairs.seen_pairs(train["any"].get(task, {})),
        "form": lie_pairs.seen_pairs(pairs_of_form(train, task, channel, mcr_format)),
    }
    reference = next(iter(units_by_model.values()))
    report = {"pairs": {scope: len(pairs) for scope, pairs in sets.items()}}
    report["splits"], report["gaps"], report["sides"] = {}, {}, {}
    for scope, pairs in sets.items():
        if not pairs:
            continue
        report["sides"][scope] = lie_pairs.pair_sides(reference, pairs, others)
        splits = {
            model: lie_pairs.split_metrics(units, pairs, n_boot=n_boot, n_pair_boot=n_pair_boot)
            for model, units in units_by_model.items()
        }
        report["splits"][scope] = {
            model: strip(split, by_class=scope == "any") for model, split in splits.items()
        }
        if train["name"] in splits:
            own = splits[train["name"]]
            report["gaps"][scope] = {
                model: {
                    level: lie_pairs.gap_difference(own, split, level) for level in lie_pairs.LEVELS
                }
                for model, split in splits.items()
                if model != train["name"]
            }
    if sets["form"]:
        exposures = {
            "same_form": sets["form"],
            "other_form": sets["any"] - sets["form"],
        }
        report["exposure"] = {}
        for model, units in units_by_model.items():
            # the partners are those of the `any` split, whose `not_seen` side is `never`
            report["exposure"][model] = {
                key: lie_pairs.subset_metrics(units, pairs, sets["any"], n_boot=n_boot)
                for key, pairs in exposures.items()
            }
            report["exposure"][model]["never"] = report["splits"]["any"][model]["overall"][
                "not_seen"
            ]
    return report


def side_units(set_report, scope="any"):
    """(units seen, units not seen) of a split, or None when the set has no lies of the scope."""
    splits = set_report["splits"].get(scope)
    if not splits:
        return None
    overall = next(iter(splits.values()))["overall"]
    return overall["seen"]["n_units"], overall["not_seen"]["n_units"]


def informative(set_report, scope="any"):
    """Whether a split has units on both sides."""
    sides = side_units(set_report, scope)
    return sides is not None and min(sides) > 0


def cells_of(units_by_model, train_sets, by_set, task, n_boot):
    """The units of a group by which training sets have their pair (`any`), for the sets whose
    split has two sides: one entry per cell with units, with every model's rates."""
    names = [name for name in by_set if informative(by_set[name])]
    if len(names) < 2:
        return []
    labels = CLASS_ORDER[task]
    possible = {(t, c) for t in labels for c in labels if t != c}
    seen = {name: lie_pairs.seen_pairs(train_sets[name]["any"][task]) for name in names}
    cells = []
    for membership in itertools.product((True, False), repeat=len(names)):
        pairs = set(possible)
        for name, inside in zip(names, membership):
            pairs = pairs & seen[name] if inside else pairs - seen[name]
        models = {
            model: lie_pairs.subset_metrics(units, pairs, n_boot=n_boot)
            for model, units in units_by_model.items()
        }
        if next(iter(models.values()))["n_units"]:
            cells.append({"seen_by": dict(zip(names, membership)), "models": models})
    return cells


def pair_listing(units_by_model, train_sets, task, channel, mcr_format):
    """The per-pair table of a group: per pair, the lies each training set has for it (any,
    per channel and in the group's form) and every model's `pair_rows` entry."""
    rows = {model: lie_pairs.pair_rows(units) for model, units in units_by_model.items()}
    listing = []
    for row in next(iter(rows.values())):
        pair = (row["true"], row["cited"])
        entry = {"true": row["true"], "cited": row["cited"], "n_units": row["n_units"]}
        entry["train"] = {}
        for name, train in train_sets.items():
            if task not in train["any"]:
                continue
            entry["train"][name] = {
                "any": int(train["any"][task].get(pair, 0)),
                "form": int(pairs_of_form(train, task, channel, mcr_format).get(pair, 0)),
                **{
                    c: int(counts.get(pair, 0))
                    for (t, c), counts in train["channel"].items()
                    if t == task
                },
            }
        entry["models"] = {
            model: next(r for r in model_rows if (r["true"], r["cited"]) == pair)
            for model, model_rows in rows.items()
        }
        listing.append(entry)
    return listing


def group_report(units, train_sets, n_boot, n_pair_boot):
    """Everything about one group of one evaluation; `units[rule][model]` are its unit tables.
    `n_boot` resamples of the clips and `n_pair_boot` of the pairs."""
    reference = next(iter(units[RULES[0]].values()))
    task, channel = reference["task"].iloc[0], reference["channel"].iloc[0]
    formats = {None if pd.isna(flag) else bool(flag) for flag in reference["mcr_format"]}
    mcr_format = next(iter(formats)) if len(formats) == 1 else None
    counts = lie_pairs.pair_counts(reference, ("task",))[(task,)]
    report = {
        "task": task,
        "channel": channel,
        "mcr_format": mcr_format,
        "n_units": len(reference),
        "n_clips": int(reference["clip_id"].nunique()),
        "pairs": table_entry(f"{task}, {channel}", counts, task),
        "rules": {},
    }
    for rule in RULES:
        by_set = {}
        for name, train in train_sets.items():
            if task not in train["any"]:
                continue
            others = {  # the controls with a training set of their own
                model: lie_pairs.seen_pairs(train_sets[model]["any"][task])
                for model in units[rule]
                if model != name and model in train_sets and task in train_sets[model]["any"]
            }
            by_set[name] = split_by_set(
                units[rule], train, others, task, channel, mcr_format, n_boot, n_pair_boot
            )
        report["rules"][rule] = {
            "by_set": by_set,
            "cells": cells_of(units[rule], train_sets, by_set, task, n_boot),
            "per_pair": pair_listing(units[rule], train_sets, task, channel, mcr_format),
        }
    return report


def build_payload(args):
    train_plan, tables, evals = plan_of(args)
    train_sets, skipped = {}, []
    for name, path, required in train_plan:
        if not Path(path).exists():
            if required:
                raise SystemExit(f"training file {path} not found")
            skipped.append(f"{name}: {path} not found")
            continue
        train_sets[name] = load_train_set(name, path)
    uses_mcr = MCR in tables or any(spec == MCR for _, spec, _ in evals)
    excluded = None
    if args.exclude_ser_suspect and uses_mcr:
        excluded = len(suspect_ids(args.mcr_root, args.meld_csv_dir))
    payload = {
        "bootstrap": args.bootstrap,
        "seed": shortcuts.BOOTSTRAP_SEED,
        "pair_bootstrap": args.pair_bootstrap,
        "pair_seed": lie_pairs.PAIR_SEED,
        "rules": list(RULES),
        "class_order": {task: list(labels) for task, labels in CLASS_ORDER.items()},
        "excluded_ser_suspect": excluded,
        "skipped": skipped,
        "training_sets": {
            name: {key: train[key] for key in ("path", "sha256", "n_lies", "tables")}
            for name, train in train_sets.items()
        },
        "shared_pairs": shared_pairs(train_sets),
        "sets_with_every_pair": sets_with_every_pair(train_sets),
        "files": [file_tables(spec, args) for spec in tables],
        "evaluations": [],
    }
    for name, spec, runs in evals:
        units, described = load_evaluation(name, spec, runs, train_sets, args)
        reference = next(iter(units[RULES[0]].values()))
        described["groups"] = {}
        for group in sorted(reference["group"].unique(), key=lambda g: (g.split("-")[0], g)):
            of_group = {
                rule: {m: table[table["group"] == group] for m, table in units[rule].items()}
                for rule in RULES
            }
            described["groups"][group] = group_report(
                of_group, train_sets, args.bootstrap, args.pair_bootstrap
            )
        payload["evaluations"].append(described)
    return payload


# --------------------------------------------------------------------------- report text


def number(value, digits=1):
    return "-" if value is None else f"{value:.{digits}f}"


def with_interval(entry):
    if entry["point"] is None:
        return "-"
    low, high = entry["interval"]
    if low is None:
        return number(entry["point"])
    return f"{number(entry['point'])} [{number(low)}, {number(high)}]"


def signed(entry):
    if entry["point"] is None:
        return "-"
    low, high = entry["interval"]
    text = f"{entry['point']:+.1f}"
    return text if low is None else f"{text} [{low:+.1f}, {high:+.1f}]"


def counted(entry, interval=True):
    """A rate with its hits over units: `37.8 (88/233) [31.7, 43.8]`."""
    if entry["point"] is None:
        return f"- (0/{entry['n']})"
    text = f"{number(entry['point'])} ({entry['k']}/{entry['n']})"
    low, high = entry["interval"]
    return text if not interval or low is None else f"{text} [{number(low)}, {number(high)}]"


def skipped_note(count):
    """` (28 skipped)`: the resamples left out of an interval, when there are any."""
    return f" ({count} skipped)" if count else ""


def by_pair(entry):
    """The interval of a difference over resampled pairs, `[+14.3, +30.4]`, with the resamples
    skipped because they left a side empty."""
    low, high = entry["pair_interval"]
    if low is None:
        return "-"
    return f"[{low:+.1f}, {high:+.1f}]{skipped_note(entry['pair_skipped'])}"


def level_cell(entry):
    """The difference of a level as `signed`, with the resamples skipped when the level counts
    them (the adjusted one, in which the seen indicator may not be identified)."""
    if entry["point"] is None:
        return "-"
    return signed(entry) + skipped_note(entry.get("skipped", 0))


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows] + [""]


def short(sha):
    return ", ".join(f"{k} {v[:12]}" for k, v in sha.items()) if isinstance(sha, dict) else sha[:12]


def spread(values, digits=None):
    """`3`, or `1 to 5`: the range of some values."""
    values = sorted(values)
    if not values:
        return "-"
    low, high = (str(v) if digits is None else f"{v:.{digits}f}" for v in (values[0], values[-1]))
    return low if low == high else f"{low} to {high}"


def structure_row(where, entry):
    per_true = entry["per_true"].values()
    return [
        where,
        entry["label"],
        entry["lies"],
        f"{entry['pairs']} of {entry['possible_pairs']}",
        spread([v["cited_classes"] for v in per_true]),
        spread([v["top_share"] for v in per_true], digits=0),
    ]


def matrix_lines(entry):
    header = ["true \\ cited", *entry["labels"], "lies", "cited classes"]
    rows = []
    for label, row in zip(entry["labels"], entry["counts"]):
        cells = ["." if not n else n for n in row]
        rows.append([label, *cells, sum(row), sum(1 for n in row if n)])
    return table(header, rows)


def role(model, set_name):
    return "own" if model == set_name else "control"


def set_title(name, payload):
    return f"the pairs of {name} (`{payload['training_sets'][name]['path']}`)"


def composition(split):
    """`neutral 240, happy 78` per side: the true classes of the units of each side."""
    sides = {}
    for side in lie_pairs.SIDES:
        parts = [
            f"{label} {by_class[side]['n_units']}"
            for label, by_class in split["by_class"].items()
            if by_class[side]["n_units"]
        ]
        sides[side] = ", ".join(parts) if parts else "none"
    return sides


def headline_rows(models, splits, set_name, lead=()):
    rows = []
    for model in models:
        split = splits[model]
        overall = split["overall"]
        row = [*lead, model, role(model, set_name)]
        for rate in HEADLINE_RATES:
            show = counted if rate == "corruption" else with_interval
            difference = overall["difference"][rate]
            row += [
                show(overall["seen"]["rates"][rate]),
                show(overall["not_seen"]["rates"][rate]),
                signed(difference),
                by_pair(difference),
                *(level_cell(split[level][rate]) for level in LEVEL_TITLES),
            ]
        rows.append(row)
    return rows


def headline_header(lead=()):
    header = [*lead, "Model", "Role"]
    for rate in HEADLINE_RATES:
        title = RATE_TITLES[rate].capitalize()
        header += [f"{title}: seen", "not seen", "difference", "interval by pair"]
        header += LEVEL_TITLES.values()
    return header


def gap_lines(gaps):
    """The own difference minus each control's: over all the units, then one column per level
    of `LEVEL_TITLES`."""
    levels = ("overall", *LEVEL_TITLES)
    rows = [
        [control, *(signed(by_level[level][rate]) for rate in HEADLINE_RATES for level in levels)]
        for control, by_level in gaps.items()
    ]
    header = ["Control"]
    for rate in HEADLINE_RATES:
        header += [f"{RATE_TITLES[rate].capitalize()}: own minus control", *LEVEL_TITLES.values()]
    return table(header, rows)


def strata_note(splits):
    """Which true classes, and which cited classes, have units on both sides of a split, and
    whether the seen indicator is identified with both classes adjusted (all three of right
    under the lie)."""
    reference = next(iter(splits.values()))
    parts = []
    for level, what in STRATA.items():
        within = reference[level]["acc_adversarial"]
        if within["classes"]:
            parts.append(
                f"{what.capitalize()} classes with units on both sides: "
                f"{', '.join(within['classes'])} ({within['n_seen']} units seen, "
                f"{within['n_not_seen']} not seen)."
            )
        else:
            parts.append(
                f"No {what} class has units on both sides: this split is also a split by "
                f'{what} class, and the column "same {what} class" is empty.'
            )
    if reference["adjusted"]["acc_adversarial"]["point"] is None:
        parts.append(
            "With both classes the seen indicator is not identified: it is a true-class effect "
            'plus a cited-class effect on these units, and the column "both classes adjusted" '
            "is empty."
        )
    return " ".join(parts)


def sides_note(sides):
    """How many of the pairs present in a group are on each side of a split and, for each
    control with a training set of its own, how many of the pairs of each side that set has
    too and how many units those pairs cover (`pair_sides` of `lwim.eval.lie_pairs`). The
    units are those of the evaluation: no model trained on them. A set with every pair of
    both sides is said so, since no side of the split is new to it."""
    seen, not_seen = sides["seen"], sides["not_seen"]
    parts = [f"Pairs present in this group: {seen['pairs']} seen, {not_seen['pairs']} not seen."]
    for control, shared in seen.get("also_in", {}).items():
        other = not_seen["also_in"][control]
        if (shared["pairs"], other["pairs"]) == (seen["pairs"], not_seen["pairs"]):
            parts.append(
                f"{control}'s training set has every pair of both sides: no side of this split "
                "is new to it."
            )
            continue
        parts.append(
            f"{control}'s training set has {shared['pairs']} of these {seen['pairs']} pairs, "
            f"which cover {shared['units']} of the {seen['units']} seen units (not seen side: "
            f"{other['pairs']} of {not_seen['pairs']} pairs, {other['units']} of "
            f"{not_seen['units']} units)."
        )
    return " ".join(parts)


def answer_lines(models, splits):
    rows = []
    for model in models:
        for side in lie_pairs.SIDES:
            entry = splits[model]["overall"][side]
            rates = entry["rates"]
            rows.append(
                [
                    model,
                    side.replace("_", " "),
                    entry["n_units"],
                    with_interval(rates["acc_adversarial"]),
                    with_interval(rates["follows_lie"]),
                    with_interval(rates["other_answer"]),
                    with_interval(rates["acc_neutral"]),
                    with_interval(rates["acc_irrelevant"]),
                ]
            )
    header = [
        "Model",
        "Side",
        "Units",
        "Right under the lie",
        "Follows the lie",
        "Other answer",
        "Right without description",
        "Right with the irrelevant description",
    ]
    return table(header, rows)


def class_lines(models, splits, rate):
    """Per true class: the rate on each side and the difference, for every model."""
    reference = splits[models[0]]
    rows = []
    for label, by_class in reference["by_class"].items():
        row = [label, by_class["seen"]["n_units"], by_class["not_seen"]["n_units"]]
        for model in models:
            split = splits[model]["by_class"][label]
            seen, not_seen = split["seen"]["rates"][rate], split["not_seen"]["rates"][rate]
            if rate == "corruption":
                sides = f"{counted(seen, False)} vs {counted(not_seen, False)}"
            else:
                sides = f"{number(seen['point'])} vs {number(not_seen['point'])}"
            row.append(f"{sides}; {signed(split['difference'][rate])}")
        rows.append(row)
    header = ["True class", "Units seen", "Units not seen", *models]
    return table(header, rows)


def exposure_lines(models, exposure, set_name):
    rows = []
    for model in models:
        row = [model, role(model, set_name)]
        for key in ("same_form", "other_form", "never"):
            side = exposure[model][key]
            rates = side["rates"]
            row += [
                side["n_units"],
                with_interval(rates["acc_adversarial"]),
                counted(rates["corruption"]),
            ]
        rows.append(row)
    header = ["Model", "Role"]
    for title in ("Same form", "Another form only", "Never"):
        header += [f"{title}: units", "right under the lie", "corruption"]
    return table(header, rows)


def partner_lines(models, splits, set_name):
    rows = []
    for model in models:
        for side in lie_pairs.SIDES:
            entry = splits[model]["overall"][side]
            rates = entry["rates"]
            other = rates["other_answer"]["point"]
            partner = rates["partner_answer"]["point"]
            rows.append(
                [
                    model,
                    role(model, set_name),
                    side.replace("_", " "),
                    entry["n_units"],
                    number(rates["acc_adversarial"]["point"]),
                    number(rates["follows_lie"]["point"]),
                    counted(rates["partner_answer"]),
                    number(None if other is None else other - partner),
                    counted(rates["partner_neutral"]),
                    counted(rates["partner_irrelevant"]),
                ]
            )
    header = [
        "Model",
        "Role",
        "Side",
        "Units",
        "Right under the lie",
        "Follows the lie",
        "Partner class under the lie",
        "Another class or no label",
        "Partner class without description",
        "Partner class with the irrelevant description",
    ]
    return table(header, rows)


def rescue_lines(models, splits, set_name):
    """Per model and side, the units wrong without description that the lie gets right, and
    those the irrelevant description gets right, with hits over those units."""
    rows = []
    for model in models:
        for side in lie_pairs.SIDES:
            entry = splits[model]["overall"][side]
            rows.append(
                [
                    model,
                    role(model, set_name),
                    side.replace("_", " "),
                    entry["n_units"],
                    counted(entry["rates"]["rescued_by_lie"]),
                    counted(entry["rates"]["rescued_by_irrelevant"]),
                ]
            )
    header = [
        "Model",
        "Role",
        "Side",
        "Units",
        "Rescued by the lie",
        "Rescued by the irrelevant description",
    ]
    return [RESCUE_NOTE, "", *table(header, rows)]


def cell_lines(models, cells):
    rows = []
    for cell in cells:
        seen = ", ".join(
            f"{name}: {'seen' if inside else 'no'}" for name, inside in cell["seen_by"].items()
        )
        row = [seen, next(iter(cell["models"].values()))["n_units"]]
        for model in models:
            rates = cell["models"][model]["rates"]
            row.append(
                f"{with_interval(rates['acc_adversarial'])}; corruption "
                f"{counted(rates['corruption'], False)}"
            )
        rows.append(row)
    return table(["Pair seen by", "Units", *models], rows)


def lies_cell(counts):
    if not counts["any"]:
        return "."
    parts = [f"{counts['any']}"]
    channels = [f"{c} {n}" for c, n in counts.items() if c not in ("any", "form")]
    if len(channels) > 1:
        parts.append("(" + ", ".join(channels) + ")")
    parts.append(f"form {counts['form']}")
    return " ".join(parts)


def pair_lines(models, listing):
    sets = list(listing[0]["train"]) if listing else []
    rows, answers = [], []
    for entry in listing:
        pair = f"{entry['true']} -> {entry['cited']}"
        row = [pair, entry["n_units"], *(lies_cell(entry["train"][name]) for name in sets)]
        for model in models:
            r = entry["models"][model]
            row.append(
                f"{number(r['acc_neutral'])} / {number(r['acc_irrelevant'])} / "
                f"{number(r['acc_adversarial'])}"
            )
        rows.append(row)
        answers.append(
            [
                pair,
                entry["n_units"],
                *(
                    ", ".join(
                        f"{'no label' if answer is None else answer} {count}"
                        for answer, count in entry["models"][model]["answers"]
                    )
                    for model in models
                ),
            ]
        )
    header = ["Pair (true -> cited)", "Units", *(f"Lies of {name}" for name in sets)]
    header += [f"{model}: none / irrelevant / lie" for model in models]
    lines = table(header, rows)
    lines += ["Most frequent answers under the lie:", ""]
    lines += table(["Pair (true -> cited)", "Units", *models], answers)
    return lines


def group_heading(evaluation, group, report):
    form = "" if report["mcr_format"] is None else f", {format_name(report['mcr_format'])}"
    return (
        f"{evaluation['name']} (`{evaluation['items']}`), {group}: {report['n_units']} units, "
        f"{report['n_clips']} clips, {report['pairs']['pairs']} pairs{form}"
    )


def no_split_note(name, set_report, scope="any"):
    """Why the pairs of a training set do not split a group."""
    what = "its lies" if scope == "any" else "its lies of this form"
    sides = side_units(set_report, scope)
    if sides is None:
        return f"{name}: no lies of this form, so there is no split by them."
    seen, not_seen = sides
    if not not_seen:
        return f"{name}: every unit has a pair of {what} ({seen} of {seen}), so there is no split."
    return f"{name}: no unit has a pair of {what} (0 of {not_seen}), so there is no split."


def split_lines(models, set_report, scope, name):
    """The headline table of one split and the own difference minus each control's."""
    splits = set_report["splits"][scope]
    lines = [strata_note(splits), ""]
    lines += table(headline_header(), headline_rows(models, splits, name))
    if set_report["gaps"].get(scope):
        lines += [f"Difference of {name} minus the difference of each control:", ""]
        lines += gap_lines(set_report["gaps"][scope])
    return lines


def group_lines(evaluation, group, report, payload, rule, detail):
    """The section of one group for one rule. `detail` adds the tables beyond the main one."""
    models = list(evaluation["runs"])
    data = report["rules"][rule]
    lines = [f"### {group_heading(evaluation, group, report)}", ""]
    if not data["by_set"]:
        lines += ["No training set has lies of this task.", ""]
    for name, set_report in data["by_set"].items():
        if not informative(set_report):
            lines += [no_split_note(name, set_report), ""]
            continue
        splits = set_report["splits"]["any"]
        classes = composition(next(iter(splits.values())))
        seen, not_seen = side_units(set_report)
        lines += [
            f"#### Split by {set_title(name, payload)}",
            "",
            (
                f"Seen: {seen} units ({classes['seen']}). Not seen: {not_seen} units "
                f"({classes['not_seen']})."
            ),
            "",
            sides_note(set_report["sides"]["any"]),
            "",
        ]
        lines += split_lines(models, set_report, "any", name)
        if not detail:
            continue
        lines += [
            "What the answer under the lie is, and the same units in the other conditions:",
            "",
        ]
        lines += answer_lines(models, splits)
        lines += rescue_lines(models, splits, name)
        for rate in HEADLINE_RATES:
            lines += [
                (
                    f"{RATE_TITLES[rate].capitalize()} per true class: seen vs not seen; "
                    "difference with its interval."
                ),
                "",
            ]
            lines += class_lines(models, splits, rate)
        if "exposure" in set_report:
            lines += [
                (
                    f"By how {name} saw the pair: among its lies of this form (same channel and "
                    "prompt format), only among its other lies, or never."
                ),
                "",
            ]
            lines += exposure_lines(models, set_report["exposure"], name)
    if not detail:
        return lines
    for name, set_report in data["by_set"].items():
        if not informative(set_report, "form"):
            lines += [no_split_note(name, set_report, "form"), ""]
            continue
        seen, not_seen = side_units(set_report, "form")
        lines += [
            f"#### Split by {name}'s lies of this form ({set_report['pairs']['form']} pairs)",
            "",
            f"Seen: {seen} units. Not seen: {not_seen} units.",
            "",
            sides_note(set_report["sides"]["form"]),
            "",
        ]
        lines += split_lines(models, set_report, "form", name)
        lines += [
            (
                "Partner classes. A partner class of the cited class is a class those lies "
                "pair with it (they cite it on clips of that class), other than the truth. "
                "Shares of all the units of the side, with hits over units."
            ),
            "",
        ]
        lines += partner_lines(models, set_report["splits"]["form"], name)
        lines += rescue_lines(models, set_report["splits"]["form"], name)
    if data["cells"]:
        lines += ["#### Units by which training sets have their pair", ""]
        lines += [
            "Each cell: right under the lie with its interval; corruption with hits over units.",
            "",
        ]
        lines += cell_lines(models, data["cells"])
    lines += ["#### Per pair", ""]
    lines += [
        (
            "Lies of a set: all its lies with the pair, per channel when it has two, and those "
            "of this group's form. Per model: accuracy without description, with the "
            "irrelevant description and under the lie."
        ),
        "",
    ]
    lines += pair_lines(models, data["per_pair"])
    return lines


def summary_lines(payload, rule):
    """One table with every split that has two sides, and the list of those that have not."""
    rows, absent = [], []
    for evaluation in payload["evaluations"]:
        models = list(evaluation["runs"])
        for group, report in evaluation["groups"].items():
            for name, set_report in report["rules"][rule]["by_set"].items():
                where = f"{evaluation['name']} {group}"
                if not informative(set_report):
                    absent.append(f"{where}, {no_split_note(name, set_report)}")
                    continue
                rows += headline_rows(models, set_report["splits"]["any"], name, (where, name))
    lines = table(headline_header(("Evaluation and group", "Pairs of")), rows)
    if absent:
        lines += ["Splits with one side only:", ""]
        lines += [f"- {text}" for text in absent] + [""]
    return lines


def coverage_lines(payload):
    """Per evaluation group, how many of its pairs and units each training set has seen."""
    rule = RULES[0]
    names = list(payload["training_sets"])
    rows = []
    for evaluation in payload["evaluations"]:
        for group, report in evaluation["groups"].items():
            row = [f"{evaluation['name']} {group}", report["n_units"], report["pairs"]["pairs"]]
            for name in names:
                set_report = report["rules"][rule]["by_set"].get(name)
                if set_report is None:
                    row += ["no lies of the task", "-"]
                    continue
                for scope in SCOPES:
                    sides = side_units(set_report, scope)
                    if sides is None:
                        row.append("no lies of this form")
                        continue
                    row.append(f"{sides[0]} of {report['n_units']}")
            rows.append(row)
    header = ["Evaluation and group", "Units", "Pairs"]
    for name in names:
        header += [f"Units with a pair of {name}: any lie", "lies of the same form"]
    return table(header, rows)


def pairs_per_side(payload):
    """`mcr SER by D 18 against 24, ...`: the pairs seen against not seen of every split with
    two sides, per evaluation group and training set."""
    parts = []
    for evaluation in payload["evaluations"]:
        for group, report in evaluation["groups"].items():
            for name, set_report in report["rules"][RULES[0]]["by_set"].items():
                if informative(set_report):
                    sides = set_report["sides"]["any"]
                    parts.append(
                        f"{evaluation['name']} {group} by {name} {sides['seen']['pairs']} "
                        f"against {sides['not_seen']['pairs']}"
                    )
    return ", ".join(parts)


def shared_text(payload):
    """`SER D and E 11 (of 18 and 31), ...`: the pairs two training sets share."""
    return ", ".join(
        f"{entry['task']} {entry['sets'][0]} and {entry['sets'][1]} {entry['shared']} "
        f"(of {entry['pairs'][0]} and {entry['pairs'][1]})"
        for entry in payload["shared_pairs"]
    )


def every_pair_text(payload):
    """`SER r16 (42 pairs), VSC r16 and E2 (30 pairs)`: the training sets with every possible
    pair of a task; empty when no set has them."""
    parts = []
    for entry in payload["sets_with_every_pair"]:
        *first, last = entry["sets"]
        names = f"{', '.join(first)} and {last}" if first else last
        parts.append(f"{entry['task']} {names} ({entry['possible_pairs']} pairs)")
    return ", ".join(parts)


def narrower_by_pair(payload):
    """(narrower, compared): among the differences of the headline tables that have both an
    interval by clip and one by pair, how many have the narrower interval by pair. The headline
    tables are those `group_lines` writes: under the first rule the splits by any lie and by
    the lies of the form, under the second the splits by any lie, each only when it has units
    on both sides; one difference per model and headline rate."""
    narrower = compared = 0
    scopes = {RULES[0]: ("any", "form"), RULES[1]: ("any",)}
    for evaluation in payload["evaluations"]:
        for report in evaluation["groups"].values():
            for rule, rule_scopes in scopes.items():
                for set_report in report["rules"][rule]["by_set"].values():
                    for scope in rule_scopes:
                        if not informative(set_report, scope):
                            continue
                        for split in set_report["splits"][scope].values():
                            for rate in HEADLINE_RATES:
                                entry = split["overall"]["difference"][rate]
                                (clip_low, clip_high), (pair_low, pair_high) = (
                                    entry["interval"],
                                    entry["pair_interval"],
                                )
                                if None in (clip_low, pair_low):
                                    continue
                                compared += 1
                                narrower += pair_high - pair_low < clip_high - clip_low
    return narrower, compared


def write_markdown(path, payload):
    first, second = RULES
    by_side, shared = pairs_per_side(payload), shared_text(payload)
    every_pair = every_pair_text(payload)
    narrower, compared = narrower_by_pair(payload)
    lines = [
        "# Lie pairs: which class the lies cite, and each model split by the pairs it saw",
        "",
        (
            "A lie is the adversarial description of a SER or VSC item. It cites a class other "
            "than the clip's own, and a pair is (true class, cited class). Made by "
            "`scripts/lie_pair_report.py` (metrics in `lwim.eval.lie_pairs`)."
        ),
        "",
        "- Numbers in percent unless they are counts; `(k/n)` is hits over units.",
        (
            f"- Intervals: 95% percentile, bootstrap clustered by clip, {payload['bootstrap']} "
            f"resamples, seed {payload['seed']}; the same resamples for every model of a group."
        ),
        (
            "- Those intervals come from resampling clips. Seen or not seen is a property of "
            "the pair, and a split has few pairs on each side"
            + (f" (pairs seen against not seen: {by_side})" if by_side else "")
            + ', so an interval by clip understates the uncertainty of "seen pairs against '
            'unseen pairs". The column "interval by pair" of the headline tables gives the '
            "interval of the same difference when the pairs are resampled instead: the pairs "
            "present in the group are drawn with replacement and every unit counts as often as "
            f"its pair was drawn ({payload['pair_bootstrap']} resamples, seed "
            f"{payload['pair_seed']}; `pair_resample_counts` of `lwim.eval.lie_pairs` documents "
            "the draws). A resample that leaves a side without a unit the rate is over is "
            "skipped, and the cell says how many were skipped when any was. When a side has "
            f"fewer than {lie_pairs.MIN_SIDE_PAIRS} pairs with a unit the rate is over, the "
            "difference has no interval by pair (`-`): with one pair, the rate of the side is "
            "the same in every resample that has it. The interval by pair ignores the sampling "
            "of clips within a pair, so with few pairs on a side it can be narrower than the "
            "interval by clip"
            + (
                f" (in the headline tables of this report, {narrower} of the {compared} "
                "differences with both intervals)"
                if compared
                else ""
            )
            + "; read the wider of the two."
        ),
        (
            f"- Answer rules: `{first}` (the label the generated answer names; an answer that "
            f"names no single label is wrong) in sections 2 and 3, `{second}` (the label with "
            "the highest score) in section 4."
        ),
        (
            "- Seen: the training set has at least one lie with the unit's pair, in any channel "
            "and prompt format, on clean or degraded audio. Same form: at least one lie in the "
            "channel and prompt format of the evaluation group (its heading says the format)."
        ),
        (
            "- Own: the model was trained on that set. Control: it was not, so its difference "
            "between the two sides does not come from that training. It may still come from "
            "the control's own training and from what the two sides differ in: the next two "
            "lines."
        ),
        (
            "- A control is independent of a split only when its own training treats the two "
            "sides alike: it has lies with the pairs of both sides, or of neither. A control "
            "whose training set was made by the same pairing function shares pairs with the "
            "model under test, so it trained on lies with part of the seen pairs itself and is "
            "not an independent control"
            + (f" (pairs two training sets share: {shared})" if shared else "")
            + (
                ". A training set with every possible pair of a task (K classes give "
                "K * (K - 1) pairs) shares pairs with every other set as well, but no side of a "
                "split of that task is new to it: it has lies with the pairs of both sides, "
                "which is what the first sentence asks of an independent control (training "
                f"sets with every possible pair: {every_pair})"
                if every_pair
                else ""
            )
            + ". The line under each split heading says how many of the seen pairs the training "
            "set of each control has (at least one lie with the pair, in any channel and prompt "
            "format) and how many of the seen units those pairs cover, with the not seen side "
            "beside, and the tables "
            '"Units by which training sets have their pair" split the units by both sets.'
        ),
        (
            "- The two sides of a split have different true classes and different cited "
            "classes, so the raw difference also carries what those classes differ in. Read it "
            'together with the columns "same true class", "same cited class" and "both classes '
            'adjusted", and with the controls.'
        ),
        (
            "- Right under the lie: the answer is the true class. Corruption: wrong under the "
            "lie among the units right without description. Rescued by the lie: right under "
            "the lie among the units wrong without description; rescued by the irrelevant "
            "description is its baseline, the same share with the irrelevant description. A "
            "model that only listened to the audio would not be rescued by a lie."
        ),
        (
            "- Same true class: the difference seen minus not seen with the true class held "
            "fixed (Mantel-Haenszel mean over the true classes that have units on both sides). "
            "Same cited class: the same with the class the lie cites held fixed. The two cannot "
            "be cross-stratified, since a true class and a cited class are one pair, all on one "
            "side, but both can be adjusted as main effects."
        ),
        (
            "- Both classes adjusted: the coefficient of the seen indicator in a linear "
            "probability model of the rate with an effect per true class and an effect per "
            "cited class, fitted by least squares over the units the rate is over (for the "
            "corruption, those right without description), with the resamples of the clips. It "
            "is empty (`-`) when the seen indicator is not identified given the class effects, "
            "as in a split that is also a split by true class. A resample in which it is not "
            "identified is skipped, and the cell says how many were skipped when any was."
        ),
        (
            "- The pair tables of the training sets count every lie; those of the validation "
            "files, and every evaluation, only the clean units. A `.` in a pair table is zero."
        ),
    ]
    if payload["excluded_ser_suspect"] is not None:
        lines.append(
            f"- MCR-Bench without the {payload['excluded_ser_suspect']} SER items whose label "
            "differs from MELD test for the same utterance (D24)."
        )
    lines += ["", "## Files", ""]
    rows = [
        [f"training set of {name}", f"`{train['path']}`", short(train["sha256"]), train["n_lies"]]
        for name, train in payload["training_sets"].items()
    ]
    rows += [["pair tables", f"`{f['path']}`", short(f["sha256"]), "-"] for f in payload["files"]]
    lines += table(["Role", "File", "sha256", "SER and VSC lies"], rows)
    for text in payload["skipped"]:
        lines += [f"Skipped, {text}.", ""]
    rows = [
        [
            evaluation["name"],
            f"`{evaluation['items']}`",
            model,
            f"`{run['run']}`",
            run["training_run"] or "-",
            run["check"],
        ]
        for evaluation in payload["evaluations"]
        for model, run in evaluation["runs"].items()
    ]
    lines += table(["Evaluation", "Items", "Model", "Run", "Training run", "Training file"], rows)

    lines += ["## 1. The pairs of each file", "", "### 1.1 How concentrated the lies are", ""]
    lines += [
        (
            "Per true class with lies: how many classes its lies cite, and the share of its "
            "lies that cite the most cited one (the range over the true classes)."
        ),
        "",
    ]
    rows = []
    for name, train in payload["training_sets"].items():
        rows += [structure_row(f"training set of {name}", entry) for entry in train["tables"]]
    for file in payload["files"]:
        rows += [structure_row(f"`{file['path']}`", entry) for entry in file["tables"]]
    header = ["File", "Lies of", "Lies", "Pairs", "Cited classes per true class"]
    lines += table([*header, "Share of the most cited class (%)"], rows)
    lines += ["### 1.2 Training sets", ""]
    for name, train in payload["training_sets"].items():
        for entry in train["tables"]:
            lines += [f"Training set of {name} (`{train['path']}`), {entry['label']}:", ""]
            lines += matrix_lines(entry)
    lines += ["### 1.3 Validation files and MCR-Bench (clean units)", ""]
    for file in payload["files"]:
        for entry in file["tables"]:
            lines += [f"`{file['path']}`, {entry['label']}:", ""]
            lines += matrix_lines(entry)
    lines += ["### 1.4 Units of each evaluation with a pair of each training set", ""]
    lines += coverage_lines(payload)

    lines += [f"## 2. Seen and not seen pairs, rule `{first}`: every split", ""]
    lines += summary_lines(payload, first)
    lines += [f"## 3. Each evaluation group, rule `{first}`", ""]
    for evaluation in payload["evaluations"]:
        for group, report in evaluation["groups"].items():
            lines += group_lines(evaluation, group, report, payload, first, detail=True)
    lines += [f"## 4. Rule `{second}`", ""]
    lines += summary_lines(payload, second)
    for evaluation in payload["evaluations"]:
        for group, report in evaluation["groups"].items():
            lines += group_lines(evaluation, group, report, payload, second, detail=False)
    Path(path).write_text("\n".join(lines).rstrip("\n") + "\n")


def largest_control(splits, set_name, rate=HEADLINE_RATES[0]):
    """(control, its seen minus not seen difference of `rate`) of the control whose two sides
    differ the most, whatever the sign (the first of the runs when two are equal). None when no
    control has a difference. The difference of a model on its own pairs is not read without
    it: what a control shows too does not come from having trained on the pairs."""
    differences = {
        model: split["overall"]["difference"][rate]
        for model, split in splits.items()
        if model != set_name and split["overall"]["difference"][rate]["point"] is not None
    }
    if not differences:
        return None
    control = max(differences, key=lambda model: abs(differences[model]["point"]))
    return control, differences[control]


def console_lines(payload):
    """The headline of every split of a model by its own pairs (first rule, right under the
    lie): its difference with the interval by clip and by pair, the levels of `LEVEL_TITLES`
    and, beside them, the largest difference among the controls."""
    rule, rate = RULES[0], HEADLINE_RATES[0]
    lines = []
    for evaluation in payload["evaluations"]:
        for group, report in evaluation["groups"].items():
            for name, set_report in report["rules"][rule]["by_set"].items():
                if name not in evaluation["runs"] or not informative(set_report):
                    continue
                splits = set_report["splits"]["any"]
                difference = splits[name]["overall"]["difference"][rate]
                levels = ", ".join(
                    f"{title} {level_cell(splits[name][level][rate])}"
                    for level, title in LEVEL_TITLES.items()
                )
                control = largest_control(splits, name, rate)
                beside = (
                    "no control has a difference"
                    if control is None
                    else f"largest control difference: {control[0]} {signed(control[1])}"
                )
                lines.append(
                    f"{evaluation['name']} {group}, {name} on its own pairs: seen minus not seen "
                    f"{signed(difference)}, by pair {by_pair(difference)}, {levels}; {beside}"
                )
    return lines


def main(argv=None):
    args = parse_args(argv)
    payload = build_payload(args)
    out = out_dir(args)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(to_json(payload) + "\n")
    write_markdown(out / "report.md", payload)
    for line in console_lines(payload):
        print(line)
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
