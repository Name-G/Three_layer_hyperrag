"""Create reproducible train / validation / test ID splits.

The input file may be a list of question records, a mapping of question IDs to
records, or a mapping of patient IDs to lists of question records.  The user
chooses every split size explicitly; this script does not impose default
dataset sizes.

Example:
    python scorer/make_split.py --input questions.json \
        --dataset-name "$DATASET_NAME" --dataset-size "$DATASET_SIZE" \
        --train-size "$TRAIN_SIZE" --val-size "$VAL_SIZE" --test-size "$TEST_SIZE" --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, output_file  # noqa: E402


def load_records(path: Path) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [dict(x) for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        if "questions" in obj and isinstance(obj["questions"], list):
            return [dict(x) for x in obj["questions"] if isinstance(x, dict)]
        out = []
        for key, val in obj.items():
            if isinstance(val, list):
                for x in val:
                    if isinstance(x, dict):
                        rec = dict(x)
                        rec.setdefault("id", key)
                        out.append(rec)
            elif isinstance(val, dict):
                rec = dict(val)
                rec.setdefault("id", key)
                out.append(rec)
        return out
    raise SystemExit(f"unsupported input format: {path}")


def stratified_allocate(groups: dict[str, list], quota: int) -> dict[str, list]:
    """Pick ``quota`` items while keeping group proportions approximately equal."""
    if quota <= 0:
        return {k: [] for k in groups}
    total = sum(len(v) for v in groups.values())
    if quota >= total:
        return {k: list(v) for k, v in groups.items()}
    keys = sorted(groups)
    raw = {k: quota * len(groups[k]) / total for k in keys}
    alloc = {k: int(raw[k]) for k in keys}
    left = quota - sum(alloc.values())
    order = sorted(keys, key=lambda k: (raw[k] - alloc[k], len(groups[k])), reverse=True)
    for k in order[:left]:
        alloc[k] += 1
    picked = {}
    for k in keys:
        picked[k] = groups[k][:min(alloc[k], len(groups[k]))]
    return picked


def take_split(ids: list[str], fields: dict[str, dict], quota: int,
               rng: random.Random, stratify_by: str) -> tuple[list[str], list[str]]:
    if quota <= 0:
        return [], list(ids)
    if not stratify_by:
        order = list(ids)
        rng.shuffle(order)
        return order[:quota], order[quota:]
    grouped = defaultdict(list)
    for i in ids:
        grouped[str(fields.get(i, {}).get(stratify_by, "__all__"))].append(i)
    for k in grouped:
        rng.shuffle(grouped[k])
    picked_groups = stratified_allocate(grouped, quota)
    picked = [x for k in sorted(picked_groups) for x in picked_groups[k]]
    picked_set = set(picked)
    rest = [i for i in ids if i not in picked_set]
    return picked, rest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Question/record JSON file")
    add_dataset_args(ap)
    ap.add_argument("--train-size", type=int, required=True, help="Number of training IDs")
    ap.add_argument("--val-size", type=int, default=0, help="Number of validation IDs")
    ap.add_argument("--test-size", type=int, default=0, help="Number of test IDs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stratify-by", default="", help="Optional record field used for stratification")
    ap.add_argument("--out", default="", help="Output split JSON path")
    args = ap.parse_args()

    if args.dataset_size <= 0:
        raise SystemExit("--dataset-size must be positive")
    if args.train_size < 0 or args.val_size < 0 or args.test_size < 0:
        raise SystemExit("split sizes must be non-negative")
    total = args.train_size + args.val_size + args.test_size
    if total <= 0:
        raise SystemExit("at least one split size must be positive")

    records = load_records(resolve(args.input))
    if len(records) != args.dataset_size:
        raise SystemExit(
            f"dataset size mismatch: --dataset-size={args.dataset_size}, "
            f"but input contains {len(records)} records"
        )
    fields, ids = {}, []
    for idx, rec in enumerate(records):
        qid = str(rec.get("id", f"item_{idx}"))
        if qid in fields:
            raise SystemExit(f"duplicate record id: {qid}")
        fields[qid] = rec
        ids.append(qid)
    if total > len(ids):
        raise SystemExit(f"split sizes sum to {total}, larger than dataset size {len(ids)}")

    rng = random.Random(args.seed)
    train_ids, rest = take_split(ids, fields, args.train_size, rng, args.stratify_by)
    val_ids, rest = take_split(rest, fields, args.val_size, rng, args.stratify_by)
    test_ids, unused = take_split(rest, fields, args.test_size, rng, args.stratify_by)

    out_path = resolve(args.out) if args.out else output_file(OUTPUT_ROOT, args, "split")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_name": args.dataset_name,
        "dataset_size": args.dataset_size,
        "seed": args.seed,
        "stratify_by": args.stratify_by or None,
        "counts": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids),
            "unused": len(unused),
        },
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"split train={len(train_ids)} val={len(val_ids)} test={len(test_ids)} "
        f"unused={len(unused)} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
