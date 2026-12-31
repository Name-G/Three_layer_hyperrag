"""Dataset identity helpers shared by CLI scripts.

Dataset name and size are supplied by the user on the command line.  Generated
output directories and file names include both values so that runs on different
dataset sizes never overwrite each other.
"""
from __future__ import annotations

import re
from pathlib import Path


def add_dataset_args(parser, required: bool = True) -> None:
    """Add ``--dataset-name`` and ``--dataset-size`` to an argument parser."""
    parser.add_argument(
        "--dataset-name",
        required=required,
        help="User-defined dataset name, e.g. ehrnoteqa, three_layer_ckm, bench_medical",
    )
    parser.add_argument(
        "--dataset-size",
        type=int,
        required=required,
        help="User-specified number of questions/items in this dataset run",
    )


def dataset_slug(args) -> str:
    """Return ``<dataset-name>_<dataset-size>`` normalized for file names."""
    if not getattr(args, "dataset_name", ""):
        raise SystemExit("--dataset-name is required")
    size = int(getattr(args, "dataset_size", 0))
    if size <= 0:
        raise SystemExit("--dataset-size must be a positive integer")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(args.dataset_name)).strip("._-")
    if not name:
        raise SystemExit("--dataset-name must contain letters or digits")
    return f"{name}_{size}"


def validate_dataset_size(args, actual: int, item: str = "items") -> None:
    """Fail when the loaded number of items differs from the user-set size."""
    expected = int(args.dataset_size)
    if expected != int(actual):
        raise SystemExit(
            f"dataset size mismatch: --dataset-size={expected}, "
            f"but input contains {actual} {item}"
        )


def dataset_dir(base: str | Path, args) -> Path:
    """Output directory for one dataset run: ``<base>/<dataset-name>_<size>``."""
    return Path(base) / dataset_slug(args)


def output_file(base: str | Path, args, stage: str, variant: str = "",
                ext: str = ".json") -> Path:
    """Output file path whose file name contains dataset name and size.

    Example: ``outputs/<dataset-name>_<size>/ret_builder_<dataset-name>_<size>.json``.
    """
    slug = dataset_slug(args)
    stem = f"{stage}_{variant}" if variant else stage
    return dataset_dir(base, args) / f"{stem}_{slug}{ext}"


def output_stem(args, stage: str, variant: str = "") -> str:
    slug = dataset_slug(args)
    stem = f"{stage}_{variant}" if variant else stage
    return f"{stem}_{slug}"
