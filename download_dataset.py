import argparse
import os
import sys
from typing import Iterable
from datasets import load_dataset


def _pick_uid_column(columns: Iterable[str]) -> str:
    candidates = (
        "sha256",
        "objaverse_uid",
        "objaverse_id",
        "uid",
        "object_uid",
        "object_id",
        "mesh_uid",
        "mesh_id",
    )
    for name in candidates:
        if name in columns:
            return name
    raise ValueError(
        "Could not find an Objaverse UID column. "
        f"Available columns: {list(columns)}"
    )


def _source_from_config(config_name: str) -> str | None:
    config = config_name.lower()
    if "sketchfab" in config:
        return "sketchfab"
    if "github" in config:
        return "github"
    if "thingiverse" in config:
        return "thingiverse"
    if "smithsonian" in config:
        return "smithsonian"
    return None


def _source_from_identifier(file_identifier: str) -> str:
    fid = file_identifier.lower()
    if "sketchfab.com" in fid:
        return "sketchfab"
    if "github.com" in fid:
        return "github"
    if "thingiverse.com" in fid:
        return "thingiverse"
    if "smithsonian" in fid or "si.edu" in fid:
        return "smithsonian"
    raise ValueError(f"Could not infer source from file_identifier: {file_identifier}")


def _download_objaverse_xl_meshes(
    ds,
    output_dir: str,
    limit: int | None,
    processes: int,
    config_name: str,
) -> None:
    try:
        import objaverse.xl as oxl  # type: ignore
    except ImportError:
        print(
            "Missing dependency: objaverse-xl. "
            "Install with `pip install objaverse-xl` and re-run.",
            file=sys.stderr,
        )
        return
    try:
        import pandas as pd  # type: ignore
    except ImportError:
        print(
            "Missing dependency: pandas. "
            "Install with `pip install pandas` and re-run.",
            file=sys.stderr,
        )
        return

    required_cols = ("file_identifier", "sha256")
    missing = [col for col in required_cols if col not in ds.column_names]
    if missing:
        raise ValueError(
            "Objaverse-XL download requires columns "
            f"{required_cols}, but missing {missing}."
        )

    file_ids = ds["file_identifier"]
    sha256s = ds["sha256"]
    if limit is not None:
        file_ids = file_ids[:limit]
        sha256s = sha256s[:limit]

    pairs = [(fid, sha) for fid, sha in zip(file_ids, sha256s) if fid and sha]
    if not pairs:
        print("No valid Objaverse-XL identifiers found.", file=sys.stderr)
        return

    fixed_source = _source_from_config(config_name)
    if fixed_source is None:
        sources = [_source_from_identifier(fid) for fid, _ in pairs]
    else:
        sources = [fixed_source] * len(pairs)
    objects = pd.DataFrame(
        {
            "fileIdentifier": [fid for fid, _ in pairs],
            "source": sources,
            "sha256": [sha for _, sha in pairs],
        }
    )

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Downloading {len(objects)} Objaverse-XL meshes to {output_dir}...")
    oxl.download_objects(objects, download_dir=output_dir, processes=processes)


def _download_objaverse_meshes(
    ds,
    output_dir: str,
    limit: int | None,
    uid_column: str | None,
    processes: int,
) -> None:
    try:
        import objaverse  # type: ignore
    except ImportError:
        print(
            "Missing dependency: objaverse. "
            "Install with `pip install objaverse` and re-run.",
            file=sys.stderr,
        )
        return

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    objaverse._VERSIONED_PATH = output_dir
    if uid_column is None:
        uid_column = _pick_uid_column(ds.column_names)
    elif uid_column not in ds.column_names:
        raise ValueError(
            f"Requested UID column '{uid_column}' not found. "
            f"Available columns: {list(ds.column_names)}"
        )
    uids = [uid for uid in ds[uid_column] if uid]
    if limit is not None:
        uids = uids[:limit]
    if not uids:
        print("No UIDs found to download.", file=sys.stderr)
        return

    print(f"Downloading {len(uids)} Objaverse meshes to {output_dir}...")
    objaverse.load_objects(uids, download_processes=processes)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download TRELLIS-500K metadata and Objaverse meshes."
    )
    parser.add_argument(
        "--config",
        default="ObjaverseXL (sketchfab)",
        help="TRELLIS config to download.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of meshes to download.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/trellis-500k",
        help="Where to store the TRELLIS dataset metadata.",
    )
    parser.add_argument(
        "--mesh-dir",
        default="meshes/objaverse",
        help="Where to store downloaded Objaverse meshes.",
    )
    parser.add_argument(
        "--uid-column",
        default=None,
        help="Column name containing Objaverse UIDs (e.g. sha256).",
    )
    parser.add_argument(
        "--processes",
        type=int,
        default=1,
        help="Number of parallel download processes to use.",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "objaverse", "objaverse-xl"),
        default="auto",
        help="Which backend to use for mesh downloads.",
    )
    args = parser.parse_args()

    ds = load_dataset("JeffreyXiang/TRELLIS-500K", args.config, split="train")
    ds.save_to_disk(args.data_dir)
    provider = args.provider
    if provider == "auto":
        if args.config.lower().startswith("objaversexl"):
            provider = "objaverse-xl"
        else:
            provider = "objaverse"
    if provider == "objaverse-xl":
        _download_objaverse_xl_meshes(
            ds, args.mesh_dir, args.limit, args.processes, args.config
        )
    else:
        _download_objaverse_meshes(
            ds, args.mesh_dir, args.limit, args.uid_column, args.processes
        )


if __name__ == "__main__":
    main()
