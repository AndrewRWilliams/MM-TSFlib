#!/usr/bin/env python3
import os
import re
import sys
import argparse
from collections import defaultdict
from datasets import load_dataset, DatasetDict

"""
Create HF DatasetDicts from triplets of JSONL files distributed across:
  - logged_data_train_merged/  (files end with _train.jsonl)
  - logged_data_valid_merged/  (files end with _val.jsonl)
  - logged_data_test_merged/   (files end with _test.jsonl)

Each triplet with the same basename (before the suffix) becomes one DatasetDict
with splits: train / validation / test, saved to: ./hf_datasets/<basename>/
"""

SUFFIX_SPLIT_MAP = {
    "train": "train",
    "val": "validation",
    "test": "test",
}

FNAME_RX = re.compile(r"^(?P<base>.+?)_(?P<tag>train|val|test)\.jsonl$")


def index_dir(dir_path: str, tag: str):
    """
    Return mapping {basename -> fullpath} for files in dir_path
    with expected suffix tag (train|val|test).
    """
    out = {}
    if not os.path.isdir(dir_path):
        return out
    for f in os.listdir(dir_path):
        if not f.endswith(".jsonl"):
            continue
        m = FNAME_RX.match(f)
        if not m:
            continue
        if m.group("tag") != tag:
            continue
        base = m.group("base")
        out[base] = os.path.join(dir_path, f)
    return out


def build_triplets(train_dir, val_dir, test_dir):
    """
    Build mapping {base -> {split_name: filepath}} where split_name in
    {'train','validation','test'} depending on availability.
    """
    train_map = index_dir(train_dir, "train")
    val_map = index_dir(val_dir, "val")
    test_map = index_dir(test_dir, "test")

    all_bases = set(train_map) | set(val_map) | set(test_map)
    bundles = {}
    for base in sorted(all_bases):
        files = {}
        if base in train_map:
            files["train"] = train_map[base]
        if base in val_map:
            files["validation"] = val_map[base]
        if base in test_map:
            files["test"] = test_map[base]
        bundles[base] = files
    return bundles


def make_outdir(root: str, name: str) -> str:
    out_dir = os.path.join(root, name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir


def main():
    ap = argparse.ArgumentParser(
        description="Convert merged JSONLs into HF DatasetDicts (train/validation/test)."
    )
    ap.add_argument(
        "--train_dir",
        default="logged_data_train_merged",
        help="Dir with *_train.jsonl files",
    )
    ap.add_argument(
        "--val_dir",
        default="logged_data_valid_merged",
        help="Dir with *_val.jsonl files",
    )
    ap.add_argument(
        "--test_dir",
        default="logged_data_test_merged",
        help="Dir with *_test.jsonl files",
    )
    ap.add_argument(
        "--out_root", default="./hf_datasets", help="Root dir to save DatasetDicts"
    )
    ap.add_argument(
        "--dry_run", action="store_true", help="List planned outputs without writing"
    )
    args = ap.parse_args()

    bundles = build_triplets(args.train_dir, args.val_dir, args.test_dir)
    if not bundles:
        print(
            "No matching JSONL files found. Check your directories and suffixes (_train/_val/_test)."
        )
        sys.exit(1)

    os.makedirs(args.out_root, exist_ok=True)

    # Track which splits exist per base for summary
    summary = defaultdict(set)

    for base, split_files in bundles.items():
        if not split_files:
            continue

        data_files = dict(split_files)

        print(f"\n=== Building dataset '{base}' with splits: {list(data_files.keys())}")
        for k, v in data_files.items():
            print(f"  - {k}: {v}")
            summary[base].add(k)

        if args.dry_run:
            continue

        ds_dict = load_dataset("json", data_files=data_files)

        out_dir = make_outdir(args.out_root, base)
        ds_dict.save_to_disk(out_dir)
        print(f"✅ Saved DatasetDict to {out_dir}")

    # Summary of splits per dataset, flagging missing ones
    print("\n=== Split Summary ===")
    expected = ["train", "validation", "test"]
    for base in sorted(bundles.keys()):
        got = summary.get(base, set())
        status = []
        for s in expected:
            status.append(f"{s.upper()} {'✅' if s in got else '❌ MISSING'}")
        print(f"{base}: " + " | ".join(status))

    print("\nDone.")


if __name__ == "__main__":
    main()
