#!/usr/bin/env python3
import argparse
import json
import os
import re

# filename pattern: {dataset}_predLen_{predLen}_batch_{batchIdx}_log.jsonl
PATTERN = re.compile(
    r"^(?P<dataset>.+)_predLen_(?P<predlen>\d+)_batch_(?P<batch>\d+)_(?P<split>train|test|valid|log)\.jsonl$"
)


def normalize_timeseries_shape(seq):
    """
    Ensure a reasonable shape for time-series:
      - if seq is [t] of numbers → return as-is
      - if seq is [t] of [d], and d==1 for all → flatten to [t]
      - if seq is [t] of [d] with d>=2 → return as T x D
      - if d varies across timesteps → pad to max D with None
    """
    # fast path: already 1D numeric
    if seq and all(isinstance(x, (int, float)) or x is None for x in seq):
        return seq

    # treat scalars as length-1 vectors
    rows = []
    max_d = 1
    for step in seq:
        if isinstance(step, (int, float)) or step is None:
            row = [step]
        elif isinstance(step, (list, tuple)):
            row = list(step)
        else:
            raise TypeError(f"Unsupported timestep type: {type(step)}")
        rows.append(row)
        if len(row) > max_d:
            max_d = len(row)

    # if all rows are length 1 → flatten to 1D
    if max_d == 1:
        return [r[0] if r else None for r in rows]

    # otherwise, pad each row to max_d with None and keep T x D
    norm = []
    for r in rows:
        if len(r) < max_d:
            r = r + [None] * (max_d - len(r))
        norm.append(r)
    return norm


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input_dir", default="/home/toolkit/MM-TSFlib/logged_data_test_batches"
    )
    ap.add_argument("--output_dir", default="/home/toolkit/MM-TSFlib/logged_data_test")
    ap.add_argument(
        "--merge", choices=["mean", "sum", "first", "weighted"], default="mean"
    )
    ap.add_argument(
        "--weights",
        type=str,
        default=None,
        help="comma-separated weights for 'weighted' (e.g. '0.7,0.3')",
    )
    ap.add_argument(
        "--keep-raw",
        action="store_true",
        help="keep original batch_x/batch_y as batch_x_raw/batch_y_raw",
    )
    ap.add_argument("--flag", choices=["train", "val", "test"], default="test")
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    weights = None
    if args.merge == "weighted":
        if not args.weights:
            raise ValueError("Provide --weights for method='weighted'")
        weights = [float(x) for x in args.weights.split(",")]

    # group files by (dataset, predLen)
    groups = {}
    for fname in os.listdir(args.input_dir):
        m = PATTERN.match(fname)
        if not m:
            continue
        key = (m["dataset"], m["predlen"])
        groups.setdefault(key, []).append((int(m["batch"]), fname))

    for (dataset, predlen), files in groups.items():
        files.sort(key=lambda x: x[0])  # by batch index
        out_path = os.path.join(
            args.output_dir, f"{dataset}_predLen_{predlen}_{args.flag}.jsonl"
        )
        with open(out_path, "w", encoding="utf-8") as out_f:
            for _, fname in files:
                in_path = os.path.join(args.input_dir, fname)
                with open(in_path, "r", encoding="utf-8") as in_f:
                    for line in in_f:
                        obj = json.loads(line)

                        # optionally keep raw
                        if args.keep_raw:
                            obj["batch_x_raw"] = obj["batch_x"]
                            obj["batch_y_raw"] = obj["batch_y"]

                        # merge feature dimension per timestep → 1D
                        obj["batch_x"] = normalize_timeseries_shape(obj["batch_x"])
                        obj["batch_y"] = normalize_timeseries_shape(obj["batch_y"])

                        out_f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        print(f"✅ wrote {out_path}")


if __name__ == "__main__":
    main()
