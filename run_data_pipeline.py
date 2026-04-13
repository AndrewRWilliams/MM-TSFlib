#!/usr/bin/env python3
"""End-to-end helper to refresh merged logs, stage the HF repo, and upload it."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = (
    ("train", ROOT / "logged_data_train", ROOT / "logged_data_train_merged"),
    ("val", ROOT / "logged_data_valid", ROOT / "logged_data_valid_merged"),
    ("test", ROOT / "logged_data_test", ROOT / "logged_data_test_merged"),
)
STAGE_DIR = ROOT / "_staging_time_mmd"


def run(cmd: list[str], *, cwd: Path = ROOT) -> None:
    display = " ".join(cmd)
    print(f"\n>> {display}")
    subprocess.run(cmd, cwd=str(cwd), check=True)


def delete_stage_dir() -> None:
    if STAGE_DIR.exists():
        print(f"Removing existing staging directory: {STAGE_DIR}")
        shutil.rmtree(STAGE_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh and publish the dataset")
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Do everything except the final Hugging Face upload",
    )
    parser.add_argument(
        "--skip-hf-cache",
        action="store_true",
        help="Skip rebuilding the local HF save_to_disk snapshots",
    )
    parser.add_argument(
        "--keep-stage",
        action="store_true",
        help="Reuse the existing staging directory instead of recreating it",
    )
    args = parser.parse_args()

    for flag, input_dir, output_dir in SPLITS:
        run(
            [
                sys.executable,
                "gather_batch_files.py",
                "--input_dir",
                str(input_dir),
                "--output_dir",
                str(output_dir),
                "--flag",
                flag,
            ]
        )

    if not args.skip_hf_cache:
        run([sys.executable, "convert_jsonl_to_hf.py"])

    if not args.keep_stage:
        delete_stage_dir()
    run([sys.executable, "stage_repo.py"])
    run([sys.executable, "create_configs_json.py"])

    if not args.skip_upload:
        run([sys.executable, "upload_to_hf.py"])
    else:
        print("Skipping upload step (requested by --skip-upload)")


if __name__ == "__main__":
    main()
