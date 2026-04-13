# stage_repo.py
import os, re, shutil

TRAIN_DIR = "logged_data_train_merged"
VAL_DIR = "logged_data_valid_merged"
TEST_DIR = "logged_data_test_merged"
STAGE_DIR = "_staging_time_mmd"

os.makedirs(os.path.join(STAGE_DIR, "data"), exist_ok=True)


def copy_split(split_dir, split_name):
    if not os.path.isdir(split_dir):
        return
    for f in os.listdir(split_dir):
        if not f.endswith(".jsonl"):
            continue
        base = re.sub(r"_(train|val|test)\.jsonl$", "", f)
        dst = os.path.join(STAGE_DIR, "data", base)
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(
            os.path.join(split_dir, f), os.path.join(dst, f"{split_name}.jsonl")
        )


copy_split(TRAIN_DIR, "train")
copy_split(VAL_DIR, "validation")
copy_split(TEST_DIR, "test")

shutil.copy2("time_mmd_multi.py", os.path.join(STAGE_DIR, "time_mmd_multi.py"))
with open(os.path.join(STAGE_DIR, "README.md"), "w", encoding="utf-8") as w:
    w.write(
        "# Time-MMD Multi-Config\n"
        "Each subfolder in `data/` is a config containing three JSONL files:"
        " `train.jsonl`, `validation.jsonl`, and `test.jsonl`.\n\n"
        "Each record now includes `batch_x_timestamps_datetime64_ns` and "
        "`batch_y_timestamps_datetime64_ns` fields capturing the absolute"
        " timestamps (nanoseconds since epoch) for the observed and forecast"
        " horizons, alongside the existing numerical series and prompt text.\n"
    )

print("Staged at", STAGE_DIR)
