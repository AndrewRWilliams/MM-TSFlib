import argparse
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path


TASK_GROUPS = {
    "Agriculture": {
        "data_path": "US_RetailBroilerComposite_Month.csv",
        "freq": "monthly",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Climate": {
        "data_path": "US_precipitation_month.csv",
        "freq": "monthly",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Economy": {
        "data_path": "US_TradeBalance_Month.csv",
        "freq": "monthly",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Energy": {
        "data_path": "US_GasolinePrice_Week.csv",
        "freq": "weekly",
        "seq_len": 36,
        "label_len": 18,
        "pred_lens": [12, 24, 36, 48],
    },
    "Environment": {
        "data_path": "NewYork_AQI_Day.csv",
        "freq": "daily",
        "seq_len": 96,
        "label_len": 48,
        "pred_lens": [48, 96, 192, 336],
    },
    "Public_Health": {
        "data_path": "US_FLURATIO_Week.csv",
        "freq": "weekly",
        "seq_len": 36,
        "label_len": 18,
        "pred_lens": [12, 24, 36, 48],
    },
    "Security": {
        "data_path": "US_FEMAGrant_Month.csv",
        "freq": "monthly",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "SocialGood": {
        "data_path": "Unadj_UnemploymentRate_ALL_processed.csv",
        "freq": "monthly",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Traffic": {
        "data_path": "US_VMT_Month.csv",
        "freq": "monthly",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
}


@dataclass(frozen=True)
class Task:
    domain: str
    root_path: str
    data_path: str
    seq_len: int
    label_len: int
    pred_len: int


def build_tasks(data_root: Path) -> list[Task]:
    tasks = []
    for domain, cfg in TASK_GROUPS.items():
        for pred_len in cfg["pred_lens"]:
            tasks.append(
                Task(
                    domain=domain,
                    root_path=str((data_root / domain).resolve()),
                    data_path=cfg["data_path"],
                    seq_len=cfg["seq_len"],
                    label_len=cfg["label_len"],
                    pred_len=pred_len,
                )
            )
    return tasks


def run_worker(
    gpu_id: int,
    task_queue: queue.Queue,
    args: argparse.Namespace,
    log_dir: Path,
) -> None:
    python_exe = Path(args.python)
    run_py = Path(args.run_py)
    while True:
        try:
            task = task_queue.get_nowait()
        except queue.Empty:
            return

        model_id = f"{task.domain}_dcft_{args.eval_tag}_{args.seed}_{task.seq_len}_{task.pred_len}"
        log_path = log_dir / f"gpu{gpu_id}_{task.domain}_pl{task.pred_len}.log"
        cmd = [
            str(python_exe),
            str(run_py),
            "--task_name",
            "long_term_forecast",
            "--is_training",
            "0",
            "--model",
            "DualChronos",
            "--model_id",
            model_id,
            "--des",
            args.des,
            "--data",
            "custom",
            "--root_path",
            task.root_path,
            "--data_path",
            task.data_path,
            "--features",
            "S",
            "--target",
            "OT",
            "--seq_len",
            str(task.seq_len),
            "--label_len",
            str(task.label_len),
            "--pred_len",
            str(task.pred_len),
            "--seed",
            str(args.seed),
            "--text_len",
            str(args.text_len),
            "--llm_model",
            "BERT",
            "--dualchronos_checkpoint_path",
            args.checkpoint_path,
            "--dualchronos_repo_path",
            args.dualchronos_repo_path,
            "--dualchronos_chronos_model_size",
            args.dualchronos_chronos_model_size,
            "--dualchronos_num_samples",
            str(args.dualchronos_num_samples),
            "--dualchronos_reduction",
            args.dualchronos_reduction,
            "--dualchronos_torch_dtype",
            args.dualchronos_torch_dtype,
        ]
        if args.blank_test_context:
            cmd.append("--blank_test_context")
            cmd.extend(["--blank_test_context_value", args.blank_test_context_value])
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        with log_path.open("w") as handle:
            handle.write("CMD: " + " ".join(cmd) + "\n\n")
            handle.flush()
            process = subprocess.run(
                cmd,
                cwd=str(run_py.parent),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        if process.returncode != 0:
            raise RuntimeError(
                f"Evaluation failed for {task.domain} pred_len={task.pred_len} on GPU {gpu_id}. "
                f"See {log_path}"
            )
        task_queue.task_done()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned DualChronos checkpoint on MM-TSFlib test sets")
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--eval_tag", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--python", default="/home/toolkit/MM-TSFlib/.venv/bin/python")
    parser.add_argument("--run_py", default="/home/toolkit/MM-TSFlib/run.py")
    parser.add_argument("--data_root", default="/home/toolkit/MM-TSFlib/data")
    parser.add_argument("--dualchronos_repo_path", default="/home/toolkit/research-xc-llm-time")
    parser.add_argument("--dualchronos_chronos_model_size", default="large")
    parser.add_argument("--dualchronos_num_samples", type=int, default=25)
    parser.add_argument("--dualchronos_reduction", default="median")
    parser.add_argument("--dualchronos_torch_dtype", default="bfloat16")
    parser.add_argument("--text_len", type=int, default=4)
    parser.add_argument("--blank_test_context", action="store_true")
    parser.add_argument("--blank_test_context_value", default="No additional context.")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--des", default="DualChronosFT")
    parser.add_argument("--log_root", default="/home/toolkit/MM-TSFlib/run_logs/finetune_eval")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_root).resolve() / args.eval_tag
    log_dir.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks(Path(args.data_root).resolve())
    task_queue: queue.Queue = queue.Queue()
    for task in tasks:
        task_queue.put(task)

    threads = []
    start = time.time()
    for gpu_id in args.gpus:
        thread = threading.Thread(
            target=run_worker,
            args=(gpu_id, task_queue, args, log_dir),
            daemon=False,
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    elapsed = time.time() - start
    summary_path = log_dir / "summary.txt"
    with summary_path.open("w") as handle:
        handle.write(f"checkpoint_path={args.checkpoint_path}\n")
        handle.write(f"eval_tag={args.eval_tag}\n")
        handle.write(f"elapsed_seconds={elapsed:.2f}\n")
        handle.write(f"tasks={len(tasks)}\n")


if __name__ == "__main__":
    main()
