import argparse
import json
import math
import os
import queue
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional, Set


TASK_GROUPS = {
    "Agriculture": {
        "data_path": "US_RetailBroilerComposite_Month.csv",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Climate": {
        "data_path": "US_precipitation_month.csv",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Economy": {
        "data_path": "US_TradeBalance_Month.csv",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Energy": {
        "data_path": "US_GasolinePrice_Week.csv",
        "seq_len": 36,
        "label_len": 18,
        "pred_lens": [12, 24, 36, 48],
    },
    "Environment": {
        "data_path": "NewYork_AQI_Day.csv",
        "seq_len": 96,
        "label_len": 48,
        "pred_lens": [48, 96, 192, 336],
    },
    "Public_Health": {
        "data_path": "US_FLURATIO_Week.csv",
        "seq_len": 36,
        "label_len": 18,
        "pred_lens": [12, 24, 36, 48],
    },
    "Security": {
        "data_path": "US_FEMAGrant_Month.csv",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "SocialGood": {
        "data_path": "Unadj_UnemploymentRate_ALL_processed.csv",
        "seq_len": 8,
        "label_len": 4,
        "pred_lens": [6, 8, 10, 12],
    },
    "Traffic": {
        "data_path": "US_VMT_Month.csv",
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


def build_tasks(
    data_root: Path,
    domain_filter: Optional[Set[str]] = None,
    pred_len_filter: Optional[Set[int]] = None,
) -> list[Task]:
    tasks: list[Task] = []
    for domain, cfg in TASK_GROUPS.items():
        if domain_filter and domain not in domain_filter:
            continue
        for pred_len in cfg["pred_lens"]:
            if pred_len_filter and pred_len not in pred_len_filter:
                continue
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


def build_setting(args: argparse.Namespace, task: Task) -> str:
    model_id = f"{task.domain}_{args.run_tag}_{args.seed}_{task.seq_len}_{task.pred_len}"
    return (
        f"long_term_forecast_{model_id}_{args.model}_custom_"
        f"ftS_sl{task.seq_len}_ll{task.label_len}_pl{task.pred_len}_"
        f"dm512_nh8_el2_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_{args.des}_0"
    )


def task_key(task: Task) -> str:
    return f"{task.domain}|pl{task.pred_len}"


def write_state(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    tmp_path.replace(path)


def build_run_command(
    args: argparse.Namespace,
    task: Task,
    gpu_id: int,
) -> list[str]:
    python_exe = Path(args.python)
    run_py = Path(args.run_py)
    model_id = f"{task.domain}_{args.run_tag}_{args.seed}_{task.seq_len}_{task.pred_len}"
    cmd = [
        str(python_exe),
        str(run_py),
        "--task_name",
        "long_term_forecast",
        "--is_training",
        "1",
        "--model",
        args.model,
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
        args.llm_model,
        "--train_epochs",
        str(args.train_epochs),
        "--patience",
        str(args.patience),
        "--batch_size",
        str(args.batch_size),
        "--num_workers",
        str(args.num_workers),
        "--learning_rate",
        str(args.learning_rate),
        "--prompt_weight",
        str(args.prompt_weight),
        "--pool_type",
        args.pool_type,
        "--use_fullmodel",
        str(args.use_fullmodel),
        "--save_name",
        args.save_name,
        "--disable_train_window_logging",
        "--disable_val_window_logging",
    ]
    if args.disable_test_window_logging:
        cmd.append("--disable_test_window_logging")
    if args.model == "ETSformer":
        cmd.extend(["--d_layers", str(args.e_layers)])
        top_k = min(5, max(1, task.seq_len // 2 - 1))
        cmd.extend(["--top_k", str(top_k)])
    if args.model == "SegRNN":
        seg_len = math.gcd(task.seq_len, task.pred_len)
        cmd.extend(["--seg_len", str(max(seg_len, 1))])
    if args.use_amp:
        cmd.append("--use_amp")
    return cmd


def run_worker(
    gpu_id: int,
    task_queue: queue.Queue,
    args: argparse.Namespace,
    log_dir: Path,
    state_path: Path,
    state_lock: threading.Lock,
    state: dict,
) -> None:
    run_py = Path(args.run_py)
    while True:
        try:
            task = task_queue.get_nowait()
        except queue.Empty:
            return

        key = task_key(task)
        setting = build_setting(args, task)
        result_dir = Path(args.results_root) / setting
        if (result_dir / "metrics.npy").exists():
            with state_lock:
                state["tasks"][key] = {
                    "status": "skipped_existing",
                    "task": asdict(task),
                    "attempts": 0,
                    "gpu": gpu_id,
                }
                write_state(state_path, state)
            task_queue.task_done()
            continue

        attempts = 0
        while attempts <= args.max_retries:
            attempts += 1
            cmd = build_run_command(args, task, gpu_id)
            log_path = log_dir / f"gpu{gpu_id}_{task.domain}_pl{task.pred_len}_attempt{attempts}.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            started_at = time.time()

            with state_lock:
                state["tasks"][key] = {
                    "status": "running",
                    "task": asdict(task),
                    "attempts": attempts,
                    "gpu": gpu_id,
                    "log_path": str(log_path),
                    "started_at": started_at,
                }
                write_state(state_path, state)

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

            duration = time.time() - started_at
            if process.returncode == 0:
                with state_lock:
                    state["tasks"][key] = {
                        "status": "completed",
                        "task": asdict(task),
                        "attempts": attempts,
                        "gpu": gpu_id,
                        "log_path": str(log_path),
                        "duration_seconds": round(duration, 2),
                        "completed_at": time.time(),
                    }
                    write_state(state_path, state)
                break

            with state_lock:
                state["tasks"][key] = {
                    "status": "failed_attempt",
                    "task": asdict(task),
                    "attempts": attempts,
                    "gpu": gpu_id,
                    "log_path": str(log_path),
                    "duration_seconds": round(duration, 2),
                    "return_code": process.returncode,
                }
                write_state(state_path, state)

            if attempts > args.max_retries:
                if args.fail_fast:
                    raise RuntimeError(
                        f"Train/eval failed for {task.domain} pred_len={task.pred_len} "
                        f"on GPU {gpu_id}. See {log_path}"
                    )
                with state_lock:
                    state["tasks"][key] = {
                        "status": "failed",
                        "task": asdict(task),
                        "attempts": attempts,
                        "gpu": gpu_id,
                        "log_path": str(log_path),
                        "duration_seconds": round(duration, 2),
                        "return_code": process.returncode,
                    }
                    write_state(state_path, state)
                break

        task_queue.task_done()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and test a native MM-TSFlib model on the 36-task TimeMMD grid"
    )
    parser.add_argument("--run_tag", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--model", default="Informer")
    parser.add_argument("--llm_model", default="BERT")
    parser.add_argument("--python", default="/home/toolkit/MM-TSFlib/.venv/bin/python")
    parser.add_argument("--run_py", default="/home/toolkit/MM-TSFlib/run.py")
    parser.add_argument("--data_root", default="/home/toolkit/MM-TSFlib/data")
    parser.add_argument("--results_root", default="/home/toolkit/MM-TSFlib/results")
    parser.add_argument(
        "--log_root", default="/home/toolkit/MM-TSFlib/run_logs/native_train_eval"
    )
    parser.add_argument(
        "--save_name",
        default="/home/toolkit/MM-TSFlib/result_native_train_eval.txt",
    )
    parser.add_argument("--des", default="NativeTrainEval")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--text_len", type=int, default=4)
    parser.add_argument("--train_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--prompt_weight", type=float, default=0.1)
    parser.add_argument("--pool_type", default="avg")
    parser.add_argument("--use_fullmodel", type=int, default=0)
    parser.add_argument("--e_layers", type=int, default=2)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--max_retries", type=int, default=1)
    parser.add_argument("--fail_fast", action="store_true")
    parser.add_argument("--domains", nargs="*")
    parser.add_argument("--pred_lens", nargs="*", type=int)
    parser.add_argument("--disable_test_window_logging", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    log_dir = Path(args.log_root).resolve() / args.run_tag
    log_dir.mkdir(parents=True, exist_ok=True)

    domain_filter = set(args.domains) if args.domains else None
    pred_len_filter = set(args.pred_lens) if args.pred_lens else None
    tasks = build_tasks(Path(args.data_root).resolve(), domain_filter, pred_len_filter)
    if not tasks:
        raise SystemExit("No tasks matched the requested filters.")

    task_queue: queue.Queue = queue.Queue()
    for task in tasks:
        task_queue.put(task)

    state_path = log_dir / "state.json"
    state = {
        "run_tag": args.run_tag,
        "model": args.model,
        "llm_model": args.llm_model,
        "created_at": time.time(),
        "task_count": len(tasks),
        "tasks": {},
    }
    state_lock = threading.Lock()
    write_state(state_path, state)

    threads = []
    start = time.time()
    for gpu_id in args.gpus:
        thread = threading.Thread(
            target=run_worker,
            args=(gpu_id, task_queue, args, log_dir, state_path, state_lock, state),
            daemon=False,
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    elapsed = time.time() - start
    with state_lock:
        state["elapsed_seconds"] = round(elapsed, 2)
        state["completed_at"] = time.time()
        write_state(state_path, state)

    summary_path = log_dir / "summary.txt"
    task_states = list(state["tasks"].values())
    completed = sum(item["status"] == "completed" for item in task_states)
    skipped = sum(item["status"] == "skipped_existing" for item in task_states)
    failed = sum(item["status"] == "failed" for item in task_states)
    with summary_path.open("w") as handle:
        handle.write(f"run_tag={args.run_tag}\n")
        handle.write(f"model={args.model}\n")
        handle.write(f"llm_model={args.llm_model}\n")
        handle.write(f"elapsed_seconds={elapsed:.2f}\n")
        handle.write(f"tasks={len(tasks)}\n")
        handle.write(f"completed={completed}\n")
        handle.write(f"skipped_existing={skipped}\n")
        handle.write(f"failed={failed}\n")

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
