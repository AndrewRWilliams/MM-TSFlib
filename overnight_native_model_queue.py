import argparse
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


DEFAULT_MODELS = [
    "TimesNet",
    "Autoformer",
    "Transformer",
    "Nonstationary_Transformer",
    "DLinear",
    "FEDformer",
    "Informer",
    "LightTS",
    "Reformer",
    "ETSformer",
    "PatchTST",
    "Pyraformer",
    "MICN",
    "Crossformer",
    "FiLM",
    "iTransformer",
    "Koopa",
    "TiDE",
    "FreTS",
    "TimeMixer",
    "TSMixer",
    "SegRNN",
]


def write_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    tmp.replace(path)


def run_command(cmd: list[str], cwd: Path, env: dict, log_path: Path) -> int:
    with log_path.open("w") as handle:
        handle.write("CMD: " + " ".join(cmd) + "\n\n")
        handle.flush()
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    return proc.returncode


def smoke_worker(
    gpu_id: int,
    model_queue: queue.Queue,
    args: argparse.Namespace,
    state: dict,
    state_lock: threading.Lock,
    state_path: Path,
    smoke_dir: Path,
) -> None:
    python = Path(args.python)
    runner = Path(args.runner)
    while True:
        try:
            model = model_queue.get_nowait()
        except queue.Empty:
            return

        run_tag = f"{args.queue_tag}_smoke_{model.lower()}"
        log_path = smoke_dir / f"{model}.log"
        cmd = [
            str(python),
            str(runner),
            "--run_tag",
            run_tag,
            "--gpus",
            str(gpu_id),
            "--model",
            model,
            "--llm_model",
            args.llm_model,
            "--train_epochs",
            "1",
            "--patience",
            "1",
            "--batch_size",
            str(args.smoke_batch_size),
            "--num_workers",
            str(args.smoke_num_workers),
            "--learning_rate",
            str(args.learning_rate),
            "--prompt_weight",
            str(args.prompt_weight),
            "--pool_type",
            args.pool_type,
            "--use_fullmodel",
            str(args.use_fullmodel),
            "--des",
            args.smoke_des,
            "--save_name",
            str(args.save_name),
            "--domains",
            args.smoke_domain,
            "--pred_lens",
            str(args.smoke_pred_len),
            "--max_retries",
            "0",
            "--disable_test_window_logging",
        ]
        start = time.time()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        with state_lock:
            state["smoke"][model] = {
                "status": "running",
                "gpu": gpu_id,
                "log_path": str(log_path),
                "started_at": start,
            }
            write_json(state_path, state)

        rc = run_command(cmd, runner.parent, env, log_path)
        duration = time.time() - start
        with state_lock:
            state["smoke"][model] = {
                "status": "passed" if rc == 0 else "failed",
                "gpu": gpu_id,
                "log_path": str(log_path),
                "duration_seconds": round(duration, 2),
                "return_code": rc,
            }
            write_json(state_path, state)
        model_queue.task_done()


def build_full_command(model: str, args: argparse.Namespace) -> list[str]:
    python = Path(args.python)
    runner = Path(args.runner)
    run_tag = f"{args.queue_tag}_{model.lower()}"
    cmd = [
        str(python),
        str(runner),
        "--run_tag",
        run_tag,
        "--gpus",
        *[str(gpu) for gpu in args.gpus],
        "--model",
        model,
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
        "--des",
        args.full_des,
        "--save_name",
        str(args.save_name),
        "--max_retries",
        str(args.max_task_retries),
        "--disable_test_window_logging",
    ]
    if args.use_amp:
        cmd.append("--use_amp")
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run smoke tests and an overnight queue for native MM-TSFlib models."
    )
    parser.add_argument("--queue_tag", required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    parser.add_argument("--python", default="/home/toolkit/MM-TSFlib/.venv/bin/python")
    parser.add_argument(
        "--runner", default="/home/toolkit/MM-TSFlib/train_eval_mmtsflib_native.py"
    )
    parser.add_argument("--state_root", default="/home/toolkit/MM-TSFlib/run_logs/overnight_queue")
    parser.add_argument("--save_name", default="/home/toolkit/MM-TSFlib/result_native_overnight.txt")
    parser.add_argument("--llm_model", default="BERT")
    parser.add_argument("--train_epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--smoke_batch_size", type=int, default=32)
    parser.add_argument("--smoke_num_workers", type=int, default=2)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--prompt_weight", type=float, default=0.1)
    parser.add_argument("--pool_type", default="avg")
    parser.add_argument("--use_fullmodel", type=int, default=0)
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--smoke_domain", default="Agriculture")
    parser.add_argument("--smoke_pred_len", type=int, default=6)
    parser.add_argument("--smoke_des", default="NativeOvernightSmoke")
    parser.add_argument("--full_des", default="NativeOvernight")
    parser.add_argument("--max_task_retries", type=int, default=1)
    parser.add_argument("--base_full_elapsed_seconds", type=float, default=772.2)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--smoke_only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    state_dir = Path(args.state_root).resolve() / args.queue_tag
    smoke_dir = state_dir / "smoke_logs"
    full_dir = state_dir / "full_logs"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    full_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "queue_state.json"
    models = args.models if args.models else DEFAULT_MODELS

    state = {
        "queue_tag": args.queue_tag,
        "created_at": time.time(),
        "gpus": args.gpus,
        "models": models,
        "smoke": {},
        "full_runs": {},
    }
    state_lock = threading.Lock()
    write_json(state_path, state)

    model_queue: queue.Queue = queue.Queue()
    for model in models:
        model_queue.put(model)

    smoke_threads = []
    smoke_start = time.time()
    for gpu_id in args.gpus:
        thread = threading.Thread(
            target=smoke_worker,
            args=(gpu_id, model_queue, args, state, state_lock, state_path, smoke_dir),
            daemon=False,
        )
        thread.start()
        smoke_threads.append(thread)

    for thread in smoke_threads:
        thread.join()

    smoke_elapsed = time.time() - smoke_start
    passed = {
        model: info
        for model, info in state["smoke"].items()
        if info["status"] == "passed"
    }
    failed = {
        model: info
        for model, info in state["smoke"].items()
        if info["status"] != "passed"
    }
    if not passed:
        raise SystemExit("All smoke tests failed; refusing to launch the overnight queue.")

    informer_smoke = passed.get("Informer", {}).get("duration_seconds")
    if not informer_smoke:
        informer_smoke = min(info["duration_seconds"] for info in passed.values())

    estimates = {}
    for model, info in passed.items():
        ratio = info["duration_seconds"] / informer_smoke
        estimates[model] = round(args.base_full_elapsed_seconds * ratio, 2)

    ordered_models = sorted(estimates, key=lambda model: estimates[model], reverse=True)
    with state_lock:
        state["smoke_elapsed_seconds"] = round(smoke_elapsed, 2)
        state["estimates_seconds"] = estimates
        state["ordered_models"] = ordered_models
        write_json(state_path, state)

    if args.smoke_only:
        summary_path = state_dir / "summary.txt"
        with summary_path.open("w") as handle:
            handle.write(f"queue_tag={args.queue_tag}\n")
            handle.write(f"smoke_elapsed_seconds={smoke_elapsed:.2f}\n")
            handle.write(f"smoke_passed={len(passed)}\n")
            handle.write(f"smoke_failed={len(failed)}\n")
            handle.write(
                f"estimated_full_seconds_total={sum(estimates.values()):.2f}\n"
            )
        return

    runner = Path(args.runner)
    queue_start = time.time()
    for model in ordered_models:
        log_path = full_dir / f"{model}.log"
        cmd = build_full_command(model, args)
        start = time.time()
        with state_lock:
            state["full_runs"][model] = {
                "status": "running",
                "log_path": str(log_path),
                "started_at": start,
                "estimated_seconds": estimates[model],
            }
            write_json(state_path, state)

        rc = run_command(cmd, runner.parent, os.environ.copy(), log_path)
        duration = time.time() - start
        with state_lock:
            state["full_runs"][model] = {
                "status": "completed" if rc == 0 else "failed",
                "log_path": str(log_path),
                "duration_seconds": round(duration, 2),
                "estimated_seconds": estimates[model],
                "return_code": rc,
                "completed_at": time.time(),
            }
            write_json(state_path, state)

    with state_lock:
        state["queue_elapsed_seconds"] = round(time.time() - queue_start, 2)
        state["completed_at"] = time.time()
        write_json(state_path, state)

    summary_path = state_dir / "summary.txt"
    with summary_path.open("w") as handle:
        handle.write(f"queue_tag={args.queue_tag}\n")
        handle.write(f"smoke_elapsed_seconds={smoke_elapsed:.2f}\n")
        handle.write(f"queue_elapsed_seconds={time.time() - queue_start:.2f}\n")
        handle.write(f"smoke_passed={len(passed)}\n")
        handle.write(f"smoke_failed={len(failed)}\n")
        handle.write(
            f"estimated_full_seconds_total={sum(estimates.values()):.2f}\n"
        )


if __name__ == "__main__":
    main()
