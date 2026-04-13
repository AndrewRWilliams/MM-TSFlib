import argparse
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path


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


@dataclass(frozen=True)
class ModelSpec:
    name: str
    variant_key: str
    gpu_ids: tuple[int, ...]


FOUNDATION_SPECS = {
    "DualChronos_ZS_swap": {
        "model": "DualChronos",
        "des": "DualChronosSwapCtx",
        "model_suffix": "dualchronos_zs_swapctx",
        "checkpoint_path": "/starcaster/data/vincent_data/dualchronos_exp/dual_chronos_qwen3_14b_base/large_qwen3-14b-base_all_structured_s3_20251119_195649/best-checkpoint",
    },
    "DualChronos_FT2_swap": {
        "model": "DualChronos",
        "des": "DualChronosSwapCtx",
        "model_suffix": "dualchronos_ft2_swapctx",
        "checkpoint_path": "/starcaster/data/vincent_data/mmtsflib_finetune_runs/dc_mmtsflib_s1_adapters_only_all_domains_lr5e5/best-checkpoint",
    },
}


NATIVE_SPECS = {
    "iTransformer_swap": {
        "model": "iTransformer",
        "des": "NativeSwapCtx",
        "model_suffix": "itransformer_swapctx",
        "original_run_tag": "overnight_all_20260330_033225_itransformer",
        "original_des": "NativeOvernight",
    },
    "PatchTST_swap": {
        "model": "PatchTST",
        "des": "NativeSwapCtx",
        "model_suffix": "patchtst_swapctx",
        "original_run_tag": "overnight_all_20260330_033225_patchtst",
        "original_des": "NativeOvernight",
    },
}

DEFAULT_MODEL_GPU_MAP = {
    "iTransformer_swap": (0,),
    "PatchTST_swap": (1,),
    "DualChronos_ZS_swap": (2, 3, 4),
    "DualChronos_FT2_swap": (5, 6, 7),
}


def build_tasks(data_root: Path, smoke_only: bool) -> list[Task]:
    tasks: list[Task] = []
    for domain, cfg in TASK_GROUPS.items():
        pred_lens = cfg["pred_lens"][:1] if smoke_only else cfg["pred_lens"]
        if smoke_only and domain != "Agriculture":
            continue
        for pred_len in pred_lens:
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


def build_native_checkpoint_dir(task: Task, spec: dict) -> Path:
    model_id = (
        f"{task.domain}_{spec['original_run_tag']}_2021_{task.seq_len}_{task.pred_len}"
    )
    setting = (
        f"long_term_forecast_{model_id}_{spec['model']}_custom_"
        f"ftS_sl{task.seq_len}_ll{task.label_len}_pl{task.pred_len}_"
        f"dm512_nh8_el2_dl1_df2048_expand2_dc4_fc1_ebtimeF_dtTrue_{spec['original_des']}_0"
    )
    return Path("/home/toolkit/MM-TSFlib/checkpoints") / setting


def build_command(
    args: argparse.Namespace,
    spec: ModelSpec,
    task: Task,
) -> list[str]:
    python_exe = Path(args.python)
    run_py = Path(args.run_py)
    model_key = spec.variant_key
    spec_cfg = FOUNDATION_SPECS.get(model_key, NATIVE_SPECS.get(model_key))
    model_suffix = spec_cfg["model_suffix"]
    if args.cross_domain_swap:
        model_suffix = model_suffix.replace("swapctx", "crossdomainswapctx")
    model_id = (
        f"{task.domain}_{args.eval_tag}_{model_suffix}_"
        f"{args.seed}_{task.seq_len}_{task.pred_len}"
    )

    cmd = [
        str(python_exe),
        str(run_py),
        "--task_name",
        "long_term_forecast",
        "--is_training",
        "0",
        "--model_id",
        model_id,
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
        "--swap_test_context_offset",
        str(args.swap_offset),
        "--save_name",
        args.save_name,
    ]
    if args.cross_domain_swap:
        cmd.append("--cross_domain_swap_test_context")
    else:
        cmd.append("--swap_test_context")

    if model_key in FOUNDATION_SPECS:
        foundation_spec = FOUNDATION_SPECS[model_key]
        cmd.extend(
            [
                "--model",
                foundation_spec["model"],
                "--des",
                foundation_spec["des"],
                "--llm_model",
                "BERT",
                "--dualchronos_checkpoint_path",
                foundation_spec["checkpoint_path"],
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
        )
    else:
        native_spec = NATIVE_SPECS[model_key]
        checkpoint_dir = build_native_checkpoint_dir(task, native_spec)
        cmd.extend(
            [
                "--model",
                native_spec["model"],
                "--des",
                native_spec["des"],
                "--llm_model",
                "BERT",
                "--prompt_weight",
                str(args.prompt_weight),
                "--pool_type",
                args.pool_type,
                "--use_fullmodel",
                str(args.use_fullmodel),
                "--batch_size",
                str(args.batch_size),
                "--num_workers",
                str(args.num_workers),
                "--eval_checkpoint_path",
                str(checkpoint_dir),
            ]
        )
    return cmd


def write_json(path: Path, payload: dict) -> None:
    tmp_path = path.with_suffix(".tmp")
    with tmp_path.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    tmp_path.replace(path)


def run_worker(
    phase_name: str,
    gpu_id: int,
    spec: ModelSpec,
    tasks: list[Task],
    args: argparse.Namespace,
    log_dir: Path,
    state: dict,
    state_lock: threading.Lock,
    state_path: Path,
) -> None:
    for task in tasks:
        task_name = f"{phase_name}|{spec.variant_key}|{task.domain}|pl{task.pred_len}"
        cmd = build_command(args, spec, task)
        log_path = log_dir / f"gpu{gpu_id}_{task.domain}_pl{task.pred_len}.log"
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        started_at = time.time()
        with state_lock:
            state["tasks"][task_name] = {
                "status": "running",
                "gpu": gpu_id,
                "model": spec.variant_key,
                "task": asdict(task),
                "log_path": str(log_path),
                "started_at": started_at,
            }
            write_json(state_path, state)

        with log_path.open("w") as handle:
            handle.write("CMD: " + " ".join(cmd) + "\n\n")
            handle.flush()
            process = subprocess.run(
                cmd,
                cwd=str(Path(args.run_py).parent),
                env=env,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )

        with state_lock:
            state["tasks"][task_name] = {
                "status": "completed" if process.returncode == 0 else "failed",
                "gpu": gpu_id,
                "model": spec.variant_key,
                "task": asdict(task),
                "log_path": str(log_path),
                "started_at": started_at,
                "ended_at": time.time(),
                "returncode": process.returncode,
            }
            write_json(state_path, state)

        if process.returncode != 0:
            raise RuntimeError(
                f"{spec.variant_key} failed for {task.domain} pred_len={task.pred_len}. "
                f"See {log_path}"
            )


def run_phase(
    phase_name: str,
    model_specs: list[ModelSpec],
    tasks: list[Task],
    args: argparse.Namespace,
    root_log_dir: Path,
    state: dict,
    state_lock: threading.Lock,
    state_path: Path,
) -> None:
    phase_dir = root_log_dir / phase_name
    phase_dir.mkdir(parents=True, exist_ok=True)
    state["phase"] = phase_name
    state["phase_started_at"] = time.time()
    write_json(state_path, state)

    threads: list[threading.Thread] = []
    for spec in model_specs:
        task_splits = [[] for _ in spec.gpu_ids]
        for idx, task in enumerate(tasks):
            task_splits[idx % len(spec.gpu_ids)].append(task)
        spec_log_dir = phase_dir / spec.variant_key
        spec_log_dir.mkdir(parents=True, exist_ok=True)
        for gpu_id, gpu_tasks in zip(spec.gpu_ids, task_splits):
            if not gpu_tasks:
                continue
            thread = threading.Thread(
                target=run_worker,
                args=(
                    phase_name,
                    gpu_id,
                    spec,
                    gpu_tasks,
                    args,
                    spec_log_dir,
                    state,
                    state_lock,
                    state_path,
                ),
                daemon=False,
            )
            thread.start()
            threads.append(thread)

    for thread in threads:
        thread.join()

    state["phase_completed_at"] = time.time()
    write_json(state_path, state)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run context-swap ablations on MM-TSFlib models")
    parser.add_argument("--eval_tag", default=f"context_swap_ablation_{int(time.time())}")
    parser.add_argument("--python", default="/home/toolkit/MM-TSFlib/.venv/bin/python")
    parser.add_argument("--run_py", default="/home/toolkit/MM-TSFlib/run.py")
    parser.add_argument("--data_root", default="/home/toolkit/MM-TSFlib/data")
    parser.add_argument("--log_root", default="/home/toolkit/MM-TSFlib/run_logs/context_swap_ablation")
    parser.add_argument("--save_name", default="/home/toolkit/MM-TSFlib/result_context_swap_ablation.txt")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--text_len", type=int, default=4)
    parser.add_argument("--prompt_weight", type=float, default=0.1)
    parser.add_argument("--pool_type", default="avg")
    parser.add_argument("--use_fullmodel", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--swap_offset", type=int, default=1)
    parser.add_argument("--dualchronos_repo_path", default="/home/toolkit/research-xc-llm-time")
    parser.add_argument("--dualchronos_chronos_model_size", default="large")
    parser.add_argument("--dualchronos_num_samples", type=int, default=25)
    parser.add_argument("--dualchronos_reduction", default="median")
    parser.add_argument("--dualchronos_torch_dtype", default="bfloat16")
    parser.add_argument("--cross_domain_swap", action="store_true")
    parser.add_argument(
        "--gpu_map_json",
        default="",
        help="optional JSON object mapping variant names to GPU id lists",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(list(NATIVE_SPECS.keys()) + list(FOUNDATION_SPECS.keys())),
        default=sorted(list(NATIVE_SPECS.keys()) + list(FOUNDATION_SPECS.keys())),
    )
    parser.add_argument("--stop_after_smoke", action="store_true")
    parser.add_argument("--skip_smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_log_dir = Path(args.log_root).resolve() / args.eval_tag
    root_log_dir.mkdir(parents=True, exist_ok=True)
    state_path = root_log_dir / "state.json"
    state_lock = threading.Lock()
    gpu_map = {k: tuple(v) for k, v in DEFAULT_MODEL_GPU_MAP.items()}
    if args.gpu_map_json:
        override = json.loads(args.gpu_map_json)
        for variant, gpu_ids in override.items():
            gpu_map[variant] = tuple(gpu_ids)
    state = {
        "eval_tag": args.eval_tag,
        "started_at": time.time(),
        "tasks": {},
        "models": {
            variant: list(gpu_map[variant]) for variant in args.variants
        },
    }
    write_json(state_path, state)

    smoke_specs = []
    full_specs = []
    for variant in args.variants:
        display_name = FOUNDATION_SPECS.get(variant, NATIVE_SPECS.get(variant))["model"]
        full_specs.append(ModelSpec(display_name, variant, gpu_map[variant]))
        smoke_specs.append(
            ModelSpec(display_name, variant, (gpu_map[variant][0],))
        )

    if not args.skip_smoke:
        smoke_tasks = build_tasks(Path(args.data_root).resolve(), smoke_only=True)
        run_phase(
            phase_name="smoke",
            model_specs=smoke_specs,
            tasks=smoke_tasks,
            args=args,
            root_log_dir=root_log_dir,
            state=state,
            state_lock=state_lock,
            state_path=state_path,
        )
        if args.stop_after_smoke:
            state["completed_at"] = time.time()
            write_json(state_path, state)
            return
    full_tasks = build_tasks(Path(args.data_root).resolve(), smoke_only=False)
    run_phase(
        phase_name="full",
        model_specs=full_specs,
        tasks=full_tasks,
        args=args,
        root_log_dir=root_log_dir,
        state=state,
        state_lock=state_lock,
        state_path=state_path,
    )
    state["completed_at"] = time.time()
    write_json(state_path, state)


if __name__ == "__main__":
    main()
