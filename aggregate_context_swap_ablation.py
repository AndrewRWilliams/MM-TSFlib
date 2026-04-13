import argparse
import csv
from pathlib import Path

import numpy as np


DOMAINS = [
    "Agriculture",
    "Climate",
    "Economy",
    "Energy",
    "Environment",
    "Public_Health",
    "Security",
    "SocialGood",
    "Traffic",
]


def detect_domain(name: str) -> str | None:
    for domain in DOMAINS:
        if name.startswith(f"long_term_forecast_{domain}_"):
            return domain
    return None


def selector_map(native_eval_tag: str, dualchronos_eval_tag: str) -> dict[str, callable]:
    return {
        "iTransformer": lambda name: (
            "_overnight_all_20260330_033225_itransformer_" in name
            and "_iTransformer_" in name
            and name.endswith("_NativeOvernight_0")
        ),
        "PatchTST": lambda name: (
            "_overnight_all_20260330_033225_patchtst_" in name
            and "_PatchTST_" in name
            and name.endswith("_NativeOvernight_0")
        ),
        "DualChronos_ZS": lambda name: (
            "_DualChronos_" in name and "DualChronosTest" in name
        ),
        "DualChronos_FT2": lambda name: (
            "dcft_dcft_lr5e5" in name and "DualChronosFT" in name
        ),
        "iTransformer_swap": lambda name: (
            f"_{native_eval_tag}_itransformer_swapctx_" in name and "_iTransformer_" in name
        ),
        "PatchTST_swap": lambda name: (
            f"_{native_eval_tag}_patchtst_swapctx_" in name and "_PatchTST_" in name
        ),
        "DualChronos_ZS_swap": lambda name: (
            f"_{dualchronos_eval_tag}_dualchronos_zs_swapctx_" in name and "DualChronosSwapCtx" in name
        ),
        "DualChronos_FT2_swap": lambda name: (
            f"_{dualchronos_eval_tag}_dualchronos_ft2_swapctx_" in name and "DualChronosSwapCtx" in name
        ),
    }


def collect_model_rows(
    results_root: Path,
    native_eval_tag: str,
    dualchronos_eval_tag: str,
) -> list[dict]:
    selectors = selector_map(native_eval_tag, dualchronos_eval_tag)
    rows = []
    result_dirs = [p for p in results_root.iterdir() if p.is_dir()]

    for model_name, selector in selectors.items():
        per_domain_mae = {d: [] for d in DOMAINS}
        per_domain_mse = {d: [] for d in DOMAINS}
        task_count = 0
        for result_dir in result_dirs:
            if not selector(result_dir.name):
                continue
            metrics_path = result_dir / "metrics.npy"
            if not metrics_path.exists():
                continue
            domain = detect_domain(result_dir.name)
            if domain is None:
                continue
            metrics = np.load(metrics_path)
            mae = float(metrics[0])
            mse = float(metrics[1])
            if not (np.isfinite(mae) and np.isfinite(mse)):
                continue
            per_domain_mae[domain].append(mae)
            per_domain_mse[domain].append(mse)
            task_count += 1

        row = {
            "model": model_name,
            "task_count": task_count,
            "domains_covered": sum(bool(per_domain_mae[d]) for d in DOMAINS),
        }
        aggregate_mae = []
        aggregate_mse = []
        for domain in DOMAINS:
            if per_domain_mae[domain]:
                row[f"{domain}_mae"] = float(np.mean(per_domain_mae[domain]))
                row[f"{domain}_mse"] = float(np.mean(per_domain_mse[domain]))
                aggregate_mae.append(row[f"{domain}_mae"])
                aggregate_mse.append(row[f"{domain}_mse"])
            else:
                row[f"{domain}_mae"] = ""
                row[f"{domain}_mse"] = ""
        row["aggregate_mae"] = float(np.mean(aggregate_mae)) if aggregate_mae else ""
        row["aggregate_mse"] = float(np.mean(aggregate_mse)) if aggregate_mse else ""
        rows.append(row)

    return rows


def add_mean_ranks(rows: list[dict]) -> None:
    for metric in ("mae", "mse"):
        rank_sums = {row["model"]: 0.0 for row in rows}
        rank_counts = {row["model"]: 0 for row in rows}
        for domain in DOMAINS:
            values = [
                (row["model"], row[f"{domain}_{metric}"])
                for row in rows
                if row[f"{domain}_{metric}"] != ""
            ]
            values.sort(key=lambda pair: pair[1])
            for rank, (model_name, _) in enumerate(values, start=1):
                rank_sums[model_name] += rank
                rank_counts[model_name] += 1
        for row in rows:
            count = rank_counts[row["model"]]
            row[f"mean_rank_{metric}"] = rank_sums[row["model"]] / count if count else ""


def write_csv(rows: list[dict], output_path: Path) -> None:
    fields = [
        "model",
        "task_count",
        "domains_covered",
    ]
    for domain in DOMAINS:
        fields.append(f"{domain}_mae")
        fields.append(f"{domain}_mse")
    fields.extend(["aggregate_mae", "aggregate_mse", "mean_rank_mae", "mean_rank_mse"])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate context-swap ablation results")
    parser.add_argument("--native_eval_tag", required=True)
    parser.add_argument("--dualchronos_eval_tag", required=True)
    parser.add_argument("--results_root", default="/home/toolkit/MM-TSFlib/results")
    parser.add_argument(
        "--output_csv",
        default="",
        help="optional explicit output path; defaults to aggregated_results/<native_eval_tag>__<dualchronos_eval_tag>_context_swap.csv",
    )
    args = parser.parse_args()

    results_root = Path(args.results_root).resolve()
    rows = collect_model_rows(
        results_root,
        args.native_eval_tag,
        args.dualchronos_eval_tag,
    )
    add_mean_ranks(rows)
    output_csv = (
        Path(args.output_csv).resolve()
        if args.output_csv
        else Path("/home/toolkit/MM-TSFlib/aggregated_results")
        / f"{args.native_eval_tag}__{args.dualchronos_eval_tag}_context_swap.csv"
    )
    write_csv(rows, output_csv)
    print(output_csv)


if __name__ == "__main__":
    main()
