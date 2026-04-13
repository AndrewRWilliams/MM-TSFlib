import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List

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

METRIC_RE = re.compile(r"mse:([^,]+), mae:([^,]+), rmse:")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate completed MM-TSFlib overnight model results into a CSV."
    )
    parser.add_argument(
        "--queue-state",
        default="/home/toolkit/MM-TSFlib/run_logs/overnight_queue/overnight_all_20260330_033225/queue_state.json",
    )
    parser.add_argument(
        "--results-log",
        default="/home/toolkit/MM-TSFlib/result_native_overnight.txt",
    )
    parser.add_argument(
        "--output-csv",
        default="/home/toolkit/MM-TSFlib/aggregated_results/overnight_all_20260330_033225_completed_models.csv",
    )
    return parser.parse_args()


def average_ranks(score_by_model: Dict[str, float]) -> Dict[str, float]:
    ordered = sorted(score_by_model.items(), key=lambda item: (item[1], item[0]))
    ranks: Dict[str, float] = {}
    idx = 0
    while idx < len(ordered):
        start = idx
        value = ordered[idx][1]
        while idx < len(ordered) and ordered[idx][1] == value:
            idx += 1
        avg_rank = (start + 1 + idx) / 2.0
        for model, _ in ordered[start:idx]:
            ranks[model] = avg_rank
    return ranks


def load_completed_models(queue_state_path: Path) -> tuple[str, List[str]]:
    state = json.loads(queue_state_path.read_text())
    completed = []
    for model, info in state.get("full_runs", {}).items():
        if info.get("status") == "completed":
            completed.append(model)
    return state["queue_tag"], sorted(completed)


def collect_all_metrics(
    queue_tag: str,
    completed_models: List[str],
    results_log_path: Path,
) -> Dict[str, Dict[str, Dict[str, List[float]]]]:
    model_by_token = {model.lower(): model for model in completed_models}
    metrics_by_model: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        model: {} for model in completed_models
    }

    lines = results_log_path.read_text().splitlines()
    idx = 0
    while idx + 1 < len(lines):
        setting = lines[idx].strip()
        metric_line = lines[idx + 1].strip()
        idx += 1
        if not setting or queue_tag not in setting:
            continue

        metric_match = METRIC_RE.search(metric_line)
        if metric_match is None:
            continue

        domain = None
        for candidate in DOMAINS:
            if setting.startswith(f"long_term_forecast_{candidate}_"):
                domain = candidate
                break
        model_name = None
        for token, candidate in model_by_token.items():
            if f"_{queue_tag}_{token}_" in setting:
                model_name = candidate
                break
        if model_name is None or domain not in DOMAINS:
            continue

        mse = float(metric_match.group(1))
        mae = float(metric_match.group(2))
        if not math.isfinite(mae) or not math.isfinite(mse):
            continue
        domain_bucket = metrics_by_model[model_name].setdefault(
            domain, {"mae": [], "mse": []}
        )
        domain_bucket["mae"].append(mae)
        domain_bucket["mse"].append(mse)

    return metrics_by_model


def main() -> None:
    args = parse_args()
    queue_state_path = Path(args.queue_state)
    results_log_path = Path(args.results_log)
    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    queue_tag, completed_models = load_completed_models(queue_state_path)
    all_metrics = collect_all_metrics(queue_tag, completed_models, results_log_path)

    rows = []
    domain_scores_mae: Dict[str, Dict[str, float]] = {domain: {} for domain in DOMAINS}
    domain_scores_mse: Dict[str, Dict[str, float]] = {domain: {} for domain in DOMAINS}

    for model in completed_models:
        per_domain = all_metrics.get(model, {})
        task_count = sum(len(metrics["mae"]) for metrics in per_domain.values())
        aggregate_mae = float(np.mean([np.mean(v["mae"]) for v in per_domain.values()]))
        aggregate_mse = float(np.mean([np.mean(v["mse"]) for v in per_domain.values()]))
        row = {
            "model": model,
            "task_count": task_count,
            "domains_covered": len(per_domain),
            "aggregate_mae": aggregate_mae,
            "aggregate_mse": aggregate_mse,
        }
        for domain in DOMAINS:
            domain_metrics = per_domain.get(domain)
            mae = float(np.mean(domain_metrics["mae"])) if domain_metrics else None
            mse = float(np.mean(domain_metrics["mse"])) if domain_metrics else None
            row[f"{domain}_mae"] = mae
            row[f"{domain}_mse"] = mse
            if mae is not None:
                domain_scores_mae[domain][model] = mae
                domain_scores_mse[domain][model] = mse
        rows.append(row)

    mean_rank_mae = {model: 0.0 for model in completed_models}
    mean_rank_mse = {model: 0.0 for model in completed_models}
    for domain in DOMAINS:
        ranks_mae = average_ranks(domain_scores_mae[domain])
        ranks_mse = average_ranks(domain_scores_mse[domain])
        for model, rank in ranks_mae.items():
            mean_rank_mae[model] += rank
        for model, rank in ranks_mse.items():
            mean_rank_mse[model] += rank

    for model in completed_models:
        mean_rank_mae[model] /= len(DOMAINS)
        mean_rank_mse[model] /= len(DOMAINS)

    for row in rows:
        row["mean_rank_mae"] = mean_rank_mae[row["model"]]
        row["mean_rank_mse"] = mean_rank_mse[row["model"]]

    fieldnames = (
        ["model", "task_count", "domains_covered"]
        + [item for domain in DOMAINS for item in (f"{domain}_mae", f"{domain}_mse")]
        + ["aggregate_mae", "aggregate_mse", "mean_rank_mae", "mean_rank_mse"]
    )
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} models to {output_csv}")
    print("\nMean rank by MAE:")
    for model, rank in sorted(mean_rank_mae.items(), key=lambda item: (item[1], item[0])):
        print(f"{model},{rank:.6f}")
    print("\nMean rank by MSE:")
    for model, rank in sorted(mean_rank_mse.items(), key=lambda item: (item[1], item[0])):
        print(f"{model},{rank:.6f}")


if __name__ == "__main__":
    main()
