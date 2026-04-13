#!/usr/bin/env python3
import os, argparse, textwrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--repo_root",
        default="_staging_time_mmd",
        help="Repo root containing README.md and data/",
    )
    ap.add_argument(
        "--data_dir",
        default="data",
        help="Relative path (inside repo_root) to the data folder",
    )
    ap.add_argument("--pretty_name", default="Time-MMD (multi-config)")
    ap.add_argument("--license", default="mit")
    ap.add_argument(
        "--tags",
        default="time-series,forecasting,multivariate,multimodal",
        help="Comma-separated tags",
    )
    ap.add_argument(
        "--default_config", default=None, help="Optional: name of the default config"
    )
    ap.add_argument(
        "--body_file",
        default=None,
        help="Optional: path to a markdown file to append after YAML",
    )
    args = ap.parse_args()

    repo_root = args.repo_root
    data_root = os.path.join(repo_root, args.data_dir)
    if not os.path.isdir(data_root):
        raise SystemExit(f"data dir not found: {data_root}")

    # collect configs
    configs = []
    for name in sorted(os.listdir(data_root)):
        sub = os.path.join(data_root, name)
        if not os.path.isdir(sub):
            continue
        # include whichever splits exist
        entries = []
        for split, fname in (
            ("train", "train.jsonl"),
            ("validation", "validation.jsonl"),
            ("test", "test.jsonl"),
        ):
            p = os.path.join(sub, fname)
            if os.path.exists(p):
                entries.append((split, os.path.join(args.data_dir, name, fname)))
        if entries:
            configs.append((name, entries))

    if not configs:
        raise SystemExit("No configs found under data/*")

    # choose default config
    default_cfg = args.default_config or configs[0][0]
    tag_list = [t.strip() for t in args.tags.split(",") if t.strip()]

    # build YAML
    yaml_lines = []
    yaml_lines.append("---")
    yaml_lines.append(f"pretty_name: {args.pretty_name}")
    yaml_lines.append("tags:")
    for t in tag_list:
        yaml_lines.append(f"  - {t}")
    yaml_lines.append(f"license: {args.license}")
    yaml_lines.append("configs:")
    for cfg_name, splits in configs:
        yaml_lines.append(f"  - config_name: {cfg_name}")
        yaml_lines.append("    data_files:")
        for split, relpath in splits:
            yaml_lines.append(f"      - split: {split}")
            yaml_lines.append(f"        path: {relpath}")
        if cfg_name == default_cfg:
            yaml_lines.append("    default: true")
    yaml_lines.append("---")
    yaml = "\n".join(yaml_lines) + "\n\n"

    # optional body content
    body = ""
    if args.body_file and os.path.exists(args.body_file):
        with open(args.body_file, "r", encoding="utf-8") as f:
            body = f.read()
    else:
        # minimal default body
        body = textwrap.dedent(
            f"""\
        # {args.pretty_name}

        Each subfolder in `data/` is a config. Load one with:
        ```python
        from datasets import load_dataset
        ds = load_dataset("<your-username>/<your-repo>", name="{default_cfg}")
        print(ds)  # DatasetDict with available splits
        ```
        """
        )

    # write README.md at repo root
    readme_path = os.path.join(repo_root, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(yaml + body)
    print(f"✅ Wrote README with {len(configs)} configs → {readme_path}")


if __name__ == "__main__":
    main()
