import argparse
import json
import subprocess
from pathlib import Path


def ps_quote(value):
    text = str(value)
    if not text:
        return "''"
    if any(ch.isspace() for ch in text) or any(ch in text for ch in "'\"\\:"):
        return "'" + text.replace("'", "''") + "'"
    return text


def build_train_command(python_cmd, name, extra_args, common_args):
    pieces = [python_cmd, "train_cast.py"]
    pieces.extend(common_args)
    pieces.extend(["--output_dir", f"runs/{name}"])
    pieces.extend(extra_args)
    return " ".join(ps_quote(piece) for piece in pieces)


def build_test_command(python_cmd, name, extra_args, common_args):
    checkpoint = f"runs/{name}/best_cast.pt"
    pieces = [python_cmd, "test_cast.py", "--checkpoint", checkpoint, "--output_dir", f"runs/{name}/eval"]
    pieces.extend(common_args)
    pieces.extend(extra_args)
    return " ".join(ps_quote(piece) for piece in pieces)


def experiment_plan(args):
    python_cmd = args.python
    common = [
        "--dataset_root",
        args.dataset_root,
        "--feature_mode",
        args.feature_mode,
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
    ]
    if args.require_m3net_features:
        common.append("--require_m3net_features")

    experiments = [
        {
            "name": "cast_clean",
            "purpose": "Stage 1 clean backbone plus unimodal heads.",
            "train": build_train_command(
                python_cmd,
                "cast_clean",
                ["--stage", "clean", "--lambda_conf", "0", "--lambda_src", "0", "--lambda_risk", "0", "--lambda_mono", "0"],
                common,
            ),
            "test": build_test_command(python_cmd, "cast_clean", [], common),
        },
        {
            "name": "cast_full",
            "purpose": "Full CAST-MERC with seen conflict augmentation, source head, router, risk head, monotonic loss, and CCTS.",
            "train": build_train_command(python_cmd, "cast_full", ["--stage", "cast"], common),
            "test": build_test_command(python_cmd, "cast_full", [], common),
        },
        {
            "name": "cast_no_router",
            "purpose": "Ablation: average fusion instead of conflict-aware reliability router.",
            "train": build_train_command(python_cmd, "cast_no_router", ["--stage", "cast", "--no_router"], common),
            "test": build_test_command(python_cmd, "cast_no_router", [], common),
        },
        {
            "name": "cast_no_ccts",
            "purpose": "Ablation: remove conflict-conditioned temperature scaling.",
            "train": build_train_command(python_cmd, "cast_no_ccts", ["--stage", "cast", "--no_ccts", "--lambda_cal", "0"], common),
            "test": build_test_command(python_cmd, "cast_no_ccts", [], common),
        },
        {
            "name": "cast_no_source",
            "purpose": "Ablation: remove suspicious modality supervision.",
            "train": build_train_command(python_cmd, "cast_no_source", ["--stage", "cast", "--lambda_src", "0"], common),
            "test": build_test_command(python_cmd, "cast_no_source", [], common),
        },
        {
            "name": "cast_no_risk",
            "purpose": "Ablation: remove risk loss for selective prediction.",
            "train": build_train_command(python_cmd, "cast_no_risk", ["--stage", "cast", "--lambda_risk", "0"], common),
            "test": build_test_command(python_cmd, "cast_no_risk", [], common),
        },
        {
            "name": "cast_no_mono",
            "purpose": "Ablation: remove monotonic confidence constraint.",
            "train": build_train_command(python_cmd, "cast_no_mono", ["--stage", "cast", "--lambda_mono", "0"], common),
            "test": build_test_command(python_cmd, "cast_no_mono", [], common),
        },
        {
            "name": "cast_no_conf_aug",
            "purpose": "Ablation: no synthetic conflict augmentation during training.",
            "train": build_train_command(
                python_cmd,
                "cast_no_conf_aug",
                ["--stage", "cast", "--conflict_prob", "0", "--lambda_conf", "0", "--lambda_src", "0", "--lambda_mono", "0"],
                common,
            ),
            "test": build_test_command(python_cmd, "cast_no_conf_aug", [], common),
        },
    ]

    baseline = {
        "name": "m3net_original_baseline",
        "purpose": "Original M3Net clean MELD baseline; requires torch-geometric and M3Net pre-extracted features.",
        "train": (
            "python train.py --base-model GRU --dropout 0.4 --lr 0.0001 --batch-size 16 "
            "--graph_type hyper --epochs 15 --graph_construct direct --multi_modal "
            "--mm_fusion_mthd concat_DHT --modals avl --Dataset MELD --norm BN --num_L 3 --num_K 3"
        ),
        "test": (
            "python train.py --base-model GRU --dropout 0.4 --lr 0.0001 --batch-size 16 "
            "--graph_type hyper --epochs 0 --graph_construct direct --multi_modal "
            "--mm_fusion_mthd concat_DHT --modals avl --Dataset MELD --norm BN --num_L 3 --num_K 3 --testing"
        ),
    }

    return {
        "notes": [
            "Use --feature_mode m3net --require_m3net_features for paper numbers.",
            "Use --feature_mode raw_text only for pipeline smoke tests.",
            "Primary tables: clean recognition, seen/unseen conflict robustness, calibration, selective prediction, source localization, and ablations.",
        ],
        "baseline": baseline,
        "experiments": experiments,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate CAST-MERC paper experiment commands.")
    parser.add_argument("--dataset_root", default=r"D:\LNNU\idea2\Dataset\MELD.Raw")
    parser.add_argument("--feature_mode", default="m3net", choices=["auto", "m3net", "raw_text"])
    parser.add_argument("--require_m3net_features", action="store_true")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--python", default="python")
    parser.add_argument("--out_dir", default="experiments")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = experiment_plan(args)
    plan_path = out_dir / "cast_meld_plan.json"
    commands_path = out_dir / "cast_meld_commands.ps1"

    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    with open(commands_path, "w", encoding="utf-8") as f:
        f.write("# Generated CAST-MERC experiment commands\n")
        f.write("# Run from the repository root.\n\n")
        f.write("# Original M3Net baseline\n")
        f.write(plan["baseline"]["train"] + "\n")
        f.write(plan["baseline"]["test"] + "\n\n")
        for exp in plan["experiments"]:
            f.write(f"# {exp['name']}: {exp['purpose']}\n")
            f.write(exp["train"] + "\n")
            f.write(exp["test"] + "\n\n")

    print(f"Wrote {plan_path}")
    print(f"Wrote {commands_path}")

    if args.run:
        for exp in plan["experiments"]:
            print(f"Running {exp['name']}")
            subprocess.run(exp["train"], shell=True, check=True)
            subprocess.run(exp["test"], shell=True, check=True)


if __name__ == "__main__":
    main()

