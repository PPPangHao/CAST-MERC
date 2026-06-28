import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from cast_data import DEFAULT_SEEN_CONFLICTS, DEFAULT_UNSEEN_CONFLICTS, build_loader, build_meld_datasets
from train_cast import load_checkpoint, run_final_evaluations


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a CAST-MERC checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset_root", default=None)
    parser.add_argument("--feature_pickle", default=None)
    parser.add_argument("--roberta_pickle", default=None)
    parser.add_argument("--feature_mode", default=None, choices=[None, "auto", "m3net", "raw_text"])
    parser.add_argument("--require_m3net_features", action="store_true")
    parser.add_argument("--output_dir", default="runs/cast_eval")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--seen_eval_conflicts", default=None)
    parser.add_argument("--unseen_eval_conflicts", default=None)
    parser.add_argument("--conflict_severity", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--abstain_threshold", type=float, default=None)
    parser.add_argument("--request_threshold", type=float, default=None)
    parser.add_argument("--conflict_temp_gamma", type=float, default=None)
    return parser.parse_args()


def merged_args(cli_args, state_args):
    defaults = {
        "dataset_root": r"D:\LNNU\idea2\Dataset\MELD.Raw",
        "feature_pickle": "MELD_features/MELD_features_raw1.pkl",
        "roberta_pickle": "MELD_features/meld_features_roberta.pkl",
        "feature_mode": "auto",
        "require_m3net_features": False,
        "raw_text_dim": 1024,
        "raw_audio_dim": 300,
        "raw_visual_dim": 342,
        "n_classes": 7,
        "batch_size": 16,
        "num_workers": 0,
        "seed": 67137,
        "conflict_severity": 0.5,
        "seen_eval_conflicts": ",".join(DEFAULT_SEEN_CONFLICTS),
        "unseen_eval_conflicts": ",".join(DEFAULT_UNSEEN_CONFLICTS),
        "abstain_threshold": 0.55,
        "request_threshold": 0.65,
        "conflict_temp_gamma": 0.0,
        "no_cuda": False,
        "max_train_batches": 0,
        "max_eval_batches": 0,
    }
    merged = dict(defaults)
    merged.update(state_args or {})
    for key in [
        "dataset_root",
        "feature_pickle",
        "roberta_pickle",
        "feature_mode",
        "batch_size",
        "seen_eval_conflicts",
        "unseen_eval_conflicts",
        "abstain_threshold",
        "request_threshold",
        "conflict_temp_gamma",
        "conflict_severity",
        "seed",
        "max_eval_batches",
    ]:
        value = getattr(cli_args, key)
        if value is not None:
            merged[key] = value
    merged["require_m3net_features"] = cli_args.require_m3net_features or merged.get("require_m3net_features", False)
    merged["num_workers"] = cli_args.num_workers
    merged["no_cuda"] = cli_args.no_cuda
    merged["output_dir"] = cli_args.output_dir
    return SimpleNamespace(**merged)


def main():
    cli_args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not cli_args.no_cuda else "cpu")
    model, state = load_checkpoint(cli_args.checkpoint, device)
    args = merged_args(cli_args, state.get("args", {}))
    _, _, test_ds, _, _ = build_meld_datasets(args, train_conflict=False)
    test_loader = build_loader(
        test_ds,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_final_evaluations(model, test_loader, args, device, output_dir)


if __name__ == "__main__":
    main()
