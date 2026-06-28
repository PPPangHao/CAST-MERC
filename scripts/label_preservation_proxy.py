import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_conflict_protocol import DEFAULT_UNSEEN_CONFLICTS, M3NetConflictDataset


def vector_from_dialogue(dialogue, index, feature_set):
    if feature_set == "text":
        return np.asarray(dialogue["r4"][index], dtype=np.float32)
    if feature_set == "audio_visual":
        return np.concatenate(
            [
                np.asarray(dialogue["audio"][index], dtype=np.float32),
                np.asarray(dialogue["visual"][index], dtype=np.float32),
            ]
        )
    return np.concatenate(
        [
            np.asarray(dialogue["r4"][index], dtype=np.float32),
            np.asarray(dialogue["audio"][index], dtype=np.float32),
            np.asarray(dialogue["visual"][index], dtype=np.float32),
        ]
    )


def train_proxy(args, feature_set):
    dataset = M3NetConflictDataset(
        args.feature_pickle,
        args.roberta_pickle,
        split="train",
        conflict_types=[],
        conflict_prob=0.0,
        seed=args.seed,
        dataset_name=args.dataset,
    )
    xs = []
    ys = []
    for vid in dataset.keys:
        dialogue = dataset.copy_dialogue(vid)
        for index, label in enumerate(dialogue["labels"]):
            xs.append(vector_from_dialogue(dialogue, index, feature_set))
            ys.append(int(label))
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=args.max_iter,
            class_weight="balanced",
            solver="lbfgs",
        ),
    )
    model.fit(np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64))
    return model


def manifest_sample(args):
    rows_by_family = defaultdict(list)
    with Path(args.manifest).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows_by_family[str(row["conflict_type"])].append(row)
    rng = np.random.RandomState(args.seed)
    selected = {}
    for family in DEFAULT_UNSEEN_CONFLICTS:
        rows = rows_by_family.get(family, [])
        if len(rows) > args.per_family:
            indices = rng.choice(len(rows), size=args.per_family, replace=False)
            rows = [rows[int(index)] for index in indices]
        selected[family] = rows
    return selected


def evaluate_proxy(args, model, feature_set):
    dataset = M3NetConflictDataset(
        args.feature_pickle,
        args.roberta_pickle,
        split="test",
        conflict_types=DEFAULT_UNSEEN_CONFLICTS,
        conflict_prob=1.0,
        seed=args.seed,
        dataset_name=args.dataset,
        manifest_path=args.manifest,
    )
    key_by_dialogue_id = {str(key): key for key in dataset.keys}
    clean_cache = {}
    conflict_cache = {}
    selected = manifest_sample(args)
    family_results = {}
    all_clean_y = []
    all_clean_pred = []
    all_conflict_y = []
    all_conflict_pred = []

    for family, rows in selected.items():
        clean_y = []
        clean_pred = []
        conflict_y = []
        conflict_pred = []
        for row in rows:
            vid = str(row["dialogue_id"])
            index = int(row["utterance_id"])
            if vid not in key_by_dialogue_id:
                raise KeyError(f"Manifest dialogue_id={vid} is not present in the proxy dataset")
            key = key_by_dialogue_id[vid]
            if vid not in clean_cache:
                clean_cache[vid] = dataset.copy_dialogue(key)
            if vid not in conflict_cache:
                conflict_cache[vid] = dataset.make_view(key)
            clean_dialogue = clean_cache[vid]
            conflict_dialogue = conflict_cache[vid]
            label = int(clean_dialogue["labels"][index])
            clean_vec = vector_from_dialogue(clean_dialogue, index, feature_set).reshape(1, -1)
            conflict_vec = vector_from_dialogue(conflict_dialogue, index, feature_set).reshape(1, -1)
            clean_y.append(label)
            conflict_y.append(label)
            clean_pred.append(int(model.predict(clean_vec)[0]))
            conflict_pred.append(int(model.predict(conflict_vec)[0]))
        clean_y_arr = np.asarray(clean_y, dtype=np.int64)
        clean_pred_arr = np.asarray(clean_pred, dtype=np.int64)
        conflict_y_arr = np.asarray(conflict_y, dtype=np.int64)
        conflict_pred_arr = np.asarray(conflict_pred, dtype=np.int64)
        clean_retention = float(np.mean(clean_pred_arr == clean_y_arr)) if len(clean_y_arr) else 0.0
        conflict_retention = (
            float(np.mean(conflict_pred_arr == conflict_y_arr)) if len(conflict_y_arr) else 0.0
        )
        family_results[family] = {
            "n": int(len(clean_y_arr)),
            "clean_target_top1_rate": clean_retention,
            "perturbed_target_top1_rate": conflict_retention,
            "delta": conflict_retention - clean_retention,
            "clean_weighted_f1": float(f1_score(clean_y_arr, clean_pred_arr, average="weighted", zero_division=0))
            if len(clean_y_arr)
            else 0.0,
            "perturbed_weighted_f1": float(
                f1_score(conflict_y_arr, conflict_pred_arr, average="weighted", zero_division=0)
            )
            if len(conflict_y_arr)
            else 0.0,
        }
        all_clean_y.extend(clean_y)
        all_clean_pred.extend(clean_pred)
        all_conflict_y.extend(conflict_y)
        all_conflict_pred.extend(conflict_pred)

    all_clean_y = np.asarray(all_clean_y, dtype=np.int64)
    all_clean_pred = np.asarray(all_clean_pred, dtype=np.int64)
    all_conflict_y = np.asarray(all_conflict_y, dtype=np.int64)
    all_conflict_pred = np.asarray(all_conflict_pred, dtype=np.int64)
    overall = {
        "n": int(len(all_clean_y)),
        "clean_target_top1_rate": float(np.mean(all_clean_pred == all_clean_y)),
        "perturbed_target_top1_rate": float(np.mean(all_conflict_pred == all_conflict_y)),
        "delta": float(np.mean(all_conflict_pred == all_conflict_y) - np.mean(all_clean_pred == all_clean_y)),
        "clean_weighted_f1": float(f1_score(all_clean_y, all_clean_pred, average="weighted", zero_division=0)),
        "perturbed_weighted_f1": float(
            f1_score(all_conflict_y, all_conflict_pred, average="weighted", zero_division=0)
        ),
    }
    return {"feature_set": feature_set, "overall": overall, "families": family_results}


def write_markdown(path, results):
    lines = [
        "# Label-Preservation Proxy Check",
        "",
        "Independent proxy: balanced multinomial logistic regression trained on clean MELD training features.",
        "Rows are sampled from the frozen held-out manifest with the configured seed.",
        "",
    ]
    for result in results:
        lines.extend(
            [
                f"## Feature set: {result['feature_set']}",
                "",
                "| Family | N | Clean target top-1 | Perturbed target top-1 | Delta | Clean W-F1 | Perturbed W-F1 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for family, row in result["families"].items():
            lines.append(
                "| {family} | {n} | {clean:.1f}% | {perturbed:.1f}% | {delta:+.1f} pp | {cw:.1f}% | {pw:.1f}% |".format(
                    family=family,
                    n=row["n"],
                    clean=100.0 * row["clean_target_top1_rate"],
                    perturbed=100.0 * row["perturbed_target_top1_rate"],
                    delta=100.0 * row["delta"],
                    cw=100.0 * row["clean_weighted_f1"],
                    pw=100.0 * row["perturbed_weighted_f1"],
                )
            )
        overall = result["overall"]
        lines.append(
            "| **overall** | {n} | {clean:.1f}% | {perturbed:.1f}% | {delta:+.1f} pp | {cw:.1f}% | {pw:.1f}% |".format(
                n=overall["n"],
                clean=100.0 * overall["clean_target_top1_rate"],
                perturbed=100.0 * overall["perturbed_target_top1_rate"],
                delta=100.0 * overall["delta"],
                cw=100.0 * overall["clean_weighted_f1"],
                pw=100.0 * overall["perturbed_weighted_f1"],
            )
        )
        lines.append("")
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Run a bounded label-preservation proxy check.")
    parser.add_argument("--manifest", default="experiments/manifests/unseen_meld_2026_cast_strict.jsonl")
    parser.add_argument("--feature-pickle", default="MELD_features/MELD_features_raw1.pkl")
    parser.add_argument("--roberta-pickle", default="MELD_features/meld_features_roberta.pkl")
    parser.add_argument("--dataset", default="MELD")
    parser.add_argument("--feature-set", default="multimodal", choices=["multimodal", "text", "audio_visual"])
    parser.add_argument("--also-text", action="store_true")
    parser.add_argument("--per-family", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--output-dir", default="experiments/label_preservation_proxy")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_sets = [args.feature_set]
    if args.also_text and "text" not in feature_sets:
        feature_sets.append("text")
    results = []
    for feature_set in feature_sets:
        model = train_proxy(args, feature_set)
        result = evaluate_proxy(args, model, feature_set)
        results.append(result)
    payload = {
        "manifest": args.manifest,
        "per_family": args.per_family,
        "seed": args.seed,
        "proxy": "balanced multinomial logistic regression on clean training features",
        "results": results,
    }
    (output_dir / "label_preservation_proxy.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(output_dir / "label_preservation_proxy.md", results)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
