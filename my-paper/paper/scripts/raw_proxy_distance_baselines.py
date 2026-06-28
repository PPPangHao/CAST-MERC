#!/usr/bin/env python
"""Feature/proxy distance baselines for CAST-MERC perturbations.

The script computes clean-clean, clean-perturbed, and random-pair distances
from existing MELD feature pickles. It does not perform raw-level extraction
or model training.
"""

import argparse
import csv
import json
import math
import pickle
import random
from pathlib import Path


def infer_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "MELD_features").exists() and (parent / "cast_data.py").exists():
            return parent
    return here.parents[3]


def infer_paper_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_pickle(path: Path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def align_rows(values, length, dim=None):
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] < length:
        pad = np.zeros((length - arr.shape[0], arr.shape[1]), dtype=arr.dtype)
        arr = np.concatenate([arr, pad], axis=0)
    arr = arr[:length]
    if dim is not None:
        if arr.shape[1] < dim:
            pad = np.zeros((arr.shape[0], dim - arr.shape[1]), dtype=arr.dtype)
            arr = np.concatenate([arr, pad], axis=1)
        arr = arr[:, :dim]
    return arr.astype("float64")


def load_feature_records(feature_pickle: Path, roberta_pickle: Path, split="test"):
    import numpy as np

    raw = load_pickle(feature_pickle)
    (
        _video_ids,
        _video_speakers,
        video_labels,
        _video_text,
        video_audio,
        video_visual,
        _video_sentence,
        train_vids,
        test_vids,
        *_rest,
    ) = raw
    roberta = load_pickle(roberta_pickle)
    if len(roberta) == 10:
        roberta1, roberta2, roberta3, roberta4 = roberta[2], roberta[3], roberta[4], roberta[5]
        valid_ids = roberta[9] if len(roberta) > 9 else []
    else:
        roberta1, roberta2, roberta3, roberta4 = roberta[3], roberta[4], roberta[5], roberta[6]
        valid_ids = roberta[10] if len(roberta) > 10 else []
    if split == "test":
        keys = list(test_vids)
    elif split in {"dev", "valid"}:
        keys = [vid for vid in list(valid_ids) if vid in video_labels]
    elif split == "train":
        keys = list(train_vids)
    else:
        keys = list(dict.fromkeys(list(train_vids) + list(valid_ids) + list(test_vids)))
    records = []
    for did in keys:
        if did not in video_labels or did not in roberta1:
            continue
        labels = list(video_labels[did])
        length = len(labels)
        text_layers = [
            align_rows(roberta1[did], length, 1024),
            align_rows(roberta2[did], length, 1024),
            align_rows(roberta3[did], length, 1024),
            align_rows(roberta4[did], length, 1024),
        ]
        text = np.mean(text_layers, axis=0)
        audio = align_rows(video_audio[did], length, 300)
        visual = align_rows(video_visual[did], length, 342)
        for uid in range(length):
            records.append(
                {
                    "dialogue_id": str(did),
                    "utterance_id": int(uid),
                    "label": int(labels[uid]),
                    "text": text[uid],
                    "audio": audio[uid],
                    "visual": visual[uid],
                }
            )
    return records


def l2(a, b):
    import numpy as np

    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    return float(np.linalg.norm(a - b))


def cosine_distance(a, b):
    import numpy as np

    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    denom = norm_a * norm_b
    if norm_a <= 1e-12 and norm_b <= 1e-12:
        return 0.0
    if denom <= 1e-12:
        return 1.0
    return float(1.0 - float(np.dot(a, b)) / denom)


def perturb(record, records_by_label, rng, modality, mode):
    import numpy as np

    out = {key: (value.copy() if hasattr(value, "copy") else value) for key, value in record.items()}
    if mode == "swap":
        candidates = [item for item in records_by_label.get(record["label"], []) if item is not record]
        if not candidates:
            candidates = [item for items in records_by_label.values() for item in items if item is not record]
        donor = rng.choice(candidates)
        out[modality] = donor[modality].copy()
    elif mode == "opposite_swap":
        candidates = [item for label, items in records_by_label.items() if label != record["label"] for item in items]
        donor = rng.choice(candidates)
        out[modality] = donor[modality].copy()
    elif mode == "dropout":
        out[modality] = np.zeros_like(out[modality])
    elif mode == "noise":
        vec = out[modality]
        scale = max(float(np.std(vec)), 1e-6) * 0.5
        out[modality] = vec + rng.normalvariate(0.0, scale) * np.ones_like(vec)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return out


def vector(record, modalities):
    import numpy as np

    return np.concatenate([record[name] for name in modalities], axis=0)


def roc_auc(labels, scores):
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    pairs = sorted((float(score), int(label)) for label, score in zip(labels, scores))
    rank_sum = 0.0
    idx = 0
    while idx < len(pairs):
        end = idx + 1
        while end < len(pairs) and pairs[end][0] == pairs[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for j in range(idx, end):
            if pairs[j][1] == 1:
                rank_sum += avg_rank
        idx = end
    return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def percentile(values, pct):
    values = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not values:
        return None
    if len(values) == 1:
        return values[0]
    pos = (len(values) - 1) * pct / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def summarize(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not values:
        return {"n": 0, "mean": None, "std": None, "median": None, "q05": None, "q95": None}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {
        "n": len(values),
        "mean": mean,
        "std": math.sqrt(var),
        "median": percentile(values, 50),
        "q05": percentile(values, 5),
        "q95": percentile(values, 95),
    }


def fmt(value, digits=4):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def render_markdown(payload):
    lines = [
        "# Raw/Proxy Distance Baselines",
        "",
        "This first-batch run uses existing M3Net/RoBERTa feature pickles as feature-space/proxy assets. It does not perform full raw-level re-extraction and does not validate natural human-perceived conflict.",
        "",
        f"Sampled rows: {payload['sample_size']}. Seed: {payload['seed']}. Split: `{payload['split']}`.",
        "",
        "| Comparison | Modalities | Cosine mean | Cosine std | L2 mean | L2 std | N |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in payload["summary_rows"]:
        lines.append(
            f"| {row['comparison']} | {row['modalities']} | {fmt(row['cosine']['mean'])} | {fmt(row['cosine']['std'])} | {fmt(row['l2']['mean'])} | {fmt(row['l2']['std'])} | {row['cosine']['n']} |"
        )
    lines.extend(
        [
            "",
            "## Threshold Detector",
            "",
            "| Positive class | Negative class | Modalities | Score | AUROC |",
            "|---|---|---|---|---:|",
        ]
    )
    for row in payload["threshold_detector"]:
        lines.append(
            f"| {row['positive']} | {row['negative']} | {row['modalities']} | {row['score']} | {fmt(row['auroc'], 4)} |"
        )
    lines.extend(
        [
            "",
            "Interpretation guard: these numbers can support cautious feature-space distance sanity checks. They cannot support a claim that feature-space conflict is natural, human validated, or equivalent to raw multimedia conflict.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", default=str(infer_project_root()))
    parser.add_argument("--output-dir", default=str(infer_paper_root() / "paper_rewriting_output/experiments/p0_raw_proxy_distance"))
    parser.add_argument("--split", default="test", choices=["train", "dev", "valid", "test", "all"])
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    project_root = Path(args.project_root)
    output_dir = Path(args.output_dir)
    feature_pickle = project_root / "MELD_features/MELD_features_raw1.pkl"
    roberta_pickle = project_root / "MELD_features/meld_features_roberta.pkl"
    payload = {
        "project_root": str(project_root),
        "feature_pickle": str(feature_pickle),
        "roberta_pickle": str(roberta_pickle),
        "split": args.split,
        "seed": args.seed,
        "sample_size": 0,
        "summary_rows": [],
        "threshold_detector": [],
        "gap_report": [],
    }
    if not feature_pickle.exists() or not roberta_pickle.exists():
        payload["gap_report"].append("Required feature pickle or RoBERTa pickle is missing.")
        output_dir.mkdir(parents=True, exist_ok=True)
        write_json(output_dir / "raw_proxy_distance_baselines.json", payload)
        (output_dir / "raw_proxy_distance_baselines.md").write_text(render_markdown(payload), encoding="utf-8")
        print(f"Wrote gap report to {output_dir}")
        return

    records = load_feature_records(feature_pickle, roberta_pickle, args.split)
    rng = random.Random(args.seed)
    rng.shuffle(records)
    records = records[: min(args.sample_size, len(records))]
    payload["sample_size"] = len(records)
    records_by_label = {}
    for item in records:
        records_by_label.setdefault(item["label"], []).append(item)

    comparisons = []
    for idx, record in enumerate(records):
        same_dialogue_candidates = [
            item
            for item in records
            if item["dialogue_id"] == record["dialogue_id"] and item["utterance_id"] != record["utterance_id"]
        ]
        if not same_dialogue_candidates:
            same_dialogue_candidates = [item for item in records if item is not record]
        clean_clean = rng.choice(same_dialogue_candidates)
        random_pair = rng.choice([item for item in records if item is not record])
        perturb_specs = [
            ("text_swap", "text", "swap"),
            ("audio_swap", "audio", "swap"),
            ("visual_swap", "visual", "swap"),
            ("text_opposite_swap", "text", "opposite_swap"),
            ("audio_dropout", "audio", "dropout"),
            ("visual_dropout", "visual", "dropout"),
        ]
        for modalities in [("text",), ("audio",), ("visual",), ("text", "audio", "visual")]:
            base_vec = vector(record, modalities)
            cc_vec = vector(clean_clean, modalities)
            rp_vec = vector(random_pair, modalities)
            comparisons.append(
                {
                    "comparison": "clean-clean",
                    "modalities": "+".join(modalities),
                    "cosine": cosine_distance(base_vec, cc_vec),
                    "l2": l2(base_vec, cc_vec),
                }
            )
            comparisons.append(
                {
                    "comparison": "random-pair",
                    "modalities": "+".join(modalities),
                    "cosine": cosine_distance(base_vec, rp_vec),
                    "l2": l2(base_vec, rp_vec),
                }
            )
        for name, modality, mode in perturb_specs:
            perturbed = perturb(record, records_by_label, rng, modality, mode)
            for modalities in [(modality,), ("text", "audio", "visual")]:
                base_vec = vector(record, modalities)
                pert_vec = vector(perturbed, modalities)
                comparisons.append(
                    {
                        "comparison": f"clean-perturbed:{name}",
                        "modalities": "+".join(modalities),
                        "cosine": cosine_distance(base_vec, pert_vec),
                        "l2": l2(base_vec, pert_vec),
                    }
                )

    grouped = {}
    for row in comparisons:
        grouped.setdefault((row["comparison"], row["modalities"]), {"cosine": [], "l2": []})
        grouped[(row["comparison"], row["modalities"])]["cosine"].append(row["cosine"])
        grouped[(row["comparison"], row["modalities"])]["l2"].append(row["l2"])
    for (comparison, modalities), values in sorted(grouped.items()):
        payload["summary_rows"].append(
            {
                "comparison": comparison,
                "modalities": modalities,
                "cosine": summarize(values["cosine"]),
                "l2": summarize(values["l2"]),
            }
        )

    for modalities in ["text", "audio", "visual", "text+audio+visual"]:
        clean = [row for row in comparisons if row["modalities"] == modalities and row["comparison"] == "clean-clean"]
        random_rows = [row for row in comparisons if row["modalities"] == modalities and row["comparison"] == "random-pair"]
        perturbed = [row for row in comparisons if row["modalities"] == modalities and row["comparison"].startswith("clean-perturbed")]
        for metric in ["cosine", "l2"]:
            if clean and perturbed:
                labels = [0] * len(clean) + [1] * len(perturbed)
                scores = [row[metric] for row in clean] + [row[metric] for row in perturbed]
                payload["threshold_detector"].append(
                    {
                        "positive": "clean-perturbed",
                        "negative": "clean-clean",
                        "modalities": modalities,
                        "score": metric,
                        "auroc": roc_auc(labels, scores),
                    }
                )
            if random_rows and perturbed:
                labels = [0] * len(random_rows) + [1] * len(perturbed)
                scores = [row[metric] for row in random_rows] + [row[metric] for row in perturbed]
                payload["threshold_detector"].append(
                    {
                        "positive": "clean-perturbed",
                        "negative": "random-pair",
                        "modalities": modalities,
                        "score": metric,
                        "auroc": roc_auc(labels, scores),
                    }
                )

    payload["gap_report"].append("Per-sample raw-level clean/perturbed feature vectors are not exported by the existing raw sanity scripts; current results are feature-space/proxy distances only.")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "raw_proxy_distance_baselines.json", payload)
    (output_dir / "raw_proxy_distance_baselines.md").write_text(render_markdown(payload), encoding="utf-8")
    with (output_dir / "raw_proxy_distance_pairs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["comparison", "modalities", "cosine", "l2"])
        writer.writeheader()
        writer.writerows(comparisons)
    print(f"Wrote raw/proxy distance baselines to {output_dir}")


if __name__ == "__main__":
    main()
