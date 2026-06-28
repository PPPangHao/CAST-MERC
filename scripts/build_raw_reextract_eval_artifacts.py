import argparse
import csv
import json
import math
import random
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from cast_data import MELD_EMOTION_TO_ID, hashed_text_features
import build_raw_level_sanity_artifacts as raw_sanity


OUT = ROOT / "experiments" / "supplemental"
PERTURBATIONS = [
    "clean",
    "audio_snr_10db",
    "audio_truncation",
    "visual_center_occlusion",
    "visual_frame_drop",
    "text_asr_deletion",
    "text_asr_substitution",
    "transcript_mismatch",
]


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def split_paths(dataset_root, split):
    csv_name = {
        "train": "train_sent_emo.csv",
        "dev": "dev_sent_emo.csv",
        "test": "test_sent_emo.csv",
    }[split]
    media_dir = {
        "train": "train_splits",
        "dev": "dev_splits_complete",
        "test": "output_repeated_splits_test",
    }[split]
    return dataset_root / csv_name, dataset_root / media_dir


def read_rows(dataset_root, split):
    csv_path, media_dir = split_paths(dataset_root, split)
    rows = []
    for encoding in ["cp1252", "utf-8-sig", "latin1"]:
        try:
            with open(csv_path, "r", encoding=encoding, newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    emotion = str(row["Emotion"]).strip().lower()
                    if emotion not in MELD_EMOTION_TO_ID:
                        continue
                    did = int(row["Dialogue_ID"])
                    uid = int(row["Utterance_ID"])
                    media_path = media_dir / f"dia{did}_utt{uid}.mp4"
                    if not media_path.exists() or media_path.stat().st_size <= 1024:
                        continue
                    rows.append(
                        {
                            "split": split,
                            "dialogue_id": did,
                            "utterance_id": uid,
                            "utterance": row["Utterance"],
                            "emotion": emotion,
                            "label": MELD_EMOTION_TO_ID[emotion],
                            "media_path": media_path,
                        }
                    )
            return rows
        except UnicodeDecodeError:
            rows = []
    return rows


def stratified_sample(rows, size, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[row["label"]].append(row)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    labels = sorted(groups)
    while len(selected) < size and any(groups[label] for label in labels):
        for label in labels:
            if groups[label] and len(selected) < size:
                selected.append(groups[label].pop())
    rng.shuffle(selected)
    return selected


def compress_feature(vector, dim):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    if vector.size == dim:
        return vector
    if vector.size < dim:
        out = np.zeros(dim, dtype=np.float32)
        out[: vector.size] = vector
        return out
    edges = np.linspace(0, vector.size, dim + 1).round().astype(int)
    out = np.zeros(dim, dtype=np.float32)
    for idx, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        end = max(end, start + 1)
        out[idx] = float(vector[start:end].mean())
    return out


def extract_audio_feature(row, tmp_dir, perturbation, rng):
    wav_path = tmp_dir / f"{row['split']}_{row['dialogue_id']}_{row['utterance_id']}.wav"
    raw_sanity.extract_wav(row["media_path"], wav_path)
    y, sr = raw_sanity.read_wav_float(wav_path)
    if perturbation == "audio_snr_10db":
        y = raw_sanity.add_snr_noise(y, 10.0, rng)
    elif perturbation == "audio_truncation":
        y = raw_sanity.truncate_audio(y, keep_fraction=0.5)
    feature = raw_sanity.log_spectral_summary(y, sr)
    if feature is None:
        feature = np.zeros(80, dtype=np.float32)
    return compress_feature(feature, 300)


def extract_visual_feature(row, perturbation):
    frames = raw_sanity.read_video_frames(row["media_path"], max_frames=12)
    if perturbation == "visual_center_occlusion":
        frames = raw_sanity.occlude_frames(frames)
    elif perturbation == "visual_frame_drop":
        frames = raw_sanity.drop_frames(frames)
    feature = raw_sanity.frame_grid_summary(frames)
    if feature is None:
        feature = np.zeros(2048, dtype=np.float32)
    return compress_feature(feature, 342)


def perturb_text(row, perturbation, rng, mismatch_pool):
    text = row["utterance"]
    if perturbation == "text_asr_deletion":
        return raw_sanity.delete_words(text, rng, drop_prob=0.25)
    if perturbation == "text_asr_substitution":
        return raw_sanity.substitute_words(text, rng, sub_prob=0.20)
    if perturbation == "transcript_mismatch":
        candidates = [candidate for candidate in mismatch_pool if candidate["label"] != row["label"]]
        return rng.choice(candidates)["utterance"] if candidates else text
    return text


def extract_matrix(rows, tmp_dir, perturbation, seed, clean_parts=None):
    offset = sum((idx + 1) * ord(char) for idx, char in enumerate(str(perturbation))) % 100000
    rng = random.Random(seed + offset)
    np_rng = np.random.default_rng(seed + offset)
    mismatch_pool = rows
    features = []
    labels = []
    failures = []
    for idx, row in enumerate(rows):
        try:
            if clean_parts is not None and perturbation not in {"text_asr_deletion", "text_asr_substitution", "transcript_mismatch"}:
                text_feature = clean_parts[idx]["text"]
            else:
                text = perturb_text(row, perturbation, rng, mismatch_pool)
                text_feature = hashed_text_features([text], dim=1024)[0]

            if clean_parts is not None and perturbation not in {"audio_snr_10db", "audio_truncation"}:
                audio_feature = clean_parts[idx]["audio"]
            else:
                audio_feature = extract_audio_feature(row, tmp_dir, perturbation, np_rng)

            if clean_parts is not None and perturbation not in {"visual_center_occlusion", "visual_frame_drop"}:
                visual_feature = clean_parts[idx]["visual"]
            else:
                visual_feature = extract_visual_feature(row, perturbation)

            features.append(np.concatenate([text_feature, audio_feature, visual_feature]).astype(np.float32))
            labels.append(int(row["label"]))
        except Exception as exc:  # pragma: no cover - diagnostic artifact
            failures.append(
                {
                    "dialogue_id": row["dialogue_id"],
                    "utterance_id": row["utterance_id"],
                    "perturbation": perturbation,
                    "error": str(exc),
                }
            )
    if not features:
        return np.zeros((0, 1666), dtype=np.float32), np.zeros(0, dtype=np.int64), [], failures
    parts = []
    for feature in features:
        parts.append(
            {
                "text": feature[:1024],
                "audio": feature[1024:1324],
                "visual": feature[1324:1666],
            }
        )
    return np.stack(features, axis=0), np.asarray(labels, dtype=np.int64), parts, failures


def evaluate(model, x, y):
    pred = model.predict(x)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred) * 100.0),
        "w_f1": float(f1_score(y, pred, average="weighted", zero_division=0) * 100.0),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0) * 100.0),
    }


def build_eval(dataset_root, train_size, dev_size, test_size, seed):
    train_rows = stratified_sample(read_rows(dataset_root, "train"), train_size, seed)
    dev_rows = stratified_sample(read_rows(dataset_root, "dev"), dev_size, seed + 1)
    test_rows = stratified_sample(read_rows(dataset_root, "test"), test_size, seed + 2)
    failures = []

    tmp_root = OUT / "raw_reextract_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        tmp_dir = Path(tmp)
        x_train, y_train, _train_parts, train_failures = extract_matrix(train_rows, tmp_dir, "clean", seed)
        x_dev, y_dev, _dev_parts, dev_failures = extract_matrix(dev_rows, tmp_dir, "clean", seed + 10)
        x_test_clean, y_test, test_parts, test_failures = extract_matrix(test_rows, tmp_dir, "clean", seed + 20)
        failures.extend(train_failures + dev_failures + test_failures)

        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"),
        )
        clf.fit(x_train, y_train)
        dev_report = evaluate(clf, x_dev, y_dev)
        reports = {"clean": evaluate(clf, x_test_clean, y_test)}

        for perturbation in PERTURBATIONS:
            if perturbation == "clean":
                continue
            x_test, y_pert, _parts, pert_failures = extract_matrix(
                test_rows,
                tmp_dir,
                perturbation,
                seed + 30,
                clean_parts=test_parts,
            )
            failures.extend(pert_failures)
            reports[perturbation] = evaluate(clf, x_test, y_pert)
            reports[perturbation]["delta_w_f1_vs_clean"] = reports[perturbation]["w_f1"] - reports["clean"]["w_f1"]

    return {
        "note": (
            "Small-scale raw-level feature re-extraction evaluation. Features are re-extracted from raw MELD text/MP4 "
            "using hashed transcript features, ffmpeg+scipy STFT audio summaries, and OpenCV frame-grid visual summaries. "
            "A lightweight utterance-level logistic-regression classifier is trained on clean re-extracted features. "
            "This is not the original M3Net/CMERC/OpenFace/opensmile feature stack and should not be compared as a main-system W-F1 result."
        ),
        "dataset_root": str(dataset_root),
        "seed": seed,
        "sizes": {
            "train": len(train_rows),
            "dev": len(dev_rows),
            "test": len(test_rows),
            "feature_dim": int(x_train.shape[1]) if len(x_train) else 1666,
        },
        "dev_clean": dev_report,
        "test": reports,
        "failures": failures[:20],
        "failure_count": len(failures),
    }


def render_markdown(payload):
    lines = [
        "# Small-Scale Raw-Level Feature Re-Extraction Evaluation",
        "",
        payload["note"],
        "",
        f"Train/dev/test utterances: {payload['sizes']['train']} / {payload['sizes']['dev']} / {payload['sizes']['test']}. Feature dim: {payload['sizes']['feature_dim']}.",
        f"Dev clean W-F1: {fmt(payload['dev_clean']['w_f1'])}. Extraction failures: {payload['failure_count']}.",
        "",
        "| Test condition | N | Accuracy | W-F1 | Macro-F1 | Delta W-F1 vs clean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    clean_w = payload["test"]["clean"]["w_f1"]
    for name in PERTURBATIONS:
        report = payload["test"][name]
        delta = 0.0 if name == "clean" else report.get("delta_w_f1_vs_clean", report["w_f1"] - clean_w)
        lines.append(
            f"| `{name}` | {report['n']} | {fmt(report['accuracy'])} | {fmt(report['w_f1'])} | {fmt(report['macro_f1'])} | {fmt(delta)} |"
        )
    lines.extend(
        [
            "",
            "Scope: this evaluates raw perturbation -> feature re-extraction -> lightweight classifier prediction on a small subset. It is a stronger check than a distance-only sanity test, but it is not a replacement for full M3Net/CMERC-compatible raw feature re-extraction.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Build a small raw-level feature re-extraction evaluation.")
    parser.add_argument("--dataset-root", default=r"D:\LNNU\idea2\Dataset\MELD.Raw")
    parser.add_argument("--train-size", type=int, default=420)
    parser.add_argument("--dev-size", type=int, default=140)
    parser.add_argument("--test-size", type=int, default=280)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args()
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    payload = build_eval(
        dataset_root=Path(args.dataset_root),
        train_size=args.train_size,
        dev_size=args.dev_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    write_json(OUT / "raw_reextract_eval.json", payload)
    write_text(OUT / "raw_reextract_eval.md", render_markdown(payload))
    print(f"Wrote raw re-extraction evaluation artifacts to {OUT}")


if __name__ == "__main__":
    main()
