import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cast_metrics import classification_metrics, ece_score, paired_conflict_sensitivity, write_json


OUT = ROOT / "experiments" / "multimedia_failures"

TYPE_GROUPS = {
    "Audio": ["audio_snr_20db", "audio_snr_10db", "audio_truncation"],
    "Visual": ["visual_face_occlusion", "visual_face_missing", "visual_track_failure"],
    "Text / ASR": ["text_asr_dropout", "text_asr_substitution", "transcript_mismatch"],
    "Cross-modal": ["av_temporal_shift", "speaker_context_mismatch"],
}

TYPE_DESCRIPTIONS = {
    "audio_snr_20db": ("audio", "background noise at 20 dB SNR", "additive feature noise calibrated to signal power"),
    "audio_snr_10db": ("audio", "strong background noise at 10 dB SNR", "additive feature noise calibrated to signal power"),
    "audio_truncation": ("audio", "utterance audio clipping or partial capture", "attenuate acoustic vector and mask a contiguous feature block"),
    "visual_face_occlusion": ("visual", "partial face occlusion", "mask a contiguous block of visual face features"),
    "visual_face_missing": ("visual", "face missing / detector failure", "zero visual vector and visual modality mask"),
    "visual_track_failure": ("visual", "face-track identity drift", "replace visual features with a nearby utterance"),
    "text_asr_dropout": ("text", "ASR word deletion", "attenuate text representation and mask a feature block"),
    "text_asr_substitution": ("text", "ASR word substitution", "blend with same-label text features plus small noise"),
    "transcript_mismatch": ("text", "wrong transcript aligned to the utterance", "replace text features with a different-emotion transcript"),
    "av_temporal_shift": ("multi", "audio-video temporal misalignment", "shift audio or visual features to a neighboring utterance"),
    "speaker_context_mismatch": ("context", "speaker/context mismatch", "alter speaker context and same-label text context"),
}

METHODS = [
    (
        "M3Net",
        ROOT / "runs" / "eval_m3net_multimedia_failures" / "clean_rows.jsonl",
        ROOT / "runs" / "eval_m3net_multimedia_failures" / "multimedia_conflict_rows.jsonl",
    ),
    (
        "CMERC-BestF1",
        ROOT / "runs" / "eval_cmerc_multimedia_failures" / "clean_rows.jsonl",
        ROOT / "runs" / "eval_cmerc_multimedia_failures" / "multimedia_conflict_rows.jsonl",
    ),
    (
        "CAST + CIR-damp",
        ROOT / "runs" / "cast_multimedia_failures_gamma0.3" / "test_clean.jsonl",
        ROOT / "runs" / "cast_multimedia_failures_gamma0.3" / "test_seen_conflict.jsonl",
    ),
]


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def fmt(value, digits=2):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def row_key(row):
    return (str(row["dialogue_id"]), int(row["utterance_id"]))


def summarize_subset(conflict_rows, clean_by_key):
    if not conflict_rows:
        return {
            "n": 0,
            "w_f1": None,
            "ece_percent": None,
            "cir": None,
            "source_acc": None,
        }
    labels = np.asarray([row["label"] for row in conflict_rows], dtype=np.int64)
    preds = np.asarray([row["pred"] for row in conflict_rows], dtype=np.int64)
    probs = np.asarray([row["prob_cal"] for row in conflict_rows], dtype=np.float64)
    report = classification_metrics(labels, preds, probs=probs, n_classes=7)

    clean_conf = []
    conflict_conf = []
    clean_score = []
    conflict_score = []
    for row in conflict_rows:
        clean = clean_by_key.get(row_key(row))
        if clean is None:
            continue
        clean_conf.append(clean["confidence_cal"])
        conflict_conf.append(row["confidence_cal"])
        clean_score.append(clean.get("conflict_score", 0.0))
        conflict_score.append(row.get("conflict_score", 0.0))
    sensitivity = paired_conflict_sensitivity(clean_conf, conflict_conf, clean_score, conflict_score)

    source_gold = np.asarray([row.get("source_gold_id", 0) for row in conflict_rows], dtype=np.int64)
    source_pred = np.asarray([row.get("source_pred_id", 0) for row in conflict_rows], dtype=np.int64)
    source_mask = source_gold > 0
    source_acc = None
    if source_mask.any() and source_pred[source_mask].max(initial=0) > 0:
        source_acc = float((source_gold[source_mask] == source_pred[source_mask]).mean() * 100.0)

    confidence = np.asarray([row["confidence_cal"] for row in conflict_rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in conflict_rows], dtype=np.int64)
    ece = ece_score(confidence, correct)
    return {
        "n": len(conflict_rows),
        "w_f1": report.get("w_f1_all"),
        "ece_percent": None if ece is None else ece * 100.0,
        "cir": sensitivity.get("cir"),
        "source_acc": source_acc,
    }


def raw_media_manifest():
    root = Path(r"D:\LNNU\idea2\Dataset\MELD.Raw")
    split_info = {
        "train": ("train_sent_emo.csv", "train_splits"),
        "dev": ("dev_sent_emo.csv", "dev_splits_complete"),
        "test": ("test_sent_emo.csv", "output_repeated_splits_test"),
    }
    rows = []
    for split, (csv_name, folder_name) in split_info.items():
        csv_path = root / csv_name
        media_dir = root / folder_name
        total = 0
        matched = 0
        if csv_path.exists() and media_dir.exists():
            with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
                reader = csv.DictReader(f)
                for item in reader:
                    total += 1
                    media_path = media_dir / f"dia{item.get('Dialogue_ID')}_utt{item.get('Utterance_ID')}.mp4"
                    if media_path.exists():
                        matched += 1
        rows.append(
            {
                "split": split,
                "csv_utterances": total,
                "mp4_files_matched": matched,
                "media_dir": str(media_dir),
            }
        )
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean_rows_by_method = {}
    conflict_rows_by_method = {}
    for method, clean_path, conflict_path in METHODS:
        clean_rows = read_jsonl(clean_path)
        conflict_rows = read_jsonl(conflict_path)
        clean_rows_by_method[method] = {row_key(row): row for row in clean_rows}
        conflict_rows_by_method[method] = conflict_rows

    group_rows = []
    type_rows = []
    for group, types in TYPE_GROUPS.items():
        group_record = {"group": group, "types": types, "methods": {}}
        for method, _, _ in METHODS:
            rows = [row for row in conflict_rows_by_method[method] if row.get("conflict_type") in types]
            group_record["methods"][method] = summarize_subset(rows, clean_rows_by_method[method])
        group_rows.append(group_record)

    for conflict_type, (source, raw_failure, proxy) in TYPE_DESCRIPTIONS.items():
        record = {
            "conflict_type": conflict_type,
            "source": source,
            "raw_failure": raw_failure,
            "proxy": proxy,
            "methods": {},
        }
        for method, _, _ in METHODS:
            rows = [row for row in conflict_rows_by_method[method] if row.get("conflict_type") == conflict_type]
            record["methods"][method] = summarize_subset(rows, clean_rows_by_method[method])
        type_rows.append(record)

    payload = {
        "raw_media_manifest": raw_media_manifest(),
        "type_groups": TYPE_GROUPS,
        "type_descriptions": TYPE_DESCRIPTIONS,
        "group_rows": group_rows,
        "type_rows": type_rows,
        "note": (
            "The suite is raw-media grounded but feature-level: MELD utterance MP4 files are verified, "
            "while perturbations are applied to pre-extracted text/audio/visual representations because "
            "the current checkpoints do not include raw audio/video encoders."
        ),
    }
    write_json(OUT / "multimedia_failure_summary.json", payload)

    lines = [
        "# Multimedia Failure Suite",
        "",
        "This suite strengthens the TOMM multimedia framing by mapping the conflict protocol to realistic media-pipeline failures. It is raw-media grounded but still feature-level: MELD utterance MP4 files are verified, while perturbations are applied to the pre-extracted M3Net/RoBERTa representations used by the current checkpoints.",
        "",
        "## Raw Media Manifest",
        "",
        "| Split | CSV utterances | Matched MP4 files | Media directory |",
        "|---|---:|---:|---|",
    ]
    for row in payload["raw_media_manifest"]:
        lines.append(
            f"| {row['split']} | {row['csv_utterances']} | {row['mp4_files_matched']} | `{row['media_dir']}` |"
        )

    lines.extend(
        [
            "",
            "## Perturbation Mapping",
            "",
            "| Type | Source | Media failure represented | Current proxy |",
            "|---|---|---|---|",
        ]
    )
    for conflict_type, (source, raw_failure, proxy) in TYPE_DESCRIPTIONS.items():
        lines.append(f"| `{conflict_type}` | {source} | {raw_failure} | {proxy} |")

    lines.extend(
        [
            "",
            "## Group Summary",
            "",
            "| Group | Perturbations | M3Net W-F1 | CMERC W-F1 | CAST+CIR W-F1 | CAST+CIR ECE % | CAST+CIR CIR | CAST Source Acc |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in group_rows:
        cast = row["methods"]["CAST + CIR-damp"]
        lines.append(
            f"| {row['group']} | {', '.join('`' + x + '`' for x in row['types'])} | "
            f"{fmt(row['methods']['M3Net']['w_f1'])} | {fmt(row['methods']['CMERC-BestF1']['w_f1'])} | "
            f"{fmt(cast['w_f1'])} | {fmt(cast['ece_percent'])} | {fmt(cast['cir'], 3)} | {fmt(cast['source_acc'])} |"
        )

    lines.extend(
        [
            "",
            "## Per-Type Summary",
            "",
            "| Type | M3Net W-F1 | CMERC W-F1 | CAST+CIR W-F1 | CAST+CIR ECE % | CAST+CIR CIR | CAST Source Acc | N |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in type_rows:
        cast = row["methods"]["CAST + CIR-damp"]
        lines.append(
            f"| `{row['conflict_type']}` | {fmt(row['methods']['M3Net']['w_f1'])} | "
            f"{fmt(row['methods']['CMERC-BestF1']['w_f1'])} | {fmt(cast['w_f1'])} | "
            f"{fmt(cast['ece_percent'])} | {fmt(cast['cir'], 3)} | {fmt(cast['source_acc'])} | {cast['n']} |"
        )

    lines.extend(
        [
            "",
            "## Takeaways",
            "",
            "- The added suite covers audio degradation, visual face failures, ASR/transcript errors, and cross-modal synchronization/context mismatch, which are closer to multimedia system failures than generic feature swaps.",
            "- The current evidence should be described as semi-realistic or raw-media-grounded feature perturbation, not as full raw-waveform/video re-extraction.",
            "- A stronger TOMM submission can cite this suite in the main paper and keep the raw encoder re-extraction limitation explicit.",
            "",
        ]
    )
    (OUT / "multimedia_failure_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote multimedia failure artifacts to {OUT}")


if __name__ == "__main__":
    main()
