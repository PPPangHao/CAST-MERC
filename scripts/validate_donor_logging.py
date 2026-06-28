import argparse
import json
import sys
import types
from pathlib import Path


def install_torch_stub():
    if "torch" in sys.modules:
        return
    torch = types.ModuleType("torch")
    torch.float32 = "float32"
    torch.long = "long"
    torch.bool = "bool"

    def no_grad():
        def decorator(func):
            return func

        return decorator

    torch.no_grad = no_grad

    nn = types.ModuleType("torch.nn")
    functional = types.ModuleType("torch.nn.functional")
    utils_mod = types.ModuleType("torch.nn.utils")
    rnn = types.ModuleType("torch.nn.utils.rnn")
    rnn.pad_sequence = lambda *args, **kwargs: None
    utils_mod.rnn = rnn
    nn.functional = functional
    nn.utils = utils_mod
    torch.nn = nn

    utils_data = types.ModuleType("torch.utils.data")
    utils_data.Dataset = object
    utils_data.DataLoader = object
    utils = types.ModuleType("torch.utils")
    utils.data = utils_data
    torch.utils = utils

    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.functional"] = functional
    sys.modules["torch.nn.utils"] = utils_mod
    sys.modules["torch.nn.utils.rnn"] = rnn
    sys.modules["torch.utils"] = utils
    sys.modules["torch.utils.data"] = utils_data


def install_sklearn_stub():
    if "sklearn" in sys.modules:
        return
    sklearn = types.ModuleType("sklearn")
    metrics = types.ModuleType("sklearn.metrics")

    def _unused_metric(*args, **kwargs):
        raise RuntimeError("sklearn metric stub should not be used by donor logging validation")

    metrics.accuracy_score = _unused_metric
    metrics.confusion_matrix = _unused_metric
    metrics.f1_score = _unused_metric
    metrics.precision_recall_fscore_support = _unused_metric
    metrics.roc_auc_score = _unused_metric
    sklearn.metrics = metrics
    sys.modules["sklearn"] = sklearn
    sys.modules["sklearn.metrics"] = metrics


def load_project_modules(project_root):
    project_root = Path(project_root).resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    install_torch_stub()
    install_sklearn_stub()
    import numpy as np
    import cast_data
    import eval_conflict_protocol as ecp

    return np, cast_data, ecp


def make_cast_dialogues(np, split, n_dialogues=4, length=5):
    dialogues = []
    for didx in range(n_dialogues):
        labels = np.asarray([(didx + pos) % 7 for pos in range(length)], dtype=np.int64)
        speakers = np.asarray([(didx + pos) % 2 for pos in range(length)], dtype=np.int64)
        base = didx * 100 + (0 if split == "train" else 1000)
        dialogues.append(
            {
                "dialogue_id": f"{split}_dialogue_{didx}",
                "utterance_id": np.arange(length, dtype=np.int64),
                "speakers": speakers,
                "labels": labels,
                "x_text": np.asarray([[base + pos, 1.0, 0.1] for pos in range(length)], dtype=np.float32),
                "x_audio": np.asarray([[base + pos, 2.0, 0.2] for pos in range(length)], dtype=np.float32),
                "x_visual": np.asarray([[base + pos, 3.0, 0.3] for pos in range(length)], dtype=np.float32),
                "text_len": np.asarray([5 + pos for pos in range(length)], dtype=np.int64),
                "modality_mask": np.ones((length, 3), dtype=np.float32),
                "conflict_label": np.zeros(length, dtype=np.float32),
                "conflict_source": np.zeros(length, dtype=np.int64),
                "severity": np.zeros(length, dtype=np.float32),
                "conflict_type": ["clean"] * length,
            }
        )
    return dialogues


def make_m3_dialogues(np, split, n_dialogues=4, length=5):
    dialogues = {}
    for didx in range(n_dialogues):
        vid = f"{split}_m3_dialogue_{didx}"
        labels = np.asarray([(didx + pos) % 7 for pos in range(length)], dtype=np.int64)
        speaker = np.zeros((length, 9), dtype=np.float32)
        for pos in range(length):
            speaker[pos, (didx + pos) % 2] = 1.0
        base = didx * 100 + (0 if split == "train" else 1000)
        item = {
            "vid": vid,
            "labels": labels,
            "audio": np.asarray([[base + pos, 2.0, 0.2] for pos in range(length)], dtype=np.float32),
            "visual": np.asarray([[base + pos, 3.0, 0.3] for pos in range(length)], dtype=np.float32),
            "speaker": speaker,
            "text_len": np.asarray([5 + pos for pos in range(length)], dtype=np.int64),
        }
        for layer_idx, layer in enumerate(("r1", "r2", "r3", "r4"), start=1):
            item[layer] = np.asarray([[base + pos, float(layer_idx), 0.1] for pos in range(length)], dtype=np.float32)
        dialogues[vid] = item
    return dialogues


DONOR_CONFLICTS = [
    "text_swap",
    "audio_swap",
    "visual_swap",
    "emotion_opposite_swap",
    "context",
    "multi",
    "text_asr_substitution",
    "speaker_context_mismatch",
]


def cast_views(np, cast_data, split, seed):
    dialogues = make_cast_dialogues(np, split)
    augmenter = cast_data.ConflictAugmenter(
        dialogues,
        conflict_types=DONOR_CONFLICTS,
        conflict_prob=1.0,
        severity=0.5,
        seed=seed,
        split=split,
        dataset_name="MELD",
        n_classes=7,
    )
    views = [augmenter.make_conflict_view(dialogue) for dialogue in dialogues]
    return dialogues, views


def m3_views(np, ecp, split, seed):
    dataset = ecp.M3NetConflictDataset.__new__(ecp.M3NetConflictDataset)
    dataset.split = split
    dataset.conflict_types = list(DONOR_CONFLICTS)
    dataset.conflict_prob = 1.0
    dataset.severity = 0.5
    dataset.seed = int(seed)
    dataset.speaker_dim = 9
    dataset.audio_dim = 3
    dataset.dataset_name = "MELD"
    dataset.n_classes = 7
    dataset.context_window = 2
    dataset.dialogues = make_m3_dialogues(np, split)
    dataset.keys = list(dataset.dialogues.keys())
    dataset.records, dataset.pools = dataset.build_candidate_pools()
    views = [dataset.make_view(vid) for vid in dataset.keys]
    return dataset.dialogues, views


def rows_from_views(views, split, pipeline):
    rows = []
    for dialogue in views:
        target_ids = dialogue.get("utterance_id")
        if target_ids is None:
            target_ids = list(range(len(dialogue["labels"])))
        for idx, label in enumerate(dialogue["labels"].tolist()):
            if int(dialogue["conflict_label"][idx]) != 1:
                continue
            trace = dialogue["donor_trace"][idx]
            rows.append(
                {
                    "pipeline": pipeline,
                    "target_dialogue_id": str(dialogue.get("dialogue_id", dialogue.get("vid", ""))),
                    "target_utterance_id": int(target_ids[idx]),
                    "split": split,
                    "intervention_family": str(dialogue["intervention_family"][idx]),
                    "source_modality": str(dialogue["source_modality"][idx]),
                    "severity": float(dialogue["severity"][idx]),
                    "random_seed": int(dialogue["random_seed"][idx]),
                    "target_emotion_label": int(dialogue["target_emotion_label"][idx]),
                    "donor_dialogue_id": str(dialogue["donor_dialogue_id"][idx]),
                    "donor_utterance_id": int(dialogue["donor_utterance_id"][idx]),
                    "donor_split": str(dialogue["donor_split"][idx]),
                    "donor_emotion_label": int(dialogue["donor_emotion_label"][idx]),
                    "same_dialogue": None
                    if int(dialogue["same_dialogue"][idx]) < 0
                    else bool(int(dialogue["same_dialogue"][idx])),
                    "same_speaker": None
                    if int(dialogue["same_speaker"][idx]) < 0
                    else bool(int(dialogue["same_speaker"][idx])),
                    "dialogue_relation": str(dialogue["dialogue_relation"][idx]),
                    "speaker_relation": str(dialogue["speaker_relation"][idx]),
                    "donor_trace": trace,
                }
            )
    return rows


def signature(rows):
    return [
        (
            row["pipeline"],
            row["split"],
            row["target_dialogue_id"],
            row["target_utterance_id"],
            row["intervention_family"],
            row["source_modality"],
            row["donor_dialogue_id"],
            row["donor_utterance_id"],
            row["donor_emotion_label"],
            row["dialogue_relation"],
            row["speaker_relation"],
            json.dumps(row["donor_trace"], sort_keys=True),
        )
        for row in rows
    ]


def validate_rows(rows, allowed_by_split):
    errors = []
    donor_rows = 0
    for idx, row in enumerate(rows):
        required = [
            "target_utterance_id",
            "donor_utterance_id",
            "split",
            "intervention_family",
            "source_modality",
            "severity",
            "random_seed",
            "target_emotion_label",
            "donor_emotion_label",
            "same_dialogue",
            "same_speaker",
        ]
        for key in required:
            if key not in row:
                errors.append(f"row {idx}: missing {key}")
        trace = row.get("donor_trace") or []
        if trace:
            donor_rows += 1
            if row["donor_utterance_id"] < 0:
                errors.append(f"row {idx}: trace exists but primary donor_utterance_id is missing")
            if row["donor_split"] != row["split"]:
                errors.append(f"row {idx}: donor_split={row['donor_split']} differs from split={row['split']}")
            if row["donor_dialogue_id"] not in allowed_by_split[row["split"]]:
                errors.append(f"row {idx}: donor dialogue is outside split-local pool")
            expected_same_dialogue = row["donor_dialogue_id"] == row["target_dialogue_id"]
            if row["same_dialogue"] != expected_same_dialogue:
                errors.append(f"row {idx}: same_dialogue flag does not match IDs")
            if row["dialogue_relation"] not in {"same_dialogue", "cross_dialogue"}:
                errors.append(f"row {idx}: invalid dialogue_relation for donor row")
        else:
            if row["donor_utterance_id"] != -1:
                errors.append(f"row {idx}: no trace but donor_utterance_id is set")
    return errors, donor_rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def render_report(summary):
    status = "PASS" if summary["passed"] else "FAIL"
    lines = [
        "# Donor Logging Validation Report",
        "",
        f"Status: {status}",
        "",
        "## Validation Scope",
        "",
        "- Synthetic split-local dialogues were used to validate donor metadata plumbing without running model inference.",
        "- Both CAST (`cast_data.ConflictAugmenter`) and M3Net/CMERC protocol evaluation (`eval_conflict_protocol.M3NetConflictDataset`) paths were exercised.",
        "- Donor-free perturbations such as dropout/noise are represented with `donor_utterance_id=-1`; donor-based interventions must carry a donor trace.",
        "",
        "## Checks",
        "",
        f"- Required schema fields present: {summary['required_fields_present']}",
        f"- Split-local donor sampling: {summary['split_local']}",
        f"- No train-test donor leakage in generated audit samples: {summary['no_train_test_leakage']}",
        f"- Generated audit samples traceable: {summary['traceable']}",
        f"- Same seed reproduces donor selection: {summary['same_seed_reproducible']}",
        f"- Different seed changes donor selection in this smoke setup: {summary['different_seed_changes_selection']}",
        "",
        "## Counts",
        "",
        f"- Total intervention rows checked: {summary['total_rows']}",
        f"- Donor-traced rows checked: {summary['donor_rows']}",
        f"- Example rows written: {summary['example_rows']}",
        "",
        "## Notes",
        "",
        "- This validation checks metadata traceability and split-local sampling behavior, not model accuracy.",
        "- It does not constitute human validation of semantic conflict or label preservation.",
        "- Full regenerated prediction rows should be written to new third-round output directories if later experiments are run.",
    ]
    if summary["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend([f"- {item}" for item in summary["errors"]])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Validate donor-ID logging metadata without model inference.")
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--example-limit", type=int, default=16)
    args = parser.parse_args()

    np, cast_data, ecp = load_project_modules(args.project_root)

    train_cast_dialogues, train_cast_views = cast_views(np, cast_data, "train", args.seed)
    test_cast_dialogues, test_cast_views = cast_views(np, cast_data, "test", args.seed)
    _, train_m3_views = m3_views(np, ecp, "train", args.seed)
    _, test_m3_views = m3_views(np, ecp, "test", args.seed)

    rows = []
    rows.extend(rows_from_views(train_cast_views, "train", "cast"))
    rows.extend(rows_from_views(test_cast_views, "test", "cast"))
    rows.extend(rows_from_views(train_m3_views, "train", "m3net_eval"))
    rows.extend(rows_from_views(test_m3_views, "test", "m3net_eval"))

    allowed_by_split = {
        "train": {dialogue["dialogue_id"] for dialogue in train_cast_dialogues}
        | {dialogue["vid"] for dialogue in make_m3_dialogues(np, "train").values()},
        "test": {dialogue["dialogue_id"] for dialogue in test_cast_dialogues}
        | {dialogue["vid"] for dialogue in make_m3_dialogues(np, "test").values()},
    }
    errors, donor_rows = validate_rows(rows, allowed_by_split)

    rerun_rows = []
    rerun_rows.extend(rows_from_views(cast_views(np, cast_data, "train", args.seed)[1], "train", "cast"))
    rerun_rows.extend(rows_from_views(cast_views(np, cast_data, "test", args.seed)[1], "test", "cast"))
    rerun_rows.extend(rows_from_views(m3_views(np, ecp, "train", args.seed)[1], "train", "m3net_eval"))
    rerun_rows.extend(rows_from_views(m3_views(np, ecp, "test", args.seed)[1], "test", "m3net_eval"))
    alt_rows = []
    alt_rows.extend(rows_from_views(cast_views(np, cast_data, "train", args.seed + 1)[1], "train", "cast"))
    alt_rows.extend(rows_from_views(cast_views(np, cast_data, "test", args.seed + 1)[1], "test", "cast"))
    alt_rows.extend(rows_from_views(m3_views(np, ecp, "train", args.seed + 1)[1], "train", "m3net_eval"))
    alt_rows.extend(rows_from_views(m3_views(np, ecp, "test", args.seed + 1)[1], "test", "m3net_eval"))

    required_fields_present = not any("missing" in err for err in errors)
    split_local = not any("donor_split" in err or "outside split-local" in err for err in errors)
    no_train_test_leakage = split_local
    traceable = donor_rows > 0 and not any("trace exists" in err or "no trace" in err for err in errors)
    same_seed_reproducible = signature(rows) == signature(rerun_rows)
    different_seed_changes_selection = signature(rows) != signature(alt_rows)

    summary = {
        "passed": bool(
            required_fields_present
            and split_local
            and no_train_test_leakage
            and traceable
            and same_seed_reproducible
            and donor_rows > 0
        ),
        "required_fields_present": required_fields_present,
        "split_local": split_local,
        "no_train_test_leakage": no_train_test_leakage,
        "traceable": traceable,
        "same_seed_reproducible": same_seed_reproducible,
        "different_seed_changes_selection": different_seed_changes_selection,
        "total_rows": len(rows),
        "donor_rows": donor_rows,
        "example_rows": min(args.example_limit, len(rows)),
        "errors": errors,
    }

    output_dir = Path(args.output_dir).resolve()
    write_jsonl(output_dir / "donor_logging_minimal_example.jsonl", rows[: args.example_limit])
    write_json(output_dir / "donor_logging_validation_summary.json", summary)
    (output_dir / "donor_logging_validation_report.md").write_text(render_report(summary), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
