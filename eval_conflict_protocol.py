import argparse
import importlib
import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from cast_data import (
    DEFAULT_MULTIMEDIA_FAILURES,
    DEFAULT_SEEN_CONFLICTS,
    DEFAULT_UNSEEN_CONFLICTS,
    ID_TO_SOURCE,
    SOURCE_TO_ID,
    parse_conflict_types,
)
from cast_metrics import (
    _safe_float,
    classification_metrics,
    paired_conflict_sensitivity,
    selective_prediction_metrics,
    write_json,
    write_jsonl,
)


TEXT_LAYERS = ("r1", "r2", "r3", "r4")
MODALITIES = ("text", "audio", "visual")
MODEL_MODULES = ("model", "model_cm", "model_GCN", "model_hyper", "HypergraphConv", "high_fre_conv")


def stable_hash(value):
    total = 2166136261
    for byte in str(value).encode("utf-8", errors="ignore"):
        total ^= byte
        total = (total * 16777619) % (2**32)
    return total


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def resolve_path(path):
    path = Path(path)
    if path.exists():
        return path
    root_path = Path(__file__).resolve().parent / path
    if root_path.exists():
        return root_path
    return path


def align_rows(array, length, dim):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    out = np.zeros((length, dim), dtype=np.float32)
    rows = min(length, array.shape[0])
    cols = min(dim, array.shape[-1]) if array.ndim > 1 else 0
    if rows and cols:
        out[:rows, :cols] = array[:rows, :cols]
    return out


def safe_sequence(value, length, default=""):
    if isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [default] * length
    if len(values) < length:
        values.extend([default] * (length - len(values)))
    return values[:length]


def token_count(text):
    return len(str(text).replace("\t", " ").split())


def _load_manifest(path):
    if not path:
        return {}
    manifest = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            dialogue_id = str(row.get("dialogue_id", ""))
            if not dialogue_id:
                raise ValueError(f"Manifest row {line_no} is missing dialogue_id")
            manifest.setdefault(dialogue_id, []).append(row)
    return manifest


def manifest_rows_from_predictions(rows):
    manifest_rows = []
    for row in rows:
        if int(row.get("conflict_label", 0)) <= 0:
            continue
        trace = row.get("donor_trace", [])
        if isinstance(trace, str):
            try:
                trace = json.loads(trace) if trace else []
            except json.JSONDecodeError:
                trace = []
        manifest_rows.append(
            {
                "dialogue_id": str(row.get("dialogue_id", "")),
                "utterance_id": int(row.get("utterance_id", -1)),
                "held_out_family": str(row.get("conflict_type", "")),
                "conflict_type": str(row.get("conflict_type", "")),
                "source_gold_id": int(row.get("source_gold_id", 0)),
                "source_gold": str(row.get("source_gold", "none")),
                "source_modality": str(row.get("source_modality", row.get("source_gold", "none"))),
                "severity": float(row.get("severity", 0.0)),
                "random_seed": int(row.get("random_seed", -1)),
                "target_emotion_label": int(row.get("target_emotion_label", row.get("label", -1))),
                "donor_dialogue_id": str(row.get("donor_dialogue_id", "")),
                "donor_utterance_id": int(row.get("donor_utterance_id", -1)),
                "donor_split": str(row.get("donor_split", "")),
                "donor_emotion_label": int(row.get("donor_emotion_label", -1)),
                "donor_trace": trace,
            }
        )
    return manifest_rows


class M3NetConflictDataset(Dataset):
    def __init__(
        self,
        feature_pickle,
        roberta_pickle,
        split="test",
        conflict_types=None,
        conflict_prob=0.0,
        severity=0.5,
        seed=2026,
        speaker_dim=9,
        audio_dim=300,
        dataset_name="MELD",
        context_window=2,
        manifest_path=None,
    ):
        self.feature_pickle = resolve_path(feature_pickle)
        self.roberta_pickle = resolve_path(roberta_pickle)
        self.split = split
        self.conflict_types = parse_conflict_types(conflict_types)
        self.conflict_prob = float(conflict_prob)
        self.severity = float(severity)
        self.seed = int(seed)
        self.speaker_dim = int(speaker_dim)
        self.audio_dim = int(audio_dim)
        self.dataset_name = str(dataset_name or "MELD")
        self.n_classes = 6 if self.dataset_name.upper() == "IEMOCAP" else 7
        self.context_window = int(context_window)
        self.manifest_path = manifest_path

        feature_blob = load_pickle(self.feature_pickle)
        (
            _video_ids,
            video_speakers,
            video_labels,
            _video_text,
            video_audio,
            video_visual,
            video_sentence,
            train_vids,
            test_vids,
            *_rest,
        ) = feature_blob

        roberta_blob = load_pickle(self.roberta_pickle)
        if self.dataset_name.upper() == "IEMOCAP" or len(roberta_blob) == 10:
            roberta1, roberta2, roberta3, roberta4 = roberta_blob[2], roberta_blob[3], roberta_blob[4], roberta_blob[5]
            roberta_train_ids = roberta_blob[7] if len(roberta_blob) > 7 else train_vids
            roberta_test_ids = roberta_blob[8] if len(roberta_blob) > 8 else test_vids
            roberta_valid_ids = roberta_blob[9] if len(roberta_blob) > 9 else []
        else:
            (
                _,
                _,
                _,
                roberta1,
                roberta2,
                roberta3,
                roberta4,
                _,
                roberta_train_ids,
                roberta_test_ids,
                roberta_valid_ids,
            ) = roberta_blob

        train_vids = list(train_vids)
        test_vids = list(test_vids)
        valid_vids = [vid for vid in list(roberta_valid_ids) if vid in video_labels]
        if split == "train":
            keys = train_vids
        elif split in ("dev", "valid", "validation"):
            keys = valid_vids or train_vids[: max(1, int(0.1 * len(train_vids)))]
        elif split == "test":
            keys = test_vids
        elif split == "all":
            keys = list(dict.fromkeys(train_vids + valid_vids + test_vids))
        else:
            raise ValueError(f"Unsupported split: {split}")
        self.keys = [vid for vid in keys if vid in video_labels and vid in roberta1]

        self.dialogues = {}
        for vid in self.keys:
            labels = np.asarray(video_labels[vid], dtype=np.int64)
            length = len(labels)
            sentences = safe_sequence(video_sentence.get(vid, []), length)
            self.dialogues[vid] = {
                "vid": vid,
                "labels": labels,
                "r1": align_rows(roberta1[vid], length, 1024),
                "r2": align_rows(roberta2[vid], length, 1024),
                "r3": align_rows(roberta3[vid], length, 1024),
                "r4": align_rows(roberta4[vid], length, 1024),
                "audio": align_rows(video_audio[vid], length, self.audio_dim),
                "visual": align_rows(video_visual[vid], length, 342),
                "speaker": self.speaker_features(video_speakers[vid], length),
                "text_len": np.asarray([token_count(text) for text in sentences], dtype=np.int64),
            }
        self.records, self.pools = self.build_candidate_pools()
        self.record_by_key = {
            (str(record["dialogue_id"]), int(record["utterance_id"])): record for record in self.records
        }
        self.manifest = _load_manifest(manifest_path)

    def speaker_features(self, speakers, length):
        speakers = np.asarray(speakers)
        if speakers.ndim == 1 and speakers.dtype.kind in {"U", "S", "O"}:
            out = np.zeros((length, self.speaker_dim), dtype=np.float32)
            for idx, speaker in enumerate(speakers[:length].tolist()):
                sid = 0 if str(speaker).upper().startswith("M") else 1
                sid = min(sid, self.speaker_dim - 1)
                out[idx, sid] = 1.0
            return out
        return align_rows(speakers, length, self.speaker_dim)

    def __len__(self):
        return len(self.keys)

    def copy_dialogue(self, vid):
        source = self.dialogues[vid]
        copied = {}
        for key, value in source.items():
            if isinstance(value, np.ndarray):
                copied[key] = value.copy()
            else:
                copied[key] = value
        length = len(copied["labels"])
        copied["conflict_label"] = np.zeros(length, dtype=np.float32)
        copied["conflict_source"] = np.zeros(length, dtype=np.int64)
        copied["severity"] = np.zeros(length, dtype=np.float32)
        copied["conflict_type"] = ["clean"] * length
        self.init_donor_metadata(copied)
        return copied

    def build_candidate_pools(self):
        records = []
        pools = {}
        for didx, vid in enumerate(self.keys):
            dialogue = self.dialogues[vid]
            labels = dialogue["labels"]
            for pos, label in enumerate(labels.tolist()):
                bucket = int(dialogue["text_len"][pos] // 5)
                record = {
                    "dialogue_index": didx,
                    "vid": vid,
                    "dialogue_id": str(vid),
                    "utterance_id": int(pos),
                    "speaker_id": int(np.asarray(dialogue["speaker"][pos]).argmax())
                    if np.asarray(dialogue["speaker"][pos]).ndim > 0
                    else int(dialogue["speaker"][pos]),
                    "split": self.split,
                    "pos": pos,
                    "label": int(label),
                    "bucket": bucket,
                    "score_text": float(np.linalg.norm(dialogue["r4"][pos])),
                    "score_audio": float(np.linalg.norm(dialogue["audio"][pos])),
                    "score_visual": float(np.linalg.norm(dialogue["visual"][pos])),
                }
                for layer in TEXT_LAYERS:
                    record[layer] = dialogue[layer][pos].copy()
                record["audio"] = dialogue["audio"][pos].copy()
                record["visual"] = dialogue["visual"][pos].copy()
                records.append(record)
                pools.setdefault(int(label), {}).setdefault(bucket, []).append(record)
        return records, pools

    def init_donor_metadata(self, dialogue):
        length = len(dialogue["labels"])
        dialogue["split"] = [self.split] * length
        dialogue["intervention_family"] = ["clean"] * length
        dialogue["source_modality"] = ["none"] * length
        dialogue["random_seed"] = np.full(length, self.seed, dtype=np.int64)
        dialogue["target_emotion_label"] = np.asarray(dialogue["labels"], dtype=np.int64).copy()
        dialogue["donor_dialogue_id"] = [""] * length
        dialogue["donor_utterance_id"] = np.full(length, -1, dtype=np.int64)
        dialogue["donor_split"] = [""] * length
        dialogue["donor_emotion_label"] = np.full(length, -1, dtype=np.int64)
        dialogue["same_dialogue"] = np.full(length, -1, dtype=np.int64)
        dialogue["same_speaker"] = np.full(length, -1, dtype=np.int64)
        dialogue["dialogue_relation"] = ["no_donor"] * length
        dialogue["speaker_relation"] = ["no_donor"] * length
        dialogue["donor_trace"] = [[] for _ in range(length)]

    def speaker_id_at(self, dialogue, index):
        speaker = np.asarray(dialogue["speaker"][index])
        if speaker.ndim > 0:
            return int(speaker.argmax())
        return int(speaker)

    def trace_from_candidate(self, dialogue, index, candidate, modality, target_index=None):
        relation_index = index if target_index is None else int(target_index)
        target_dialogue_id = str(dialogue.get("vid", ""))
        target_speaker = self.speaker_id_at(dialogue, relation_index)
        donor_dialogue_id = str(candidate.get("dialogue_id", candidate.get("vid", "")))
        donor_speaker = int(candidate.get("speaker_id", -1))
        same_dialogue = donor_dialogue_id == target_dialogue_id
        same_speaker = donor_speaker >= 0 and target_speaker >= 0 and donor_speaker == target_speaker
        return {
            "target_dialogue_id": target_dialogue_id,
            "target_utterance_id": int(relation_index),
            "target_emotion_label": int(dialogue["labels"][relation_index]),
            "applied_dialogue_id": target_dialogue_id,
            "applied_utterance_id": int(index),
            "applied_emotion_label": int(dialogue["labels"][index]),
            "donor_dialogue_id": donor_dialogue_id,
            "donor_utterance_id": int(candidate.get("utterance_id", candidate.get("pos", -1))),
            "donor_split": str(candidate.get("split", self.split)),
            "donor_emotion_label": int(candidate.get("label", -1)),
            "source_modality": str(modality),
            "random_seed": self.seed,
            "same_dialogue": bool(same_dialogue),
            "same_speaker": bool(same_speaker),
            "dialogue_relation": "same_dialogue" if same_dialogue else "cross_dialogue",
            "speaker_relation": "same_speaker" if same_speaker else "cross_speaker",
        }

    def trace_from_dialogue_position(self, dialogue, donor_index, modality, target_index=None):
        relation_index = donor_index if target_index is None else int(target_index)
        candidate = {
            "dialogue_id": str(dialogue.get("vid", "")),
            "utterance_id": int(donor_index),
            "speaker_id": self.speaker_id_at(dialogue, donor_index),
            "split": self.split,
            "label": int(dialogue["labels"][donor_index]),
        }
        return self.trace_from_candidate(dialogue, donor_index, candidate, modality, target_index=relation_index)

    def record_donor(self, dialogue, index, trace):
        if trace is None:
            return None
        dialogue["donor_trace"][index].append(trace)
        if int(dialogue["donor_utterance_id"][index]) >= 0:
            return trace
        dialogue["donor_dialogue_id"][index] = str(trace["donor_dialogue_id"])
        dialogue["donor_utterance_id"][index] = int(trace["donor_utterance_id"])
        dialogue["donor_split"][index] = str(trace["donor_split"])
        dialogue["donor_emotion_label"][index] = int(trace["donor_emotion_label"])
        dialogue["same_dialogue"][index] = 1 if trace["same_dialogue"] else 0
        dialogue["same_speaker"][index] = 1 if trace["same_speaker"] else 0
        dialogue["dialogue_relation"][index] = str(trace["dialogue_relation"])
        dialogue["speaker_relation"][index] = str(trace["speaker_relation"])
        return trace

    def index_from_utterance(self, dialogue, utterance_id):
        utterance_id = int(utterance_id)
        length = len(dialogue["labels"])
        if 0 <= utterance_id < length:
            return utterance_id
        raise KeyError(f"Utterance {utterance_id} not found in dialogue {dialogue.get('vid', '')}")

    def apply_candidate_feature(self, dialogue, index, modality, candidate):
        modality = str(modality)
        if modality == "text":
            for layer in TEXT_LAYERS:
                dialogue[layer][index] = np.asarray(candidate[layer], dtype=np.float32)
        elif modality in {"audio", "visual"}:
            dialogue[modality][index] = np.asarray(candidate[modality], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported manifest modality: {modality}")

    def manifest_candidate(self, trace):
        donor_dialogue_id = str(trace.get("donor_dialogue_id", ""))
        donor_utterance_id = int(trace.get("donor_utterance_id", -1))
        key = (donor_dialogue_id, donor_utterance_id)
        if key not in self.record_by_key:
            raise KeyError(f"Manifest donor not found: dialogue={donor_dialogue_id} utterance={donor_utterance_id}")
        return self.record_by_key[key]

    def normalize_manifest_trace(self, dialogue, target_index, applied_index, candidate, modality, trace):
        target_dialogue_id = str(dialogue.get("vid", ""))
        donor_dialogue_id = str(candidate.get("dialogue_id", candidate.get("vid", "")))
        target_speaker = self.speaker_id_at(dialogue, target_index)
        donor_speaker = int(candidate.get("speaker_id", -1))
        same_dialogue = donor_dialogue_id == target_dialogue_id
        same_speaker = donor_speaker >= 0 and target_speaker >= 0 and donor_speaker == target_speaker
        normalized = dict(trace)
        normalized.update(
            {
                "target_dialogue_id": target_dialogue_id,
                "target_utterance_id": int(target_index),
                "target_emotion_label": int(dialogue["labels"][target_index]),
                "applied_dialogue_id": target_dialogue_id,
                "applied_utterance_id": int(applied_index),
                "applied_emotion_label": int(dialogue["labels"][applied_index]),
                "donor_dialogue_id": donor_dialogue_id,
                "donor_utterance_id": int(candidate.get("utterance_id", candidate.get("pos", -1))),
                "donor_split": str(candidate.get("split", self.split)),
                "donor_emotion_label": int(candidate.get("label", -1)),
                "source_modality": str(modality),
                "random_seed": int(trace.get("random_seed", self.seed)),
                "same_dialogue": bool(same_dialogue),
                "same_speaker": bool(same_speaker),
                "dialogue_relation": "same_dialogue" if same_dialogue else "cross_dialogue",
                "speaker_relation": "same_speaker" if same_speaker else "cross_speaker",
            }
        )
        return normalized

    def apply_manifest_trace(self, dialogue, row, trace, target_index):
        modality = str(trace.get("source_modality") or row.get("source_modality") or "")
        if modality not in MODALITIES:
            return False
        candidate = self.manifest_candidate(trace)
        applied_utterance = trace.get("applied_utterance_id", row.get("utterance_id", target_index))
        applied_index = self.index_from_utterance(dialogue, applied_utterance)
        self.apply_candidate_feature(dialogue, applied_index, modality, candidate)
        normalized = self.normalize_manifest_trace(dialogue, target_index, applied_index, candidate, modality, trace)
        self.record_donor(dialogue, target_index, normalized)
        return True

    def apply_manifest_row(self, dialogue, row):
        target_index = self.index_from_utterance(dialogue, row.get("utterance_id", -1))
        traces = row.get("donor_trace", [])
        if isinstance(traces, str):
            try:
                traces = json.loads(traces) if traces else []
            except json.JSONDecodeError:
                traces = []
        applied_any = False
        for trace in traces:
            if isinstance(trace, dict):
                applied_any = self.apply_manifest_trace(dialogue, row, trace, target_index) or applied_any
        if not applied_any:
            modality = str(row.get("source_modality") or row.get("source_gold") or "")
            if modality in MODALITIES and row.get("donor_dialogue_id"):
                trace = {
                    "donor_dialogue_id": str(row.get("donor_dialogue_id", "")),
                    "donor_utterance_id": int(row.get("donor_utterance_id", -1)),
                    "donor_split": str(row.get("donor_split", self.split)),
                    "donor_emotion_label": int(row.get("donor_emotion_label", -1)),
                    "source_modality": modality,
                    "random_seed": int(row.get("random_seed", self.seed)),
                    "applied_utterance_id": int(row.get("utterance_id", target_index)),
                }
                applied_any = self.apply_manifest_trace(dialogue, row, trace, target_index)
        conflict_type = str(row.get("conflict_type") or row.get("held_out_family") or "manifest")
        source = str(row.get("source_gold") or "")
        if conflict_type == "context":
            source = "context"
        elif conflict_type == "multi":
            source = "multi"
        elif source not in SOURCE_TO_ID:
            source = str(row.get("source_modality") or "")
        if source not in SOURCE_TO_ID:
            source = ID_TO_SOURCE.get(int(row.get("source_gold_id", 0)), "none")
        if source not in SOURCE_TO_ID or source == "none":
            raise ValueError(f"Manifest row has no usable source for {dialogue.get('vid', '')}:{target_index}")
        self.mark(
            dialogue,
            target_index,
            source,
            conflict_type,
            severity=float(row.get("severity", self.severity)),
            source_modality=str(row.get("source_modality") or source),
        )
        dialogue["random_seed"][target_index] = int(row.get("random_seed", self.seed))
        dialogue["target_emotion_label"][target_index] = int(
            row.get("target_emotion_label", dialogue["labels"][target_index])
        )

    def opposite_labels(self, label):
        if self.dataset_name.upper() == "IEMOCAP":
            # IEMOCAP labels: hap, sad, neu, ang, exc, fru.
            mapping = {
                0: [1, 3, 5],
                1: [0, 4],
                2: [3, 5, 1],
                3: [0, 4],
                4: [1, 3, 5],
                5: [0, 4, 2],
            }
        else:
            mapping = {
                0: [3, 4],
                1: [3, 4],
                2: [3, 4],
                3: [5, 0, 1],
                4: [0, 5, 2],
                5: [3, 6],
                6: [5, 4],
            }
        return mapping.get(int(label), [x for x in range(self.n_classes) if x != int(label)])

    def sample_candidate(self, label, text_len, target, modality, rng):
        label = int(label)
        bucket = int(text_len // 5)
        if target == "same_emotion":
            labels = [label] if label in self.pools else list(self.pools.keys())
        elif target == "opposite_emotion":
            labels = [x for x in self.opposite_labels(label) if x in self.pools]
            if not labels:
                labels = [x for x in self.pools.keys() if x != label]
        else:
            labels = [x for x in self.pools.keys() if x != label]
            if not labels:
                labels = list(self.pools.keys())

        candidates = []
        for candidate_label in labels:
            label_pool = self.pools.get(candidate_label, {})
            for candidate_bucket in sorted(label_pool, key=lambda item: abs(item - bucket)):
                candidates.extend(label_pool[candidate_bucket])
                if len(candidates) >= 32:
                    break
        if not candidates:
            candidates = self.records
        if target == "high_confidence":
            return max(candidates, key=lambda item: item.get("score_" + modality, 0.0))
        return candidates[int(rng.randint(0, len(candidates)))]

    def mark(self, dialogue, index, source, conflict_type, severity=None, source_modality=None):
        dialogue["conflict_label"][index] = 1.0
        dialogue["conflict_source"][index] = SOURCE_TO_ID[source]
        dialogue["severity"][index] = self.severity if severity is None else float(severity)
        dialogue["conflict_type"][index] = conflict_type
        dialogue["intervention_family"][index] = str(conflict_type)
        dialogue["source_modality"][index] = str(source_modality or source)
        dialogue["split"][index] = self.split
        dialogue["random_seed"][index] = self.seed
        dialogue["target_emotion_label"][index] = int(dialogue["labels"][index])

    def replace_modality(
        self,
        dialogue,
        index,
        modality,
        rng,
        target="different_emotion",
        mark=True,
        conflict_type=None,
        trace_index=None,
    ):
        candidate = self.sample_candidate(
            dialogue["labels"][index],
            dialogue["text_len"][index],
            target=target,
            modality=modality,
            rng=rng,
        )
        if modality == "text":
            for layer in TEXT_LAYERS:
                dialogue[layer][index] = np.asarray(candidate[layer], dtype=np.float32)
        else:
            dialogue[modality][index] = np.asarray(candidate[modality], dtype=np.float32)
        trace_target = index if trace_index is None else int(trace_index)
        trace = self.trace_from_candidate(dialogue, index, candidate, modality, target_index=trace_target)
        self.record_donor(dialogue, trace_target, trace)
        if mark:
            self.mark(dialogue, index, modality, conflict_type or f"{modality}_swap", source_modality=modality)
        return trace

    def drop_modality(self, dialogue, index, modality, conflict_type):
        if modality == "text":
            for layer in TEXT_LAYERS:
                dialogue[layer][index] = 0.0
        else:
            dialogue[modality][index] = 0.0
        self.mark(dialogue, index, modality, conflict_type)

    def noise_modality(self, dialogue, index, modality, rng, conflict_type):
        if modality == "text":
            for layer in TEXT_LAYERS:
                vector = dialogue[layer][index]
                scale = max(float(np.std(vector)), 1e-3) * self.severity
                dialogue[layer][index] = vector + rng.normal(0.0, scale, size=vector.shape).astype(np.float32)
        else:
            vector = dialogue[modality][index]
            scale = max(float(np.std(vector)), 1e-3) * self.severity
            dialogue[modality][index] = vector + rng.normal(0.0, scale, size=vector.shape).astype(np.float32)
        self.mark(dialogue, index, modality, conflict_type)

    def feature_block_mask(self, vector, rng, fraction):
        vector = np.asarray(vector, dtype=np.float32).copy()
        if vector.size == 0:
            return vector
        width = int(np.clip(round(vector.size * float(fraction)), 1, vector.size))
        start = int(rng.randint(0, max(vector.size - width + 1, 1)))
        vector[start : start + width] = 0.0
        return vector

    def snr_noise_modality(self, dialogue, index, modality, rng, snr_db, conflict_type):
        vector = dialogue[modality][index]
        signal_power = max(float(np.mean(np.square(vector))), 1e-8)
        noise_power = signal_power / max(10.0 ** (float(snr_db) / 10.0), 1e-8)
        noise = rng.normal(0.0, math.sqrt(noise_power), size=vector.shape).astype(np.float32)
        dialogue[modality][index] = vector + noise
        self.mark(dialogue, index, modality, conflict_type, severity=snr_db)

    def audio_truncation(self, dialogue, index, rng):
        keep = max(0.1, 1.0 - self.severity)
        fraction = min(max(self.severity, 0.1), 0.9)
        dialogue["audio"][index] = self.feature_block_mask(dialogue["audio"][index] * keep, rng, fraction)
        self.mark(dialogue, index, "audio", "audio_truncation")

    def visual_occlusion(self, dialogue, index, rng):
        fraction = min(max(self.severity, 0.1), 0.9)
        dialogue["visual"][index] = self.feature_block_mask(dialogue["visual"][index], rng, fraction)
        self.mark(dialogue, index, "visual", "visual_face_occlusion")

    def neighbor_index(self, length, index, rng):
        offsets = [-2, -1, 1, 2]
        valid = [index + offset for offset in offsets if 0 <= index + offset < length]
        if not valid:
            return None
        return int(valid[int(rng.randint(0, len(valid)))])

    def face_track_failure(self, dialogue, index, rng):
        neighbor = self.neighbor_index(len(dialogue["labels"]), index, rng)
        if neighbor is None:
            dialogue["visual"][index] = 0.0
        else:
            dialogue["visual"][index] = dialogue["visual"][neighbor]
            self.record_donor(dialogue, index, self.trace_from_dialogue_position(dialogue, neighbor, "visual", index))
        self.mark(dialogue, index, "visual", "visual_track_failure")

    def text_asr_dropout(self, dialogue, index, rng):
        fraction = min(max(self.severity, 0.1), 0.9)
        keep = 1.0 - fraction
        for layer in TEXT_LAYERS:
            dialogue[layer][index] = self.feature_block_mask(dialogue[layer][index] * keep, rng, fraction)
        self.mark(dialogue, index, "text", "text_asr_dropout")

    def text_asr_substitution(self, dialogue, index, rng):
        candidate = self.sample_candidate(
            dialogue["labels"][index],
            dialogue["text_len"][index],
            target="same_emotion",
            modality="text",
            rng=rng,
        )
        mix = min(max(self.severity, 0.1), 0.9)
        for layer in TEXT_LAYERS:
            vector = (1.0 - mix) * dialogue[layer][index] + mix * np.asarray(candidate[layer], dtype=np.float32)
            scale = max(float(np.std(vector)), 1e-3) * 0.25 * mix
            dialogue[layer][index] = vector + rng.normal(0.0, scale, size=vector.shape).astype(np.float32)
        self.record_donor(dialogue, index, self.trace_from_candidate(dialogue, index, candidate, "text"))
        self.mark(dialogue, index, "text", "text_asr_substitution")

    def av_temporal_shift(self, dialogue, index, rng):
        neighbor = self.neighbor_index(len(dialogue["labels"]), index, rng)
        if neighbor is None:
            self.drop_modality(dialogue, index, "audio", "av_temporal_shift")
            dialogue["conflict_source"][index] = SOURCE_TO_ID["multi"]
            return
        if rng.rand() < 0.5:
            dialogue["audio"][index] = dialogue["audio"][neighbor]
            modality = "audio"
        else:
            dialogue["visual"][index] = dialogue["visual"][neighbor]
            modality = "visual"
        self.record_donor(dialogue, index, self.trace_from_dialogue_position(dialogue, neighbor, modality, index))
        self.mark(dialogue, index, "multi", "av_temporal_shift")

    def speaker_context_mismatch(self, dialogue, index, rng):
        neighbor = self.neighbor_index(len(dialogue["labels"]), index, rng)
        if neighbor is not None:
            dialogue["speaker"][index] = dialogue["speaker"][neighbor]
        self.replace_modality(dialogue, index, "text", rng, target="same_emotion", mark=False)
        self.mark(dialogue, index, "context", "speaker_context_mismatch")

    def context_conflict(self, dialogue, index, rng):
        length = len(dialogue["labels"])
        start = max(0, index - self.context_window)
        end = min(length, index + self.context_window + 1)
        positions = [pos for pos in range(start, end) if pos != index]
        if not positions:
            self.replace_modality(dialogue, index, "text", rng, mark=False, trace_index=index)
        for pos in positions:
            modality = str(rng.choice(MODALITIES))
            self.replace_modality(dialogue, pos, modality, rng, mark=False, trace_index=index)
        self.mark(dialogue, index, "context", "context")

    def corrupt_one(self, dialogue, index, conflict_type, rng):
        if conflict_type == "text_swap":
            self.replace_modality(dialogue, index, "text", rng, conflict_type=conflict_type)
        elif conflict_type == "audio_swap":
            self.replace_modality(dialogue, index, "audio", rng, conflict_type=conflict_type)
        elif conflict_type == "visual_swap":
            self.replace_modality(dialogue, index, "visual", rng, conflict_type=conflict_type)
        elif conflict_type == "dropout":
            self.drop_modality(dialogue, index, str(rng.choice(MODALITIES)), conflict_type)
        elif conflict_type == "noise":
            self.noise_modality(dialogue, index, str(rng.choice(MODALITIES)), rng, conflict_type)
        elif conflict_type == "audio_snr_20db":
            self.snr_noise_modality(dialogue, index, "audio", rng, 20.0, conflict_type)
        elif conflict_type == "audio_snr_10db":
            self.snr_noise_modality(dialogue, index, "audio", rng, 10.0, conflict_type)
        elif conflict_type == "audio_truncation":
            self.audio_truncation(dialogue, index, rng)
        elif conflict_type == "visual_face_occlusion":
            self.visual_occlusion(dialogue, index, rng)
        elif conflict_type == "visual_face_missing":
            self.drop_modality(dialogue, index, "visual", conflict_type)
        elif conflict_type == "visual_track_failure":
            self.face_track_failure(dialogue, index, rng)
        elif conflict_type == "text_asr_dropout":
            self.text_asr_dropout(dialogue, index, rng)
        elif conflict_type == "text_asr_substitution":
            self.text_asr_substitution(dialogue, index, rng)
        elif conflict_type == "transcript_mismatch":
            self.replace_modality(dialogue, index, "text", rng, conflict_type=conflict_type)
        elif conflict_type == "av_temporal_shift":
            self.av_temporal_shift(dialogue, index, rng)
        elif conflict_type == "speaker_context_mismatch":
            self.speaker_context_mismatch(dialogue, index, rng)
        elif conflict_type == "emotion_opposite_swap":
            self.replace_modality(
                dialogue,
                index,
                str(rng.choice(MODALITIES)),
                rng,
                target="opposite_emotion",
                conflict_type=conflict_type,
            )
        elif conflict_type == "high_confidence_swap":
            self.replace_modality(
                dialogue,
                index,
                str(rng.choice(MODALITIES)),
                rng,
                target="high_confidence",
                conflict_type=conflict_type,
            )
        elif conflict_type == "context":
            self.context_conflict(dialogue, index, rng)
        elif conflict_type == "multi":
            for modality in rng.choice(MODALITIES, size=2, replace=False):
                self.replace_modality(dialogue, index, str(modality), rng, mark=False)
            self.mark(dialogue, index, "multi", "multi")
        else:
            self.replace_modality(dialogue, index, str(rng.choice(MODALITIES)), rng, conflict_type=conflict_type)

    def make_view(self, vid):
        dialogue = self.copy_dialogue(vid)
        if self.manifest:
            for row in self.manifest.get(str(vid), []):
                self.apply_manifest_row(dialogue, row)
            return dialogue
        if not self.conflict_types or self.conflict_prob <= 0.0:
            return dialogue
        seed = stable_hash(f"{self.seed}:{self.split}:{vid}:{','.join(self.conflict_types)}")
        rng = np.random.RandomState(seed)
        for index in range(len(dialogue["labels"])):
            if rng.rand() <= self.conflict_prob:
                conflict_type = self.conflict_types[int(rng.randint(0, len(self.conflict_types)))]
                self.corrupt_one(dialogue, index, conflict_type, rng)
        return dialogue

    def __getitem__(self, index):
        vid = self.keys[index]
        dialogue = self.make_view(vid)
        length = len(dialogue["labels"])
        item = {
            "vid": vid,
            "umask": torch.ones(length, dtype=torch.float32),
            "labels": torch.as_tensor(dialogue["labels"], dtype=torch.long),
            "utterance_id": torch.arange(length, dtype=torch.long),
            "conflict_label": torch.as_tensor(dialogue["conflict_label"], dtype=torch.float32),
            "conflict_source": torch.as_tensor(dialogue["conflict_source"], dtype=torch.long),
            "severity": torch.as_tensor(dialogue["severity"], dtype=torch.float32),
            "conflict_type": list(dialogue["conflict_type"]),
            "split": list(dialogue["split"]),
            "intervention_family": list(dialogue["intervention_family"]),
            "source_modality": list(dialogue["source_modality"]),
            "random_seed": torch.as_tensor(dialogue["random_seed"], dtype=torch.long),
            "target_emotion_label": torch.as_tensor(dialogue["target_emotion_label"], dtype=torch.long),
            "donor_dialogue_id": list(dialogue["donor_dialogue_id"]),
            "donor_utterance_id": torch.as_tensor(dialogue["donor_utterance_id"], dtype=torch.long),
            "donor_split": list(dialogue["donor_split"]),
            "donor_emotion_label": torch.as_tensor(dialogue["donor_emotion_label"], dtype=torch.long),
            "same_dialogue": torch.as_tensor(dialogue["same_dialogue"], dtype=torch.long),
            "same_speaker": torch.as_tensor(dialogue["same_speaker"], dtype=torch.long),
            "dialogue_relation": list(dialogue["dialogue_relation"]),
            "speaker_relation": list(dialogue["speaker_relation"]),
            "donor_trace": [json.dumps(value, ensure_ascii=False, sort_keys=True) for value in dialogue["donor_trace"]],
        }
        for layer in TEXT_LAYERS:
            item[layer] = torch.as_tensor(dialogue[layer], dtype=torch.float32)
        item["visual"] = torch.as_tensor(dialogue["visual"], dtype=torch.float32)
        item["audio"] = torch.as_tensor(dialogue["audio"], dtype=torch.float32)
        item["speaker"] = torch.as_tensor(dialogue["speaker"], dtype=torch.float32)
        return item


def collate_m3net(batch):
    result = {}
    for key in list(TEXT_LAYERS) + ["visual", "audio", "speaker"]:
        result[key] = pad_sequence([item[key] for item in batch], batch_first=False)
    for key, padding_value, dtype in [
        ("umask", 0.0, torch.float32),
        ("labels", 0, torch.long),
        ("utterance_id", -1, torch.long),
        ("conflict_label", 0.0, torch.float32),
        ("conflict_source", 0, torch.long),
        ("severity", 0.0, torch.float32),
        ("random_seed", -1, torch.long),
        ("target_emotion_label", -1, torch.long),
        ("donor_utterance_id", -1, torch.long),
        ("donor_emotion_label", -1, torch.long),
        ("same_dialogue", -1, torch.long),
        ("same_speaker", -1, torch.long),
    ]:
        values = [item[key].to(dtype=dtype) for item in batch]
        result[key] = pad_sequence(values, batch_first=True, padding_value=padding_value)
    max_len = result["labels"].shape[1]
    result["vid"] = [item["vid"] for item in batch]
    result["conflict_type"] = [
        (item["conflict_type"] + ["pad"] * (max_len - len(item["conflict_type"])))[:max_len] for item in batch
    ]
    for key, default in [
        ("split", "pad"),
        ("intervention_family", "pad"),
        ("source_modality", "none"),
        ("donor_dialogue_id", ""),
        ("donor_split", ""),
        ("dialogue_relation", "no_donor"),
        ("speaker_relation", "no_donor"),
        ("donor_trace", "[]"),
    ]:
        result[key] = [(item[key] + [default] * (max_len - len(item[key])))[:max_len] for item in batch]
    return result


def make_loader(args, split, conflict_types=None, conflict_prob=0.0, manifest_path=None):
    dataset_name = args.Dataset or "MELD"
    speaker_dim = 2 if str(dataset_name).upper() == "IEMOCAP" else 9
    audio_dim = 1582 if str(dataset_name).upper() == "IEMOCAP" else 300
    dataset = M3NetConflictDataset(
        args.feature_pickle,
        args.roberta_pickle,
        split=split,
        conflict_types=conflict_types,
        conflict_prob=conflict_prob,
        severity=args.conflict_severity,
        seed=args.seed,
        speaker_dim=speaker_dim,
        audio_dim=audio_dim,
        dataset_name=dataset_name,
        manifest_path=manifest_path,
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_m3net,
        pin_memory=torch.cuda.is_available() and not args.no_cuda,
    )


def load_checkpoint(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def get_arg(saved_args, cli_args, name, default=None):
    if hasattr(cli_args, name) and getattr(cli_args, name) is not None:
        return getattr(cli_args, name)
    if isinstance(saved_args, dict) and name in saved_args and saved_args[name] is not None:
        return saved_args[name]
    return default


def import_model_module(code_root, module_name):
    code_root = str(resolve_path(code_root).resolve())
    if code_root in sys.path:
        sys.path.remove(code_root)
    sys.path.insert(0, code_root)
    for name in MODEL_MODULES:
        if name in sys.modules:
            del sys.modules[name]
    return importlib.import_module(module_name)


def build_model(args, saved_args, device):
    module_name = "model_cm" if args.model_kind == "cmerc" else "model"
    model_module = import_model_module(args.code_root, module_name)
    model_class = getattr(model_module, "Model")

    dataset_name = get_arg(saved_args, args, "Dataset", "MELD")
    modals = get_arg(saved_args, args, "modals", "avl")
    multi_modal = bool(get_arg(saved_args, args, "multi_modal", True))
    mm_fusion_mthd = get_arg(saved_args, args, "mm_fusion_mthd", "concat_DHT")
    d_audio = 300 if dataset_name == "MELD" else 1582
    d_visual = 342
    d_text = 1024
    if multi_modal:
        if mm_fusion_mthd == "concat":
            if modals == "avl":
                d_m = d_audio + d_visual + d_text
            elif modals == "av":
                d_m = d_audio + d_visual
            elif modals == "al":
                d_m = d_audio + d_text
            elif modals == "vl":
                d_m = d_visual + d_text
            else:
                raise ValueError(f"Unsupported modals: {modals}")
        else:
            d_m = 1024
    else:
        d_m = {"a": d_audio, "v": d_visual, "l": d_text}[modals]

    model = model_class(
        get_arg(saved_args, args, "base_model", "GRU"),
        d_m,
        512 if dataset_name == "IEMOCAP" else 1024,
        150,
        100,
        100,
        100,
        512,
        n_speakers=9 if dataset_name == "MELD" else 2,
        max_seq_len=200,
        window_past=int(get_arg(saved_args, args, "windowp", 10)),
        window_future=int(get_arg(saved_args, args, "windowf", 10)),
        n_classes=7 if dataset_name == "MELD" else 6,
        listener_state=bool(get_arg(saved_args, args, "active_listener", False)),
        context_attention=get_arg(saved_args, args, "attention", "general"),
        dropout=float(get_arg(saved_args, args, "dropout", 0.4)),
        nodal_attention=bool(get_arg(saved_args, args, "nodal_attention", True)),
        no_cuda=bool(args.no_cuda),
        graph_type=get_arg(saved_args, args, "graph_type", "hyper"),
        use_topic=bool(get_arg(saved_args, args, "use_topic", False)),
        alpha=float(get_arg(saved_args, args, "alpha", 0.2)),
        multiheads=int(get_arg(saved_args, args, "multiheads", 6)),
        graph_construct=get_arg(saved_args, args, "graph_construct", "direct"),
        use_GCN=bool(get_arg(saved_args, args, "use_gcn", False)),
        use_residue=bool(get_arg(saved_args, args, "use_residue", False)),
        D_m_v=d_visual,
        D_m_a=d_audio,
        modals=modals,
        att_type=mm_fusion_mthd,
        av_using_lstm=bool(get_arg(saved_args, args, "av_using_lstm", False)),
        Deep_GCN_nlayers=int(get_arg(saved_args, args, "Deep_GCN_nlayers", 4)),
        dataset=dataset_name,
        use_speaker=bool(get_arg(saved_args, args, "use_speaker", True)),
        use_modal=bool(get_arg(saved_args, args, "use_modal", False)),
        norm=get_arg(saved_args, args, "norm", "BN"),
        num_L=int(get_arg(saved_args, args, "num_L", 3)),
        num_K=int(get_arg(saved_args, args, "num_K", 3)),
    )
    model.to(device)
    return model


def load_model(args, device):
    state = load_checkpoint(args.checkpoint, device)
    saved_args = state.get("args", {}) if isinstance(state, dict) else {}
    model = build_model(args, saved_args, device)
    model_state = state.get("model_state", state) if isinstance(state, dict) else state
    missing, unexpected = model.load_state_dict(model_state, strict=False)
    if missing or unexpected:
        print(f"load_state_dict: missing={len(missing)} unexpected={len(unexpected)}")
        if args.strict_load:
            raise RuntimeError(f"Checkpoint mismatch. Missing={missing[:5]} Unexpected={unexpected[:5]}")
    model.eval()
    return model, state, saved_args


def move_batch(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def batch_lengths(umask):
    lengths = []
    for row in range(umask.shape[0]):
        valid = (umask[row] == 1).nonzero(as_tuple=False)
        lengths.append(int(valid[-1, 0].item()) + 1 if valid.numel() else 0)
    return lengths


@torch.no_grad()
def forward_log_probs(model, batch, epoch=0):
    lengths = batch_lengths(batch["umask"])
    output = model(
        [batch["r1"], batch["r2"], batch["r3"], batch["r4"]],
        batch["speaker"],
        batch["umask"],
        lengths,
        batch["audio"],
        batch["visual"],
        epoch,
    )
    return output[0], lengths


def flatten_batch_metadata(batch, lengths, include_donor=False):
    labels = []
    vids = []
    utterance_ids = []
    conflict_labels = []
    conflict_sources = []
    conflict_types = []
    severities = []
    splits = []
    intervention_families = []
    source_modalities = []
    random_seeds = []
    target_emotion_labels = []
    donor_dialogue_ids = []
    donor_utterance_ids = []
    donor_splits = []
    donor_emotion_labels = []
    same_dialogues = []
    same_speakers = []
    dialogue_relations = []
    speaker_relations = []
    donor_traces = []
    for bidx, length in enumerate(lengths):
        labels.extend(batch["labels"][bidx, :length].detach().cpu().numpy().tolist())
        utterance_ids.extend(batch["utterance_id"][bidx, :length].detach().cpu().numpy().tolist())
        conflict_labels.extend(batch["conflict_label"][bidx, :length].detach().cpu().numpy().astype(int).tolist())
        conflict_sources.extend(batch["conflict_source"][bidx, :length].detach().cpu().numpy().astype(int).tolist())
        severities.extend(batch["severity"][bidx, :length].detach().cpu().numpy().tolist())
        vids.extend([batch["vid"][bidx]] * length)
        conflict_types.extend(batch["conflict_type"][bidx][:length])
        if "split" in batch:
            splits.extend(batch["split"][bidx][:length])
            intervention_families.extend(batch["intervention_family"][bidx][:length])
            source_modalities.extend(batch["source_modality"][bidx][:length])
            random_seeds.extend(batch["random_seed"][bidx, :length].detach().cpu().numpy().astype(int).tolist())
            target_emotion_labels.extend(
                batch["target_emotion_label"][bidx, :length].detach().cpu().numpy().astype(int).tolist()
            )
            donor_dialogue_ids.extend(batch["donor_dialogue_id"][bidx][:length])
            donor_utterance_ids.extend(
                batch["donor_utterance_id"][bidx, :length].detach().cpu().numpy().astype(int).tolist()
            )
            donor_splits.extend(batch["donor_split"][bidx][:length])
            donor_emotion_labels.extend(
                batch["donor_emotion_label"][bidx, :length].detach().cpu().numpy().astype(int).tolist()
            )
            same_dialogues.extend(batch["same_dialogue"][bidx, :length].detach().cpu().numpy().astype(int).tolist())
            same_speakers.extend(batch["same_speaker"][bidx, :length].detach().cpu().numpy().astype(int).tolist())
            dialogue_relations.extend(batch["dialogue_relation"][bidx][:length])
            speaker_relations.extend(batch["speaker_relation"][bidx][:length])
            donor_traces.extend(batch["donor_trace"][bidx][:length])
    donor = None
    if splits:
        donor = {
            "split": splits,
            "intervention_family": intervention_families,
            "source_modality": source_modalities,
            "random_seed": random_seeds,
            "target_emotion_label": target_emotion_labels,
            "donor_dialogue_id": donor_dialogue_ids,
            "donor_utterance_id": donor_utterance_ids,
            "donor_split": donor_splits,
            "donor_emotion_label": donor_emotion_labels,
            "same_dialogue": same_dialogues,
            "same_speaker": same_speakers,
            "dialogue_relation": dialogue_relations,
            "speaker_relation": speaker_relations,
            "donor_trace": donor_traces,
        }
    if not include_donor:
        return labels, vids, utterance_ids, conflict_labels, conflict_sources, conflict_types, severities
    return labels, vids, utterance_ids, conflict_labels, conflict_sources, conflict_types, severities, donor


def rows_from_logits(batch, log_probs, lengths, temperature=1.0, conflict_temp_gamma=0.0):
    scaled_logits = log_probs / float(temperature)
    base_probs_t = torch.softmax(scaled_logits, dim=-1)
    if conflict_temp_gamma:
        conflict_score_t = 1.0 - base_probs_t.max(dim=-1).values
        damp = 1.0 + float(conflict_temp_gamma) * conflict_score_t.unsqueeze(-1)
        scaled_logits = scaled_logits / damp.clamp_min(1.0)
    probs = torch.softmax(scaled_logits, dim=-1).detach().cpu().numpy()
    preds = probs.argmax(axis=-1)
    confidence = probs.max(axis=-1)
    (
        labels,
        vids,
        utterance_ids,
        conflict_labels,
        conflict_sources,
        conflict_types,
        severities,
        donor,
    ) = flatten_batch_metadata(
        batch, lengths, include_donor=True
    )
    rows = []
    for idx, label in enumerate(labels):
        pred = int(preds[idx])
        conf = float(confidence[idx])
        row = {
            "dialogue_id": str(vids[idx]),
            "utterance_id": int(utterance_ids[idx]),
            "label": int(label),
            "pred": pred,
            "correct": int(pred == int(label)),
            "prob": [float(x) for x in probs[idx].tolist()],
            "prob_cal": [float(x) for x in probs[idx].tolist()],
            "confidence": conf,
            "confidence_cal": conf,
            "risk": float(1.0 - conf),
            "conflict_score": float(1.0 - conf),
            "conflict_label": int(conflict_labels[idx]),
            "source_gold_id": int(conflict_sources[idx]),
            "source_gold": ID_TO_SOURCE.get(int(conflict_sources[idx]), str(conflict_sources[idx])),
            "source_pred_id": 0,
            "source_pred": "none",
            "conflict_type": str(conflict_types[idx]),
            "severity": float(severities[idx]),
        }
        if donor is not None:
            trace_text = donor["donor_trace"][idx]
            try:
                trace = json.loads(trace_text) if trace_text else []
            except json.JSONDecodeError:
                trace = []
            row.update(
                {
                    "split": donor["split"][idx],
                    "intervention_family": donor["intervention_family"][idx],
                    "source_modality": donor["source_modality"][idx],
                    "random_seed": int(donor["random_seed"][idx]),
                    "target_emotion_label": int(donor["target_emotion_label"][idx]),
                    "donor_dialogue_id": donor["donor_dialogue_id"][idx],
                    "donor_utterance_id": int(donor["donor_utterance_id"][idx]),
                    "donor_split": donor["donor_split"][idx],
                    "donor_emotion_label": int(donor["donor_emotion_label"][idx]),
                    "same_dialogue": bool(donor["same_dialogue"][idx]) if int(donor["same_dialogue"][idx]) >= 0 else None,
                    "same_speaker": bool(donor["same_speaker"][idx]) if int(donor["same_speaker"][idx]) >= 0 else None,
                    "dialogue_relation": donor["dialogue_relation"][idx],
                    "speaker_relation": donor["speaker_relation"][idx],
                    "donor_trace": trace,
                }
            )
        rows.append(row)
    return rows


@torch.no_grad()
def collect_log_probs(model, loader, device):
    all_logits = []
    all_labels = []
    for batch in loader:
        batch = move_batch(batch, device)
        log_probs, lengths = forward_log_probs(model, batch)
        labels, *_ = flatten_batch_metadata(batch, lengths)
        all_logits.append(log_probs.detach().cpu())
        all_labels.append(torch.as_tensor(labels, dtype=torch.long))
    if not all_logits:
        raise RuntimeError("No samples available for temperature fitting.")
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def fit_temperature(model, loader, device):
    logits, labels = collect_log_probs(model, loader, device)
    logits = logits.to(device)
    labels = labels.to(device)
    log_temperature = torch.nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.05, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        temperature = torch.exp(log_temperature).clamp(0.05, 10.0)
        loss = F.nll_loss(F.log_softmax(logits / temperature, dim=-1), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.exp(log_temperature).detach().cpu().clamp(0.05, 10.0).item())


@torch.no_grad()
def evaluate_loader(model, loader, device, temperature=1.0, max_batches=0, conflict_temp_gamma=0.0):
    rows = []
    for step, batch in enumerate(loader, start=1):
        batch = move_batch(batch, device)
        log_probs, lengths = forward_log_probs(model, batch)
        rows.extend(
            rows_from_logits(
                batch,
                log_probs,
                lengths,
                temperature=temperature,
                conflict_temp_gamma=conflict_temp_gamma,
            )
        )
        if max_batches and step >= max_batches:
            break
    return rows


def selective_wf1_at_coverage(labels, preds, risk, coverage=0.90):
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    risk = np.asarray(risk, dtype=np.float64)
    if len(labels) == 0:
        return None
    keep = max(1, int(math.ceil(float(coverage) * len(labels))))
    selected = np.argsort(risk)[:keep]
    return {
        "coverage": _safe_float(keep / len(labels)),
        "w_f1": _safe_float(f1_score(labels[selected], preds[selected], average="weighted", zero_division=0) * 100.0),
    }


def summarize_prediction_rows(rows, n_classes=7):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    preds = np.asarray([row["pred"] for row in rows], dtype=np.int64)
    probs = np.asarray([row["prob_cal"] for row in rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.int64)
    risk = np.asarray([row["risk"] for row in rows], dtype=np.float64)
    report = classification_metrics(labels, preds, probs=probs, n_classes=n_classes)
    selective = selective_prediction_metrics(risk, correct)
    selective["selective_w_f1_at_90_coverage"] = selective_wf1_at_coverage(labels, preds, risk, coverage=0.90)
    report["selective_prediction"] = selective
    report["calibration"] = {
        "ece_cal": report.get("ece"),
        "ece_cal_percent": report.get("ece_percent"),
        "nll_cal": report.get("nll"),
    }
    report["conflict"] = {
        "source_accuracy": None,
        "source_support": int(np.asarray([row["source_gold_id"] for row in rows], dtype=np.int64).sum() > 0),
        "source_distribution": source_distribution(rows),
        "type_distribution": type_distribution(rows),
    }
    return report


def source_distribution(rows):
    counts = {}
    for row in rows:
        name = row.get("source_gold", "none")
        counts[name] = counts.get(name, 0) + 1
    return counts


def type_distribution(rows):
    counts = {}
    for row in rows:
        name = row.get("conflict_type", "clean")
        counts[name] = counts.get(name, 0) + 1
    return counts


def add_paired_sensitivity(report, clean_rows, conflict_rows):
    clean_conf = [row["confidence_cal"] for row in clean_rows]
    conflict_conf = [row["confidence_cal"] for row in conflict_rows]
    clean_score = [row["conflict_score"] for row in clean_rows]
    conflict_score = [row["conflict_score"] for row in conflict_rows]
    report["conflict_sensitivity"] = paired_conflict_sensitivity(clean_conf, conflict_conf, clean_score, conflict_score)
    return report


def protocol_types(args, protocol):
    if protocol == "clean":
        return []
    if protocol == "seen":
        return parse_conflict_types(args.seen_conflicts) or list(DEFAULT_SEEN_CONFLICTS)
    if protocol == "unseen":
        return parse_conflict_types(args.unseen_conflicts) or list(DEFAULT_UNSEEN_CONFLICTS)
    if protocol == "stress":
        return parse_conflict_types(args.stress_conflicts) or (
            list(DEFAULT_SEEN_CONFLICTS) + list(DEFAULT_UNSEEN_CONFLICTS) + ["high_confidence_swap"]
        )
    if protocol in {"multimedia", "media", "rawaware"}:
        return parse_conflict_types(args.multimedia_conflicts) or list(DEFAULT_MULTIMEDIA_FAILURES)
    return parse_conflict_types(protocol)


def report_brief(report):
    selective = report.get("selective_prediction", {})
    swf1 = selective.get("selective_w_f1_at_90_coverage") or {}
    sensitivity = report.get("conflict_sensitivity", {})
    return {
        "w_f1_all": report.get("w_f1_all"),
        "accuracy": report.get("accuracy"),
        "ece": report.get("ece"),
        "ece_percent": report.get("ece_percent"),
        "nll": report.get("nll"),
        "brier": report.get("brier"),
        "wrong_auroc": selective.get("wrong_detection_auroc"),
        "aurc": selective.get("aurc"),
        "selective_w_f1_at_90": swf1.get("w_f1"),
        "cir": sensitivity.get("cir"),
        "aci": sensitivity.get("aci"),
        "source_acc": report.get("conflict", {}).get("source_accuracy"),
    }


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    model, state, saved_args = load_model(args, device)
    dataset_name = get_arg(saved_args, args, "Dataset", "MELD")
    args.Dataset = dataset_name
    n_classes = 6 if str(dataset_name).upper() == "IEMOCAP" else 7
    if isinstance(state, dict):
        print(f"loaded checkpoint epoch={state.get('epoch')} test_fscore={state.get('test_fscore')}")
    print(f"device={device}")

    temperature = float(args.temperature)
    if args.fit_temperature:
        dev_loader = make_loader(args, args.temperature_split, conflict_types=[], conflict_prob=0.0)
        temperature = fit_temperature(model, dev_loader, device)
        print(f"fitted temperature={temperature:.4f} on {args.temperature_split}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "temperature.json", {"temperature": temperature, "fit_temperature": bool(args.fit_temperature)})

    protocols = [item.strip() for item in args.protocols.split(",") if item.strip()]
    if "clean" not in protocols:
        protocols.insert(0, "clean")

    clean_rows = None
    manifest_rows = []
    summary = {
        "model_kind": args.model_kind,
        "checkpoint": str(args.checkpoint),
        "temperature": temperature,
        "conflict_temp_gamma": float(args.conflict_temp_gamma),
        "protocols": {},
    }
    for protocol in protocols:
        types = protocol_types(args, protocol)
        conflict_prob = 0.0 if protocol == "clean" else args.conflict_prob
        manifest_path = args.manifest if protocol == "unseen" else None
        loader = make_loader(
            args,
            "test",
            conflict_types=types,
            conflict_prob=conflict_prob,
            manifest_path=manifest_path,
        )
        rows = evaluate_loader(
            model,
            loader,
            device,
            temperature=temperature,
            max_batches=args.max_eval_batches,
            conflict_temp_gamma=args.conflict_temp_gamma,
        )
        report = summarize_prediction_rows(rows, n_classes=n_classes)
        report["protocol"] = {
            "name": protocol,
            "conflict_types": types,
            "conflict_prob": conflict_prob,
            "temperature": temperature,
            "conflict_temp_gamma": float(args.conflict_temp_gamma),
        }
        if protocol == "clean":
            clean_rows = rows
        else:
            add_paired_sensitivity(report, clean_rows, rows)
            if args.emit_manifest and protocol == "unseen":
                manifest_rows.extend(manifest_rows_from_predictions(rows))
        prefix = "clean" if protocol == "clean" else f"{protocol}_conflict"
        write_jsonl(output_dir / f"{prefix}_rows.jsonl", rows)
        write_json(output_dir / f"{prefix}_report.json", report)
        summary["protocols"][protocol] = report_brief(report)
        print(f"{protocol}: {summary['protocols'][protocol]}")

    if args.emit_manifest:
        write_jsonl(args.emit_manifest, manifest_rows)
        summary["emit_manifest"] = str(args.emit_manifest)
        summary["emit_manifest_rows"] = len(manifest_rows)
        print(f"manifest: wrote {len(manifest_rows)} rows to {args.emit_manifest}")

    write_json(output_dir / "summary.json", summary)
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate M3Net/CMERC under the CAST-MERC conflict protocol.")
    parser.add_argument("--model-kind", choices=["m3net", "cmerc"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--code-root", default=".")
    parser.add_argument("--feature-pickle", default="MELD_features/MELD_features_raw1.pkl")
    parser.add_argument("--roberta-pickle", default="MELD_features/meld_features_roberta.pkl")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--protocols", default="clean,seen,unseen")
    parser.add_argument("--seen-conflicts", default=",".join(DEFAULT_SEEN_CONFLICTS))
    parser.add_argument("--unseen-conflicts", default=",".join(DEFAULT_UNSEEN_CONFLICTS))
    parser.add_argument("--stress-conflicts", default=None)
    parser.add_argument("--multimedia-conflicts", default=",".join(DEFAULT_MULTIMEDIA_FAILURES))
    parser.add_argument("--conflict-prob", type=float, default=1.0)
    parser.add_argument("--conflict-severity", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=67137)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--fit-temperature", action="store_true")
    parser.add_argument("--temperature-split", default="dev")
    parser.add_argument("--conflict-temp-gamma", type=float, default=0.0)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--emit-manifest", dest="emit_manifest", default=None)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--Dataset", default=None)
    parser.add_argument("--modals", default=None)
    parser.add_argument("--mm_fusion_mthd", default=None)
    parser.add_argument("--graph_type", default=None)
    parser.add_argument("--graph_construct", default=None)
    parser.add_argument("--norm", default=None)
    parser.add_argument("--windowp", type=int, default=None)
    parser.add_argument("--windowf", type=int, default=None)
    parser.add_argument("--num_L", type=int, default=None)
    parser.add_argument("--num_K", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
