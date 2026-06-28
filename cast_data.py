import copy
import hashlib
import json
import math
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


MELD_EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
MELD_EMOTION_TO_ID = {name: idx for idx, name in enumerate(MELD_EMOTIONS)}
IEMOCAP_EMOTIONS = ["hap", "sad", "neu", "ang", "exc", "fru"]
NEUTRAL_INDEX = MELD_EMOTION_TO_ID["neutral"]

SOURCE_LABELS = ["none", "text", "audio", "visual", "context", "multi"]
SOURCE_TO_ID = {name: idx for idx, name in enumerate(SOURCE_LABELS)}
ID_TO_SOURCE = {idx: name for name, idx in SOURCE_TO_ID.items()}

DEFAULT_SEEN_CONFLICTS = ["text_swap", "audio_swap", "visual_swap", "dropout", "noise"]
DEFAULT_UNSEEN_CONFLICTS = ["emotion_opposite_swap", "context", "multi"]
DEFAULT_MULTIMEDIA_FAILURES = [
    "audio_snr_20db",
    "audio_snr_10db",
    "audio_truncation",
    "visual_face_occlusion",
    "visual_face_missing",
    "visual_track_failure",
    "text_asr_dropout",
    "text_asr_substitution",
    "transcript_mismatch",
    "av_temporal_shift",
    "speaker_context_mismatch",
]


def parse_conflict_types(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if str(value).strip().lower() in {"", "none", "null", "na", "n/a"}:
        return []
    return [v.strip() for v in str(value).split(",") if v.strip()]


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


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


def _align_rows(array, length, dim=None):
    array = np.asarray(array, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if dim is None:
        dim = array.shape[-1]
    out = np.zeros((length, dim), dtype=np.float32)
    rows = min(length, array.shape[0])
    cols = min(dim, array.shape[-1])
    if rows > 0 and cols > 0:
        out[:rows, :cols] = array[:rows, :cols]
    return out


def _safe_list(value, length, default=""):
    if isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [default] * length
    if len(values) < length:
        values.extend([default] * (length - len(values)))
    return values[:length]


def _stable_hash(text):
    digest = hashlib.md5(str(text).encode("utf-8", errors="ignore")).hexdigest()
    return int(digest[:12], 16)


def _tokenize(text):
    return re.findall(r"[A-Za-z0-9']+", str(text).lower())


def hashed_text_features(texts, dim=1024):
    features = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = _tokenize(text)
        if not tokens:
            continue
        for token in tokens:
            h = _stable_hash(token)
            idx = h % dim
            sign = 1.0 if (h // dim) % 2 == 0 else -1.0
            features[row, idx] += sign
        norm = np.linalg.norm(features[row])
        if norm > 0:
            features[row] /= norm
    return features


def _time_to_seconds(value):
    if pd.isna(value):
        return 0.0
    text = str(value).strip().replace(",", ".")
    parts = text.split(":")
    try:
        if len(parts) == 3:
            return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        if len(parts) == 2:
            return float(parts[0]) * 60.0 + float(parts[1])
        return float(text)
    except ValueError:
        return 0.0


def _duration_seconds(start, end):
    duration = _time_to_seconds(end) - _time_to_seconds(start)
    if duration < 0:
        return 0.0
    return duration


def _speaker_ids_from_feature_speakers(speakers):
    speakers = np.asarray(speakers)
    if speakers.ndim == 1 and speakers.dtype.kind in {"U", "S", "O"}:
        ids = np.asarray([0 if str(value).upper().startswith("M") else 1 for value in speakers.tolist()], dtype=np.int64)
        return ids, 2
    if speakers.ndim == 2:
        return speakers.argmax(axis=-1).astype(np.int64), speakers.shape[-1]
    if speakers.ndim == 1:
        ids = speakers.astype(np.int64)
        return ids, int(ids.max()) + 1 if ids.size else 1
    return np.zeros(0, dtype=np.int64), 1


def _copy_dialogue(dialogue):
    copied = {}
    for key, value in dialogue.items():
        if isinstance(value, np.ndarray):
            copied[key] = value.copy()
        elif isinstance(value, list):
            copied[key] = list(value)
        else:
            copied[key] = copy.deepcopy(value)
    return copied


def _json_trace(value):
    if isinstance(value, str):
        return value
    return json.dumps(value or [], ensure_ascii=False, sort_keys=True)


def _list_field(dialogue, key, length, default):
    value = dialogue.get(key)
    if value is None:
        return [default for _ in range(length)]
    values = list(value)
    if len(values) < length:
        values.extend([default for _ in range(length - len(values))])
    return values[:length]


def _int_field(dialogue, key, length, default=-1):
    value = dialogue.get(key)
    if value is None:
        return np.full(length, default, dtype=np.int64)
    values = np.asarray(value, dtype=np.int64)
    if values.shape[0] < length:
        values = np.pad(values, (0, length - values.shape[0]), constant_values=default)
    return values[:length]


class ConflictAugmenter:
    def __init__(
        self,
        dialogues,
        conflict_types=None,
        conflict_prob=0.5,
        severity=0.5,
        seed=2026,
        split="unknown",
        context_window=2,
        dataset_name="MELD",
        n_classes=7,
        manifest_path=None,
    ):
        self.dialogues = dialogues
        self.conflict_types = parse_conflict_types(conflict_types) or list(DEFAULT_SEEN_CONFLICTS)
        self.conflict_prob = float(conflict_prob)
        self.severity = float(severity)
        self.context_window = int(context_window)
        self.dataset_name = str(dataset_name or "MELD")
        self.n_classes = int(n_classes)
        self.seed = int(seed)
        self.split = str(split)
        self.rng = np.random.RandomState(self.seed)
        self.records, self.pools = self.build_candidate_pools()
        self.record_by_key = {
            (str(record["dialogue_id"]), int(record["utterance_id"])): record for record in self.records
        }
        self.manifest = _load_manifest(manifest_path)

    def build_candidate_pools(self):
        records = []
        pools = {}
        for didx, dialogue in enumerate(self.dialogues):
            labels = dialogue["labels"]
            text_len = dialogue.get("text_len", np.ones_like(labels))
            speakers = dialogue.get("speakers", np.full_like(labels, -1))
            for pos, label in enumerate(labels.tolist()):
                bucket = int(text_len[pos] // 5)
                record = {
                    "dialogue_index": didx,
                    "dialogue_id": str(dialogue.get("dialogue_id", didx)),
                    "utterance_id": int(dialogue.get("utterance_id", np.arange(len(labels)))[pos]),
                    "speaker_id": int(speakers[pos]) if len(speakers) > pos else -1,
                    "split": self.split,
                    "pos": pos,
                    "label": int(label),
                    "bucket": bucket,
                    "x_text": dialogue["x_text"][pos],
                    "x_audio": dialogue["x_audio"][pos],
                    "x_visual": dialogue["x_visual"][pos],
                    "score_text": float(np.linalg.norm(dialogue["x_text"][pos])),
                    "score_audio": float(np.linalg.norm(dialogue["x_audio"][pos])),
                    "score_visual": float(np.linalg.norm(dialogue["x_visual"][pos])),
                }
                records.append(record)
                pools.setdefault(int(label), {}).setdefault(bucket, []).append(record)
        return records, pools

    def _init_donor_metadata(self, dialogue):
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

    def _speaker_at(self, dialogue, index):
        speakers = dialogue.get("speakers")
        if speakers is None or len(speakers) <= index:
            return -1
        return int(speakers[index])

    def _trace_from_candidate(self, dialogue, index, candidate, modality, target_index=None):
        relation_index = index if target_index is None else int(target_index)
        target_dialogue_id = str(dialogue.get("dialogue_id", ""))
        target_speaker = self._speaker_at(dialogue, relation_index)
        donor_dialogue_id = str(candidate.get("dialogue_id", ""))
        donor_speaker = int(candidate.get("speaker_id", -1))
        same_dialogue = donor_dialogue_id == target_dialogue_id
        same_speaker = donor_speaker >= 0 and target_speaker >= 0 and donor_speaker == target_speaker
        return {
            "target_dialogue_id": target_dialogue_id,
            "target_utterance_id": int(dialogue.get("utterance_id", np.arange(len(dialogue["labels"])))[relation_index]),
            "target_emotion_label": int(dialogue["labels"][relation_index]),
            "applied_dialogue_id": target_dialogue_id,
            "applied_utterance_id": int(dialogue.get("utterance_id", np.arange(len(dialogue["labels"])))[index]),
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

    def _trace_from_dialogue_position(self, dialogue, donor_index, modality, target_index=None):
        relation_index = donor_index if target_index is None else int(target_index)
        labels = dialogue["labels"]
        utterance_ids = dialogue.get("utterance_id", np.arange(len(labels)))
        candidate = {
            "dialogue_id": str(dialogue.get("dialogue_id", "")),
            "utterance_id": int(utterance_ids[donor_index]),
            "speaker_id": self._speaker_at(dialogue, donor_index),
            "split": self.split,
            "label": int(labels[donor_index]),
        }
        return self._trace_from_candidate(dialogue, donor_index, candidate, modality, target_index=relation_index)

    def _record_donor(self, dialogue, index, trace):
        if trace is None:
            return None
        if "donor_trace" not in dialogue:
            self._init_donor_metadata(dialogue)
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

    def _index_from_utterance(self, dialogue, utterance_id):
        utterance_id = int(utterance_id)
        utterance_ids = np.asarray(dialogue.get("utterance_id", np.arange(len(dialogue["labels"]))), dtype=np.int64)
        matches = np.where(utterance_ids == utterance_id)[0]
        if len(matches):
            return int(matches[0])
        raise KeyError(f"Utterance {utterance_id} not found in dialogue {dialogue.get('dialogue_id', '')}")

    def _apply_candidate_feature(self, dialogue, index, modality, candidate):
        field = {"text": "x_text", "audio": "x_audio", "visual": "x_visual"}.get(str(modality))
        if field is None:
            raise ValueError(f"Unsupported manifest modality: {modality}")
        dialogue[field][index] = np.asarray(candidate[field], dtype=np.float32)

    def _manifest_candidate(self, trace):
        donor_dialogue_id = str(trace.get("donor_dialogue_id", ""))
        donor_utterance_id = int(trace.get("donor_utterance_id", -1))
        key = (donor_dialogue_id, donor_utterance_id)
        if key not in self.record_by_key:
            raise KeyError(f"Manifest donor not found: dialogue={donor_dialogue_id} utterance={donor_utterance_id}")
        return self.record_by_key[key]

    def _normalize_manifest_trace(self, dialogue, target_index, applied_index, candidate, modality, trace):
        utterance_ids = dialogue.get("utterance_id", np.arange(len(dialogue["labels"])))
        target_dialogue_id = str(dialogue.get("dialogue_id", ""))
        donor_dialogue_id = str(candidate.get("dialogue_id", ""))
        target_speaker = self._speaker_at(dialogue, target_index)
        donor_speaker = int(candidate.get("speaker_id", -1))
        same_dialogue = donor_dialogue_id == target_dialogue_id
        same_speaker = donor_speaker >= 0 and target_speaker >= 0 and donor_speaker == target_speaker
        normalized = dict(trace)
        normalized.update(
            {
                "target_dialogue_id": target_dialogue_id,
                "target_utterance_id": int(utterance_ids[target_index]),
                "target_emotion_label": int(dialogue["labels"][target_index]),
                "applied_dialogue_id": target_dialogue_id,
                "applied_utterance_id": int(utterance_ids[applied_index]),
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

    def _apply_manifest_trace(self, dialogue, row, trace, target_index):
        modality = str(trace.get("source_modality") or row.get("source_modality") or "")
        if modality not in {"text", "audio", "visual"}:
            return False
        candidate = self._manifest_candidate(trace)
        applied_utterance = trace.get("applied_utterance_id", row.get("utterance_id", target_index))
        applied_index = self._index_from_utterance(dialogue, applied_utterance)
        self._apply_candidate_feature(dialogue, applied_index, modality, candidate)
        normalized = self._normalize_manifest_trace(dialogue, target_index, applied_index, candidate, modality, trace)
        self._record_donor(dialogue, target_index, normalized)
        return True

    def _apply_manifest_row(self, dialogue, row):
        target_index = self._index_from_utterance(dialogue, row.get("utterance_id", -1))
        traces = row.get("donor_trace", [])
        if isinstance(traces, str):
            try:
                traces = json.loads(traces) if traces else []
            except json.JSONDecodeError:
                traces = []
        applied_any = False
        for trace in traces:
            if isinstance(trace, dict):
                applied_any = self._apply_manifest_trace(dialogue, row, trace, target_index) or applied_any
        if not applied_any:
            modality = str(row.get("source_modality") or row.get("source_gold") or "")
            if modality in {"text", "audio", "visual"} and row.get("donor_dialogue_id"):
                trace = {
                    "donor_dialogue_id": str(row.get("donor_dialogue_id", "")),
                    "donor_utterance_id": int(row.get("donor_utterance_id", -1)),
                    "donor_split": str(row.get("donor_split", self.split)),
                    "donor_emotion_label": int(row.get("donor_emotion_label", -1)),
                    "source_modality": modality,
                    "random_seed": int(row.get("random_seed", self.seed)),
                    "applied_utterance_id": int(row.get("utterance_id", target_index)),
                }
                applied_any = self._apply_manifest_trace(dialogue, row, trace, target_index)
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
            raise ValueError(f"Manifest row has no usable source for {dialogue.get('dialogue_id', '')}:{target_index}")
        self._mark(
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

    def _opposite_labels(self, label):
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
            anger = MELD_EMOTION_TO_ID.get("anger", 0)
            disgust = MELD_EMOTION_TO_ID.get("disgust", 1)
            fear = MELD_EMOTION_TO_ID.get("fear", 2)
            joy = MELD_EMOTION_TO_ID.get("joy", 3)
            neutral = MELD_EMOTION_TO_ID.get("neutral", 4)
            sadness = MELD_EMOTION_TO_ID.get("sadness", 5)
            surprise = MELD_EMOTION_TO_ID.get("surprise", 6)
            mapping = {
                anger: [joy, neutral],
                disgust: [joy, neutral],
                fear: [joy, neutral],
                joy: [sadness, anger, disgust],
                neutral: [anger, sadness, fear],
                sadness: [joy, surprise],
                surprise: [sadness, neutral],
            }
        return mapping.get(int(label), [x for x in range(self.n_classes) if x != int(label)])

    def sample_candidate(self, label, text_len=0, target="different_emotion", modality="text"):
        label = int(label)
        bucket = int(text_len // 5)
        if target == "same_emotion":
            labels = [label] if label in self.pools else list(self.pools.keys())
        elif target == "opposite_emotion":
            labels = [x for x in self._opposite_labels(label) if x in self.pools]
            if not labels:
                labels = [x for x in self.pools if x != label]
        else:
            labels = [x for x in self.pools if x != label]
            if not labels:
                labels = list(self.pools.keys())

        candidates = []
        for candidate_label in labels:
            label_pool = self.pools.get(candidate_label, {})
            for candidate_bucket in sorted(label_pool, key=lambda b: abs(b - bucket)):
                candidates.extend(label_pool[candidate_bucket])
                if len(candidates) >= 32:
                    break
        if not candidates:
            candidates = self.records
        if target == "high_confidence":
            score_key = "score_" + modality
            return max(candidates, key=lambda item: item.get(score_key, 0.0))
        return candidates[self.rng.randint(0, len(candidates))]

    def _mark(self, dialogue, index, source, conflict_type, severity=None, source_modality=None):
        dialogue["conflict_label"][index] = 1.0
        dialogue["conflict_source"][index] = SOURCE_TO_ID[source]
        dialogue["severity"][index] = self.severity if severity is None else float(severity)
        dialogue["conflict_type"][index] = conflict_type
        if "donor_trace" not in dialogue:
            self._init_donor_metadata(dialogue)
        dialogue["intervention_family"][index] = str(conflict_type)
        dialogue["source_modality"][index] = str(source_modality or source)
        dialogue["split"][index] = self.split
        dialogue["random_seed"][index] = self.seed
        dialogue["target_emotion_label"][index] = int(dialogue["labels"][index])

    def _replace_modality(
        self,
        dialogue,
        index,
        modality,
        target="different_emotion",
        mark=True,
        conflict_type=None,
        trace_index=None,
    ):
        field = {"text": "x_text", "audio": "x_audio", "visual": "x_visual"}[modality]
        candidate = self.sample_candidate(
            dialogue["labels"][index],
            dialogue.get("text_len", np.zeros_like(dialogue["labels"]))[index],
            target=target,
            modality=modality,
        )
        dialogue[field][index] = np.asarray(candidate[field], dtype=np.float32)
        trace_target = index if trace_index is None else int(trace_index)
        trace = self._trace_from_candidate(dialogue, index, candidate, modality, target_index=trace_target)
        self._record_donor(dialogue, trace_target, trace)
        if mark:
            self._mark(
                dialogue,
                index,
                modality,
                conflict_type or f"{modality}_swap",
                source_modality=modality,
            )
        return trace

    def _drop_modality(self, dialogue, index, modality, conflict_type="dropout"):
        field = {"text": "x_text", "audio": "x_audio", "visual": "x_visual"}[modality]
        mask_index = {"text": 0, "audio": 1, "visual": 2}[modality]
        dialogue[field][index] = 0.0
        dialogue["modality_mask"][index, mask_index] = 0.0
        self._mark(dialogue, index, modality, conflict_type)

    def _noise_modality(self, dialogue, index, modality, conflict_type="noise"):
        field = {"text": "x_text", "audio": "x_audio", "visual": "x_visual"}[modality]
        vector = dialogue[field][index]
        scale = max(float(np.std(vector)), 1e-3) * self.severity
        dialogue[field][index] = vector + self.rng.normal(0.0, scale, size=vector.shape).astype(np.float32)
        self._mark(dialogue, index, modality, conflict_type)

    def _feature_block_mask(self, vector, fraction):
        vector = np.asarray(vector, dtype=np.float32).copy()
        if vector.size == 0:
            return vector
        width = int(np.clip(round(vector.size * float(fraction)), 1, vector.size))
        start = int(self.rng.randint(0, max(vector.size - width + 1, 1)))
        vector[start : start + width] = 0.0
        return vector

    def _snr_noise_modality(self, dialogue, index, modality, snr_db, conflict_type):
        field = {"audio": "x_audio", "visual": "x_visual", "text": "x_text"}[modality]
        vector = dialogue[field][index]
        signal_power = max(float(np.mean(np.square(vector))), 1e-8)
        noise_power = signal_power / max(10.0 ** (float(snr_db) / 10.0), 1e-8)
        noise = self.rng.normal(0.0, math.sqrt(noise_power), size=vector.shape).astype(np.float32)
        dialogue[field][index] = vector + noise
        self._mark(dialogue, index, modality, conflict_type, severity=snr_db)

    def _audio_truncation(self, dialogue, index):
        vector = dialogue["x_audio"][index]
        keep = max(0.1, 1.0 - self.severity)
        truncated = self._feature_block_mask(vector * keep, min(max(self.severity, 0.1), 0.9))
        dialogue["x_audio"][index] = truncated
        self._mark(dialogue, index, "audio", "audio_truncation")

    def _visual_occlusion(self, dialogue, index):
        fraction = min(max(self.severity, 0.1), 0.9)
        dialogue["x_visual"][index] = self._feature_block_mask(dialogue["x_visual"][index], fraction)
        self._mark(dialogue, index, "visual", "visual_face_occlusion")

    def _neighbor_index(self, length, index):
        offsets = [-2, -1, 1, 2]
        valid = [index + off for off in offsets if 0 <= index + off < length]
        if not valid:
            return None
        return int(valid[self.rng.randint(0, len(valid))])

    def _face_track_failure(self, dialogue, index):
        neighbor = self._neighbor_index(len(dialogue["labels"]), index)
        if neighbor is None:
            dialogue["x_visual"][index] = 0.0
        else:
            dialogue["x_visual"][index] = dialogue["x_visual"][neighbor]
            self._record_donor(dialogue, index, self._trace_from_dialogue_position(dialogue, neighbor, "visual", index))
        self._mark(dialogue, index, "visual", "visual_track_failure")

    def _text_asr_dropout(self, dialogue, index):
        fraction = min(max(self.severity, 0.1), 0.9)
        keep = 1.0 - fraction
        dialogue["x_text"][index] = self._feature_block_mask(dialogue["x_text"][index] * keep, fraction)
        self._mark(dialogue, index, "text", "text_asr_dropout")

    def _text_asr_substitution(self, dialogue, index):
        candidate = self.sample_candidate(
            dialogue["labels"][index],
            dialogue.get("text_len", np.zeros_like(dialogue["labels"]))[index],
            target="same_emotion",
            modality="text",
        )
        mix = min(max(self.severity, 0.1), 0.9)
        vector = (1.0 - mix) * dialogue["x_text"][index] + mix * np.asarray(candidate["x_text"], dtype=np.float32)
        scale = max(float(np.std(vector)), 1e-3) * 0.25 * mix
        dialogue["x_text"][index] = vector + self.rng.normal(0.0, scale, size=vector.shape).astype(np.float32)
        self._record_donor(dialogue, index, self._trace_from_candidate(dialogue, index, candidate, "text"))
        self._mark(dialogue, index, "text", "text_asr_substitution")

    def _av_temporal_shift(self, dialogue, index):
        neighbor = self._neighbor_index(len(dialogue["labels"]), index)
        if neighbor is None:
            self._drop_modality(dialogue, index, "audio", "av_temporal_shift")
            dialogue["conflict_source"][index] = SOURCE_TO_ID["multi"]
            return
        if self.rng.rand() < 0.5:
            dialogue["x_audio"][index] = dialogue["x_audio"][neighbor]
            modality = "audio"
        else:
            dialogue["x_visual"][index] = dialogue["x_visual"][neighbor]
            modality = "visual"
        self._record_donor(dialogue, index, self._trace_from_dialogue_position(dialogue, neighbor, modality, index))
        self._mark(dialogue, index, "multi", "av_temporal_shift")

    def _speaker_context_mismatch(self, dialogue, index):
        neighbor = self._neighbor_index(len(dialogue["labels"]), index)
        if neighbor is not None:
            dialogue["speakers"][index] = dialogue["speakers"][neighbor]
        self._replace_modality(dialogue, index, "text", target="same_emotion", mark=False)
        self._mark(dialogue, index, "context", "speaker_context_mismatch")

    def _context_conflict(self, dialogue, index):
        length = len(dialogue["labels"])
        start = max(0, index - self.context_window)
        end = min(length, index + self.context_window + 1)
        positions = [pos for pos in range(start, end) if pos != index]
        if not positions:
            self._replace_modality(dialogue, index, "text", mark=False, trace_index=index)
        for pos in positions:
            modality = self.rng.choice(["text", "audio", "visual"])
            self._replace_modality(dialogue, pos, modality, mark=False, trace_index=index)
        self._mark(dialogue, index, "context", "context")

    def corrupt_one(self, dialogue, index, conflict_type):
        modality = None
        if conflict_type == "text_swap":
            self._replace_modality(dialogue, index, "text", conflict_type=conflict_type)
        elif conflict_type == "audio_swap":
            self._replace_modality(dialogue, index, "audio", conflict_type=conflict_type)
        elif conflict_type == "visual_swap":
            self._replace_modality(dialogue, index, "visual", conflict_type=conflict_type)
        elif conflict_type == "dropout":
            modality = self.rng.choice(["text", "audio", "visual"])
            self._drop_modality(dialogue, index, modality, conflict_type)
        elif conflict_type == "noise":
            modality = self.rng.choice(["text", "audio", "visual"])
            self._noise_modality(dialogue, index, modality, conflict_type)
        elif conflict_type == "audio_snr_20db":
            self._snr_noise_modality(dialogue, index, "audio", 20.0, conflict_type)
        elif conflict_type == "audio_snr_10db":
            self._snr_noise_modality(dialogue, index, "audio", 10.0, conflict_type)
        elif conflict_type == "audio_truncation":
            self._audio_truncation(dialogue, index)
        elif conflict_type == "visual_face_occlusion":
            self._visual_occlusion(dialogue, index)
        elif conflict_type == "visual_face_missing":
            self._drop_modality(dialogue, index, "visual", conflict_type)
        elif conflict_type == "visual_track_failure":
            self._face_track_failure(dialogue, index)
        elif conflict_type == "text_asr_dropout":
            self._text_asr_dropout(dialogue, index)
        elif conflict_type == "text_asr_substitution":
            self._text_asr_substitution(dialogue, index)
        elif conflict_type == "transcript_mismatch":
            self._replace_modality(dialogue, index, "text", conflict_type=conflict_type)
        elif conflict_type == "av_temporal_shift":
            self._av_temporal_shift(dialogue, index)
        elif conflict_type == "speaker_context_mismatch":
            self._speaker_context_mismatch(dialogue, index)
        elif conflict_type == "emotion_opposite_swap":
            modality = self.rng.choice(["text", "audio", "visual"])
            self._replace_modality(dialogue, index, modality, target="opposite_emotion", conflict_type=conflict_type)
        elif conflict_type == "high_confidence_swap":
            modality = self.rng.choice(["text", "audio", "visual"])
            self._replace_modality(dialogue, index, modality, target="high_confidence", conflict_type=conflict_type)
        elif conflict_type == "context":
            self._context_conflict(dialogue, index)
        elif conflict_type == "multi":
            for modality in self.rng.choice(["text", "audio", "visual"], size=2, replace=False):
                self._replace_modality(dialogue, index, str(modality), mark=False)
            self._mark(dialogue, index, "multi", "multi")
        else:
            modality = self.rng.choice(["text", "audio", "visual"])
            self._replace_modality(dialogue, index, modality, conflict_type=conflict_type)

    def make_conflict_view(self, clean_dialogue):
        dialogue = _copy_dialogue(clean_dialogue)
        length = len(dialogue["labels"])
        dialogue["conflict_label"] = np.zeros(length, dtype=np.float32)
        dialogue["conflict_source"] = np.zeros(length, dtype=np.int64)
        dialogue["severity"] = np.zeros(length, dtype=np.float32)
        dialogue["conflict_type"] = ["clean"] * length
        self._init_donor_metadata(dialogue)
        if self.manifest:
            for row in self.manifest.get(str(dialogue.get("dialogue_id", "")), []):
                self._apply_manifest_row(dialogue, row)
            return dialogue
        for index in range(length):
            if self.rng.rand() <= self.conflict_prob:
                conflict_type = self.conflict_types[self.rng.randint(0, len(self.conflict_types))]
                self.corrupt_one(dialogue, index, conflict_type)
        return dialogue


class MELDCASTDataset(Dataset):
    def __init__(
        self,
        split,
        dataset_root,
        feature_pickle=None,
        roberta_pickle=None,
        feature_mode="auto",
        require_m3net_features=False,
        text_dim=1024,
        audio_dim=300,
        visual_dim=342,
        speaker_map=None,
        dataset_name="MELD",
        use_conflict=False,
        conflict_types=None,
        conflict_prob=0.5,
        conflict_severity=0.5,
        seed=2026,
        manifest_path=None,
    ):
        self.split = split
        self.dataset_root = Path(dataset_root)
        self.feature_pickle = Path(feature_pickle) if feature_pickle else Path("MELD_features/MELD_features_raw1.pkl")
        self.roberta_pickle = Path(roberta_pickle) if roberta_pickle else Path("MELD_features/meld_features_roberta.pkl")
        self.feature_mode = feature_mode
        self.dataset_name = str(dataset_name or "MELD")
        self.require_m3net_features = require_m3net_features
        self.text_dim = int(text_dim)
        self.audio_dim = int(audio_dim)
        self.visual_dim = int(visual_dim)
        self.speaker_map = speaker_map
        self.use_conflict = use_conflict

        if feature_mode not in {"auto", "m3net", "raw_text"}:
            raise ValueError("feature_mode must be one of: auto, m3net, raw_text")

        has_m3net = self.feature_pickle.exists() and self.roberta_pickle.exists()
        if feature_mode == "m3net" or (feature_mode == "auto" and has_m3net):
            if not has_m3net:
                raise FileNotFoundError(self._missing_feature_message())
            self.dialogues, self.n_speakers = self._load_m3net_dialogues()
            self.effective_feature_mode = "m3net"
        else:
            if require_m3net_features:
                raise FileNotFoundError(self._missing_feature_message())
            self.dialogues, self.n_speakers = self._load_raw_text_dialogues()
            self.effective_feature_mode = "raw_text_fallback"

        if not self.dialogues:
            raise RuntimeError(f"No MELD dialogues loaded for split={split}")

        self.d_text = int(self.dialogues[0]["x_text"].shape[-1])
        self.d_audio = int(self.dialogues[0]["x_audio"].shape[-1])
        self.d_visual = int(self.dialogues[0]["x_visual"].shape[-1])
        self.augmenter = None
        if use_conflict:
            self.augmenter = ConflictAugmenter(
                self.dialogues,
                conflict_types=conflict_types,
                conflict_prob=conflict_prob,
                severity=conflict_severity,
                seed=seed + {"train": 0, "dev": 1000, "test": 2000}.get(split, 3000),
                split=split,
                dataset_name=self.dataset_name,
                n_classes=6 if self.dataset_name.upper() == "IEMOCAP" else 7,
                manifest_path=manifest_path,
            )

    def _missing_feature_message(self):
        return (
            "M3Net MELD feature files are missing. Expected "
            f"{self.feature_pickle} and {self.roberta_pickle}. "
            "Download the pre-extracted M3Net MELD features from the original README, "
            "or run with --feature_mode raw_text for a smoke test only."
        )

    def _select_feature_keys(self, train_vid, test_vid, train_ids, test_ids, valid_ids):
        train_ids = list(train_ids) if train_ids is not None else list(train_vid)
        test_ids = list(test_ids) if test_ids is not None else list(test_vid)
        valid_ids = list(valid_ids) if valid_ids is not None else []
        if not valid_ids and train_ids:
            dev_size = max(1, int(round(len(train_ids) * 0.1)))
            valid_ids = train_ids[:dev_size]
            train_ids = train_ids[dev_size:]
        if self.split == "train":
            return train_ids
        if self.split in {"dev", "valid", "validation"}:
            return valid_ids
        return test_ids

    def _load_m3net_dialogues(self):
        raw = _load_pickle(self.feature_pickle)
        (
            _video_ids,
            video_speakers,
            video_labels,
            _video_text,
            video_audio,
            video_visual,
            video_sentence,
            train_vid,
            test_vid,
            *_rest,
        ) = raw
        roberta = _load_pickle(self.roberta_pickle)
        if self.dataset_name.upper() == "IEMOCAP" or len(roberta) == 10:
            roberta1, roberta2, roberta3, roberta4 = roberta[2], roberta[3], roberta[4], roberta[5]
            train_ids = roberta[7] if len(roberta) > 7 else train_vid
            test_ids = roberta[8] if len(roberta) > 8 else test_vid
            valid_ids = roberta[9] if len(roberta) > 9 else []
        else:
            roberta1, roberta2, roberta3, roberta4 = roberta[3], roberta[4], roberta[5], roberta[6]
            train_ids = roberta[8] if len(roberta) > 8 else train_vid
            test_ids = roberta[9] if len(roberta) > 9 else test_vid
            valid_ids = roberta[10] if len(roberta) > 10 else []
        keys = self._select_feature_keys(train_vid, test_vid, train_ids, test_ids, valid_ids)

        dialogues = []
        n_speakers = 1
        for key in keys:
            if key not in video_labels or key not in roberta1:
                continue
            labels = np.asarray(video_labels[key], dtype=np.int64)
            length = len(labels)
            speaker_ids, speaker_count = _speaker_ids_from_feature_speakers(video_speakers.get(key, []))
            n_speakers = max(n_speakers, speaker_count)
            speaker_ids = np.pad(speaker_ids[:length], (0, max(0, length - len(speaker_ids))), constant_values=0)

            text_layers = [
                _align_rows(roberta1[key], length),
                _align_rows(roberta2[key], length),
                _align_rows(roberta3[key], length),
                _align_rows(roberta4[key], length),
            ]
            x_text = np.mean(text_layers, axis=0).astype(np.float32)
            x_audio = _align_rows(video_audio[key], length, self.audio_dim)
            x_visual = _align_rows(video_visual[key], length, self.visual_dim)
            sentences = _safe_list(video_sentence.get(key, []), length)
            text_len = np.asarray([len(_tokenize(sentence)) for sentence in sentences], dtype=np.int64)

            dialogues.append(
                {
                    "dialogue_id": str(key),
                    "utterance_id": np.arange(length, dtype=np.int64),
                    "speakers": speaker_ids.astype(np.int64),
                    "labels": labels,
                    "x_text": x_text,
                    "x_audio": x_audio,
                    "x_visual": x_visual,
                    "text_len": text_len,
                    "modality_mask": np.ones((length, 3), dtype=np.float32),
                    "conflict_label": np.zeros(length, dtype=np.float32),
                    "conflict_source": np.zeros(length, dtype=np.int64),
                    "severity": np.zeros(length, dtype=np.float32),
                    "conflict_type": ["clean"] * length,
                }
            )
        return dialogues, n_speakers

    def _csv_path(self):
        names = {
            "train": "train_sent_emo.csv",
            "dev": "dev_sent_emo.csv",
            "valid": "dev_sent_emo.csv",
            "validation": "dev_sent_emo.csv",
            "test": "test_sent_emo.csv",
        }
        return self.dataset_root / names[self.split]

    def _load_raw_text_dialogues(self):
        csv_path = self._csv_path()
        if not csv_path.exists():
            raise FileNotFoundError(f"MELD raw CSV not found: {csv_path}")
        try:
            df = pd.read_csv(csv_path, encoding="cp1252")
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding="latin1")
        df = df.sort_values(["Dialogue_ID", "Utterance_ID"])

        if self.speaker_map is None:
            speakers = sorted(str(x) for x in df["Speaker"].fillna("unknown").unique())
            self.speaker_map = {speaker: idx for idx, speaker in enumerate(speakers)}

        dialogues = []
        for dialogue_id, group in df.groupby("Dialogue_ID", sort=True):
            group = group.sort_values("Utterance_ID")
            utterances = group["Utterance"].fillna("").astype(str).tolist()
            labels = np.asarray(
                [MELD_EMOTION_TO_ID[str(x).strip().lower()] for x in group["Emotion"].tolist()],
                dtype=np.int64,
            )
            speaker_ids = np.asarray(
                [self.speaker_map.get(str(x), 0) for x in group["Speaker"].fillna("unknown").tolist()],
                dtype=np.int64,
            )
            text_len = np.asarray([len(_tokenize(text)) for text in utterances], dtype=np.int64)
            x_text = hashed_text_features(utterances, self.text_dim)
            x_audio = np.zeros((len(group), self.audio_dim), dtype=np.float32)
            x_visual = np.zeros((len(group), self.visual_dim), dtype=np.float32)

            for row_idx, (_, row) in enumerate(group.iterrows()):
                duration = _duration_seconds(row.get("StartTime", 0.0), row.get("EndTime", 0.0))
                text = str(row.get("Utterance", ""))
                punctuation = sum(1 for char in text if char in "!?")
                speaker_hash = (_stable_hash(row.get("Speaker", "")) % 997) / 997.0
                x_audio[row_idx, 0:5] = np.asarray(
                    [
                        duration / 10.0,
                        min(text_len[row_idx], 80) / 80.0,
                        punctuation / 5.0,
                        speaker_hash,
                        (row_idx + 1) / max(len(group), 1),
                    ],
                    dtype=np.float32,
                )
                x_visual[row_idx, 0:5] = np.asarray(
                    [
                        float(row.get("Season", 0) or 0) / 10.0,
                        float(row.get("Episode", 0) or 0) / 100.0,
                        speaker_hash,
                        duration / 10.0,
                        math.sin(row_idx + 1),
                    ],
                    dtype=np.float32,
                )

            dialogues.append(
                {
                    "dialogue_id": f"{self.split}_dia{dialogue_id}",
                    "utterance_id": group["Utterance_ID"].to_numpy(dtype=np.int64),
                    "speakers": speaker_ids,
                    "labels": labels,
                    "x_text": x_text,
                    "x_audio": x_audio,
                    "x_visual": x_visual,
                    "text_len": text_len,
                    "modality_mask": np.ones((len(group), 3), dtype=np.float32),
                    "conflict_label": np.zeros(len(group), dtype=np.float32),
                    "conflict_source": np.zeros(len(group), dtype=np.int64),
                    "severity": np.zeros(len(group), dtype=np.float32),
                    "conflict_type": ["clean"] * len(group),
                }
            )
        return dialogues, max(len(self.speaker_map), 1)

    def __len__(self):
        return len(self.dialogues)

    def _tensorize(self, dialogue):
        length = len(dialogue["labels"])
        target_emotion_label = _int_field(dialogue, "target_emotion_label", length, -1)
        if np.all(target_emotion_label < 0):
            target_emotion_label = np.asarray(dialogue["labels"], dtype=np.int64)
        return {
            "dialogue_id": dialogue["dialogue_id"],
            "utterance_id": torch.as_tensor(dialogue["utterance_id"], dtype=torch.long),
            "speaker": torch.as_tensor(dialogue["speakers"], dtype=torch.long),
            "label": torch.as_tensor(dialogue["labels"], dtype=torch.long),
            "x_t": torch.as_tensor(dialogue["x_text"], dtype=torch.float32),
            "x_a": torch.as_tensor(dialogue["x_audio"], dtype=torch.float32),
            "x_v": torch.as_tensor(dialogue["x_visual"], dtype=torch.float32),
            "modality_mask": torch.as_tensor(dialogue["modality_mask"], dtype=torch.float32),
            "conflict_label": torch.as_tensor(dialogue["conflict_label"], dtype=torch.float32),
            "conflict_source": torch.as_tensor(dialogue["conflict_source"], dtype=torch.long),
            "severity": torch.as_tensor(dialogue["severity"], dtype=torch.float32),
            "conflict_type": list(dialogue["conflict_type"]),
            "split": _list_field(dialogue, "split", length, self.split),
            "intervention_family": _list_field(dialogue, "intervention_family", length, "clean"),
            "source_modality": _list_field(dialogue, "source_modality", length, "none"),
            "random_seed": torch.as_tensor(_int_field(dialogue, "random_seed", length, -1), dtype=torch.long),
            "target_emotion_label": torch.as_tensor(target_emotion_label, dtype=torch.long),
            "donor_dialogue_id": _list_field(dialogue, "donor_dialogue_id", length, ""),
            "donor_utterance_id": torch.as_tensor(
                _int_field(dialogue, "donor_utterance_id", length, -1), dtype=torch.long
            ),
            "donor_split": _list_field(dialogue, "donor_split", length, ""),
            "donor_emotion_label": torch.as_tensor(
                _int_field(dialogue, "donor_emotion_label", length, -1), dtype=torch.long
            ),
            "same_dialogue": torch.as_tensor(_int_field(dialogue, "same_dialogue", length, -1), dtype=torch.long),
            "same_speaker": torch.as_tensor(_int_field(dialogue, "same_speaker", length, -1), dtype=torch.long),
            "dialogue_relation": _list_field(dialogue, "dialogue_relation", length, "no_donor"),
            "speaker_relation": _list_field(dialogue, "speaker_relation", length, "no_donor"),
            "donor_trace": [_json_trace(value) for value in _list_field(dialogue, "donor_trace", length, [])],
        }

    def __getitem__(self, index):
        clean_np = _copy_dialogue(self.dialogues[index])
        clean = self._tensorize(clean_np)
        if not self.use_conflict:
            return clean
        conflict_np = self.augmenter.make_conflict_view(self.dialogues[index])
        return {"clean": clean, "conflict": self._tensorize(conflict_np)}

    def collate_fn(self, batch):
        return collate_cast_batch(batch, self.n_speakers)


def pad_dialogues(dialogues, n_speakers):
    batch_size = len(dialogues)
    max_len = max(item["label"].numel() for item in dialogues)
    d_text = dialogues[0]["x_t"].shape[-1]
    d_audio = dialogues[0]["x_a"].shape[-1]
    d_visual = dialogues[0]["x_v"].shape[-1]

    x_t = torch.zeros(batch_size, max_len, d_text, dtype=torch.float32)
    x_a = torch.zeros(batch_size, max_len, d_audio, dtype=torch.float32)
    x_v = torch.zeros(batch_size, max_len, d_visual, dtype=torch.float32)
    speaker = torch.zeros(batch_size, max_len, dtype=torch.long)
    qmask = torch.zeros(batch_size, max_len, n_speakers, dtype=torch.float32)
    label = torch.full((batch_size, max_len), -100, dtype=torch.long)
    utt_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)
    utterance_id = torch.full((batch_size, max_len), -1, dtype=torch.long)
    modality_mask = torch.zeros(batch_size, max_len, 3, dtype=torch.float32)
    conflict_label = torch.zeros(batch_size, max_len, dtype=torch.float32)
    conflict_source = torch.zeros(batch_size, max_len, dtype=torch.long)
    severity = torch.zeros(batch_size, max_len, dtype=torch.float32)
    random_seed = torch.full((batch_size, max_len), -1, dtype=torch.long)
    target_emotion_label = torch.full((batch_size, max_len), -1, dtype=torch.long)
    donor_utterance_id = torch.full((batch_size, max_len), -1, dtype=torch.long)
    donor_emotion_label = torch.full((batch_size, max_len), -1, dtype=torch.long)
    same_dialogue = torch.full((batch_size, max_len), -1, dtype=torch.long)
    same_speaker = torch.full((batch_size, max_len), -1, dtype=torch.long)
    dialogue_id = []
    conflict_type = []
    split = []
    intervention_family = []
    source_modality = []
    donor_dialogue_id = []
    donor_split = []
    dialogue_relation = []
    speaker_relation = []
    donor_trace = []

    for row, item in enumerate(dialogues):
        length = item["label"].numel()
        x_t[row, :length] = item["x_t"]
        x_a[row, :length] = item["x_a"]
        x_v[row, :length] = item["x_v"]
        speaker[row, :length] = item["speaker"].clamp(min=0, max=n_speakers - 1)
        qmask[row, torch.arange(length), speaker[row, :length]] = 1.0
        label[row, :length] = item["label"]
        utt_mask[row, :length] = True
        utterance_id[row, :length] = item["utterance_id"]
        modality_mask[row, :length] = item["modality_mask"]
        conflict_label[row, :length] = item["conflict_label"]
        conflict_source[row, :length] = item["conflict_source"]
        severity[row, :length] = item["severity"]
        random_seed[row, :length] = item["random_seed"]
        target_emotion_label[row, :length] = item["target_emotion_label"]
        donor_utterance_id[row, :length] = item["donor_utterance_id"]
        donor_emotion_label[row, :length] = item["donor_emotion_label"]
        same_dialogue[row, :length] = item["same_dialogue"]
        same_speaker[row, :length] = item["same_speaker"]
        dialogue_id.append(item["dialogue_id"])
        padded_types = list(item["conflict_type"]) + ["pad"] * (max_len - length)
        conflict_type.append(padded_types[:max_len])
        for key, default, output in [
            ("split", "pad", split),
            ("intervention_family", "pad", intervention_family),
            ("source_modality", "none", source_modality),
            ("donor_dialogue_id", "", donor_dialogue_id),
            ("donor_split", "", donor_split),
            ("dialogue_relation", "no_donor", dialogue_relation),
            ("speaker_relation", "no_donor", speaker_relation),
            ("donor_trace", "[]", donor_trace),
        ]:
            values = list(item[key]) + [default] * (max_len - length)
            output.append(values[:max_len])

    quality = torch.stack(
        [
            torch.log1p(torch.linalg.norm(x_t, dim=-1)),
            torch.log1p(torch.linalg.norm(x_a, dim=-1)),
            torch.log1p(torch.linalg.norm(x_v, dim=-1)),
        ],
        dim=-1,
    )
    quality = quality * utt_mask.unsqueeze(-1).float()

    return {
        "x_t": x_t,
        "x_a": x_a,
        "x_v": x_v,
        "speaker": speaker,
        "qmask": qmask,
        "label": label,
        "utt_mask": utt_mask,
        "modality_mask": modality_mask,
        "quality": quality,
        "dialogue_id": dialogue_id,
        "utterance_id": utterance_id,
        "conflict_label": conflict_label,
        "conflict_source": conflict_source,
        "severity": severity,
        "conflict_type": conflict_type,
        "split": split,
        "intervention_family": intervention_family,
        "source_modality": source_modality,
        "random_seed": random_seed,
        "target_emotion_label": target_emotion_label,
        "donor_dialogue_id": donor_dialogue_id,
        "donor_utterance_id": donor_utterance_id,
        "donor_split": donor_split,
        "donor_emotion_label": donor_emotion_label,
        "same_dialogue": same_dialogue,
        "same_speaker": same_speaker,
        "dialogue_relation": dialogue_relation,
        "speaker_relation": speaker_relation,
        "donor_trace": donor_trace,
    }


def collate_cast_batch(batch, n_speakers):
    if batch and isinstance(batch[0], dict) and "clean" in batch[0]:
        return {
            "clean": pad_dialogues([item["clean"] for item in batch], n_speakers),
            "conflict": pad_dialogues([item["conflict"] for item in batch], n_speakers),
        }
    return pad_dialogues(batch, n_speakers)


def move_batch_to_device(batch, device):
    if isinstance(batch, dict) and "clean" in batch and "conflict" in batch:
        return {
            "clean": move_batch_to_device(batch["clean"], device),
            "conflict": move_batch_to_device(batch["conflict"], device),
        }
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def build_raw_speaker_map(dataset_root):
    root = Path(dataset_root)
    speakers = set()
    for name in ["train_sent_emo.csv", "dev_sent_emo.csv", "test_sent_emo.csv"]:
        path = root / name
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, encoding="cp1252", usecols=["Speaker"])
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin1", usecols=["Speaker"])
        speakers.update(str(x) for x in df["Speaker"].fillna("unknown").unique())
    return {speaker: idx for idx, speaker in enumerate(sorted(speakers))}


def build_meld_datasets(args, train_conflict=True, eval_conflict_types=None, eval_conflict_prob=1.0):
    speaker_map = build_raw_speaker_map(args.dataset_root)
    dataset_name = getattr(args, "Dataset", "MELD")
    common = dict(
        dataset_root=args.dataset_root,
        feature_pickle=args.feature_pickle,
        roberta_pickle=args.roberta_pickle,
        feature_mode=args.feature_mode,
        require_m3net_features=args.require_m3net_features,
        text_dim=args.raw_text_dim,
        audio_dim=args.raw_audio_dim,
        visual_dim=args.raw_visual_dim,
        speaker_map=speaker_map,
        dataset_name=dataset_name,
        seed=args.seed,
    )
    train = MELDCASTDataset(
        "train",
        use_conflict=train_conflict,
        conflict_types=args.conflict_types,
        conflict_prob=args.conflict_prob,
        conflict_severity=args.conflict_severity,
        **common,
    )
    dev = MELDCASTDataset("dev", use_conflict=False, **common)
    test = MELDCASTDataset("test", use_conflict=False, **common)

    stress_dev = None
    stress_test = None
    if eval_conflict_types:
        stress_dev = MELDCASTDataset(
            "dev",
            use_conflict=True,
            conflict_types=eval_conflict_types,
            conflict_prob=eval_conflict_prob,
            conflict_severity=args.conflict_severity,
            **common,
        )
        stress_test = MELDCASTDataset(
            "test",
            use_conflict=True,
            conflict_types=eval_conflict_types,
            conflict_prob=eval_conflict_prob,
            conflict_severity=args.conflict_severity,
            **common,
        )
    return train, dev, test, stress_dev, stress_test


def build_loader(dataset, batch_size, shuffle=False, num_workers=0, pin_memory=False):
    if dataset is None:
        return None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=dataset.collate_fn,
    )
