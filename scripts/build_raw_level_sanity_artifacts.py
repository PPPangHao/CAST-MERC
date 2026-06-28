import argparse
import csv
import json
import math
import random
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft
from sklearn.feature_extraction.text import TfidfVectorizer


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "supplemental"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt(value, digits=4):
    if value is None:
        return "N/A"
    return f"{float(value):.{digits}f}"


def cosine_distance(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(1.0 - np.dot(a, b) / denom)


def read_split_rows(dataset_root, split):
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
    rows = []
    with open(dataset_root / csv_name, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            did = int(row["Dialogue_ID"])
            uid = int(row["Utterance_ID"])
            media_path = dataset_root / media_dir / f"dia{did}_utt{uid}.mp4"
            if media_path.exists() and media_path.stat().st_size > 1024:
                rows.append(
                    {
                        "dialogue_id": did,
                        "utterance_id": uid,
                        "utterance": row["Utterance"],
                        "emotion": row["Emotion"],
                        "media_path": media_path,
                    }
                )
    return rows


def extract_wav(mp4_path, wav_path):
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(mp4_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            str(wav_path),
        ],
        check=True,
    )


def read_wav_float(path):
    sr, y = wavfile.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if np.issubdtype(y.dtype, np.integer):
        limit = float(np.iinfo(y.dtype).max)
        y = y.astype(np.float32) / max(limit, 1.0)
    else:
        y = y.astype(np.float32)
    return y, int(sr)


def log_spectral_summary(y, sr):
    if y.size == 0:
        return None
    _freqs, _times, zxx = stft(
        y,
        fs=sr,
        nperseg=min(400, max(32, len(y))),
        noverlap=min(240, max(0, len(y) // 4)),
        boundary=None,
    )
    power = np.square(np.abs(zxx)).astype(np.float32)
    if power.ndim != 2 or power.shape[1] == 0:
        return None
    band_edges = np.linspace(0, power.shape[0], 41).round().astype(int)
    bands = []
    for start, end in zip(band_edges[:-1], band_edges[1:]):
        end = max(end, start + 1)
        bands.append(power[start:end].mean(axis=0))
    band_power = np.stack(bands, axis=0)
    log_spec = 10.0 * np.log10(np.maximum(band_power, 1e-10))
    return np.concatenate([log_spec.mean(axis=1), log_spec.std(axis=1)]).astype(np.float32)


def add_snr_noise(y, snr_db, rng):
    signal_power = max(float(np.mean(np.square(y))), 1e-10)
    noise_power = signal_power / max(10.0 ** (float(snr_db) / 10.0), 1e-10)
    noise = rng.normal(0.0, math.sqrt(noise_power), size=y.shape).astype(np.float32)
    return (y + noise).astype(np.float32)


def truncate_audio(y, keep_fraction=0.5):
    y = np.asarray(y, dtype=np.float32).copy()
    keep = max(1, int(round(len(y) * keep_fraction)))
    y[keep:] = 0.0
    return y


def read_video_frames(mp4_path, max_frames=12):
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, total // max_frames) if total > 0 else 1
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames


def frame_grid_summary(frames):
    if not frames:
        return None
    vectors = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        vectors.append(resized.astype(np.float32).reshape(-1) / 255.0)
    stack = np.stack(vectors, axis=0)
    return np.concatenate([stack.mean(axis=0), stack.std(axis=0)]).astype(np.float32)


def occlude_frames(frames):
    out = []
    for frame in frames:
        copied = frame.copy()
        h, w = copied.shape[:2]
        y0, y1 = int(h * 0.25), int(h * 0.75)
        x0, x1 = int(w * 0.25), int(w * 0.75)
        copied[y0:y1, x0:x1] = 0
        out.append(copied)
    return out


def drop_frames(frames):
    return [frame for idx, frame in enumerate(frames) if idx % 2 == 0]


def words(text):
    return [item for item in str(text).replace("\t", " ").split() if item]


def delete_words(text, rng, drop_prob=0.25):
    tokens = words(text)
    if not tokens:
        return text
    kept = [token for token in tokens if rng.random() > drop_prob]
    return " ".join(kept or tokens[:1])


def substitute_words(text, rng, sub_prob=0.20):
    tokens = words(text)
    if not tokens:
        return text
    out = [("<unk>" if rng.random() < sub_prob else token) for token in tokens]
    return " ".join(out)


def summarize(values):
    values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not values:
        return {"n": 0, "mean": None, "std": None}
    return {"n": len(values), "mean": float(np.mean(values)), "std": float(np.std(values))}


def build_raw_sanity(dataset_root, split, sample_size, seed, max_frames):
    rows = read_split_rows(dataset_root, split)
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    sample = rows[:]
    rng.shuffle(sample)
    sample = sample[:sample_size]

    audio_noise = []
    audio_truncation = []
    visual_occlusion = []
    visual_frame_drop = []
    clean_texts = []
    deletion_texts = []
    substitution_texts = []
    mismatch_texts = []
    checked = []

    tmp_root = OUT / "raw_level_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        tmp = Path(tmp)
        for idx, row in enumerate(sample):
            item = {
                "dialogue_id": row["dialogue_id"],
                "utterance_id": row["utterance_id"],
                "media_path": str(row["media_path"]),
                "audio_ok": False,
                "visual_ok": False,
            }

            wav_path = tmp / f"sample_{idx:04d}.wav"
            try:
                extract_wav(row["media_path"], wav_path)
                y, sr = read_wav_float(wav_path)
                clean = log_spectral_summary(y, sr)
                noisy = log_spectral_summary(add_snr_noise(y, 10.0, np_rng), sr)
                truncated = log_spectral_summary(truncate_audio(y), sr)
                if clean is not None and noisy is not None and truncated is not None:
                    audio_noise.append(cosine_distance(clean, noisy))
                    audio_truncation.append(cosine_distance(clean, truncated))
                    item["audio_ok"] = True
            except Exception as exc:  # pragma: no cover - diagnostic artifact
                item["audio_error"] = str(exc)

            try:
                frames = read_video_frames(row["media_path"], max_frames=max_frames)
                clean_v = frame_grid_summary(frames)
                occ_v = frame_grid_summary(occlude_frames(frames))
                drop_v = frame_grid_summary(drop_frames(frames))
                if clean_v is not None and occ_v is not None and drop_v is not None:
                    visual_occlusion.append(cosine_distance(clean_v, occ_v))
                    visual_frame_drop.append(cosine_distance(clean_v, drop_v))
                    item["visual_ok"] = True
            except Exception as exc:  # pragma: no cover - diagnostic artifact
                item["visual_error"] = str(exc)

            clean_texts.append(row["utterance"])
            deletion_texts.append(delete_words(row["utterance"], rng))
            substitution_texts.append(substitute_words(row["utterance"], rng))
            candidates = [candidate for candidate in rows if candidate["emotion"] != row["emotion"]]
            mismatch_texts.append(rng.choice(candidates)["utterance"] if candidates else row["utterance"])
            checked.append(item)

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    text_matrix = vectorizer.fit_transform(clean_texts + deletion_texts + substitution_texts + mismatch_texts)
    n = len(clean_texts)
    clean_vec = text_matrix[:n]
    deletion_vec = text_matrix[n : 2 * n]
    substitution_vec = text_matrix[2 * n : 3 * n]
    mismatch_vec = text_matrix[3 * n : 4 * n]

    def sparse_cosine_distance(a, b):
        numerator = float(a.multiply(b).sum())
        denom = math.sqrt(float(a.multiply(a).sum()) * float(b.multiply(b).sum()))
        return 0.0 if denom <= 1e-12 else float(1.0 - numerator / denom)

    text_deletion = [sparse_cosine_distance(clean_vec[i], deletion_vec[i]) for i in range(n)]
    text_substitution = [sparse_cosine_distance(clean_vec[i], substitution_vec[i]) for i in range(n)]
    text_mismatch = [sparse_cosine_distance(clean_vec[i], mismatch_vec[i]) for i in range(n)]

    return {
        "note": (
            "This is a raw-level sanity check, not model-level raw re-extraction. "
            "Audio uses ffmpeg + scipy STFT log-spectral summaries, visual uses cv2 frame-grid summaries, "
            "and text uses character TF-IDF summaries because the repository does not include "
            "the original OpenFace/opensmile/RoBERTa-compatible feature extraction stack."
        ),
        "dataset_root": str(dataset_root),
        "split": split,
        "sample_size": len(sample),
        "raw_media_checked": checked,
        "dependencies": {
            "ffmpeg": "available",
            "librosa": "installed but not used because this environment cannot import Python _lzma through librosa's lazy dependency path",
            "cv2": "available",
            "torchaudio": "missing",
            "opensmile": "missing",
            "openface": "not found in repository",
        },
        "summary": {
            "audio_snr_10db_logspec_distance": summarize(audio_noise),
            "audio_truncation_logspec_distance": summarize(audio_truncation),
            "visual_center_occlusion_framegrid_distance": summarize(visual_occlusion),
            "visual_frame_drop_framegrid_distance": summarize(visual_frame_drop),
            "text_asr_deletion_tfidf_distance": summarize(text_deletion),
            "text_asr_substitution_tfidf_distance": summarize(text_substitution),
            "transcript_mismatch_tfidf_distance": summarize(text_mismatch),
        },
    }


def render_markdown(payload):
    lines = [
        "# Raw-Level Perturbation Sanity Check",
        "",
        payload["note"],
        "",
        f"Split: `{payload['split']}`. Sampled utterances: {payload['sample_size']}.",
        "",
        "## Dependency Check",
        "",
        "| Component | Status |",
        "|---|---|",
    ]
    for name, status in payload["dependencies"].items():
        lines.append(f"| {name} | {status} |")
    lines.extend(
        [
            "",
            "## Raw Perturbation Distances",
            "",
            "| Raw perturbation | Valid N | Mean cosine distance | Std |",
            "|---|---:|---:|---:|",
        ]
    )
    for name, item in payload["summary"].items():
        lines.append(f"| `{name}` | {item['n']} | {fmt(item['mean'])} | {fmt(item['std'])} |")
    audio_ok = sum(1 for item in payload["raw_media_checked"] if item.get("audio_ok"))
    visual_ok = sum(1 for item in payload["raw_media_checked"] if item.get("visual_ok"))
    lines.extend(
        [
            "",
            "## Scope",
            "",
            f"Audio decoded successfully for {audio_ok}/{payload['sample_size']} sampled MP4 files; visual frames decoded successfully for {visual_ok}/{payload['sample_size']}.",
            "These distances verify that the raw perturbations produce measurable media-level shifts. They do not provide W-F1 under re-extracted M3Net/CMERC features.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    global OUT
    parser = argparse.ArgumentParser(description="Build raw-level perturbation sanity-check artifacts.")
    parser.add_argument("--dataset-root", default=r"D:\LNNU\idea2\Dataset\MELD.Raw")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--sample-size", type=int, default=80)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--output-dir", default=str(OUT))
    args = parser.parse_args()
    OUT = Path(args.output_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    payload = build_raw_sanity(
        dataset_root=Path(args.dataset_root),
        split=args.split,
        sample_size=args.sample_size,
        seed=args.seed,
        max_frames=args.max_frames,
    )
    write_json(OUT / "raw_level_sanity.json", payload)
    write_text(OUT / "raw_level_sanity.md", render_markdown(payload))
    print(f"Wrote raw-level sanity artifacts to {OUT}")


if __name__ == "__main__":
    main()
