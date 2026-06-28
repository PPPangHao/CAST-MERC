import argparse
import gc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import eval_conflict_protocol as base_eval
from cast_data import build_loader, build_meld_datasets
from train_cast import apply_conflict_temperature, load_checkpoint


METHODS = {
    "M3Net": {
        "kind": "baseline",
        "model_kind": "m3net",
        "code_root": ".",
        "checkpoint": "runs/m3net_meld_seed67137_repro/best_m3net.pt",
        "temperature": 1.0,
        "gamma": 0.0,
    },
    "CMERC-BestF1": {
        "kind": "baseline",
        "model_kind": "cmerc",
        "code_root": "CMERC",
        "checkpoint": "CMERC/runs/cmerc_meld_official_seed67137/best_cmerc.pt",
        "temperature": 1.0,
        "gamma": 0.0,
    },
    "CAST strict": {
        "kind": "cast",
        "checkpoint": "runs/cast_m3net_robust_eta5_seed2026/best_cast.pt",
        "gamma": 0.0,
    },
    "CAST + CIR-damp": {
        "kind": "cast",
        "checkpoint": "runs/cast_m3net_robust_eta5_seed2026/best_cast.pt",
        "gamma": 0.3,
    },
}


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def fmt(value, digits=2):
    return "N/A" if value is None else f"{float(value):.{digits}f}"


def param_count(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def rss_mb(process):
    return process.memory_info().rss / (1024.0 * 1024.0)


def baseline_args(spec, batch_size, no_cuda):
    return SimpleNamespace(
        model_kind=spec["model_kind"],
        checkpoint=str(ROOT / spec["checkpoint"]),
        code_root=str(ROOT / spec["code_root"]),
        feature_pickle=str(ROOT / "MELD_features/MELD_features_raw1.pkl"),
        roberta_pickle=str(ROOT / "MELD_features/meld_features_roberta.pkl"),
        output_dir=str(ROOT / "runs/_efficiency_tmp"),
        protocols="clean",
        seen_conflicts="text_swap,audio_swap,visual_swap,dropout,noise",
        unseen_conflicts="emotion_opposite_swap,context,multi",
        stress_conflicts=None,
        conflict_prob=0.0,
        conflict_severity=0.5,
        seed=67137,
        batch_size=batch_size,
        num_workers=0,
        max_eval_batches=0,
        temperature=spec.get("temperature", 1.0),
        fit_temperature=False,
        temperature_split="dev",
        conflict_temp_gamma=spec.get("gamma", 0.0),
        no_cuda=no_cuda,
        strict_load=True,
        base_model=None,
        dropout=None,
        Dataset=None,
        modals=None,
        mm_fusion_mthd=None,
        graph_type=None,
        graph_construct=None,
        norm=None,
        windowp=None,
        windowf=None,
        num_L=None,
        num_K=None,
    )


def cast_args(state_args, batch_size, gamma, no_cuda):
    defaults = {
        "dataset_root": r"D:\LNNU\idea2\Dataset\MELD.Raw",
        "feature_pickle": str(ROOT / "MELD_features/MELD_features_raw1.pkl"),
        "roberta_pickle": str(ROOT / "MELD_features/meld_features_roberta.pkl"),
        "feature_mode": "m3net",
        "require_m3net_features": True,
        "raw_text_dim": 1024,
        "raw_audio_dim": 300,
        "raw_visual_dim": 342,
        "n_classes": 7,
        "batch_size": batch_size,
        "num_workers": 0,
        "seed": 2026,
        "conflict_severity": 0.5,
        "seen_eval_conflicts": "text_swap,audio_swap,visual_swap,dropout,noise",
        "unseen_eval_conflicts": "emotion_opposite_swap,context,multi",
        "abstain_threshold": 0.55,
        "request_threshold": 0.65,
        "conflict_temp_gamma": gamma,
        "no_cuda": no_cuda,
        "max_train_batches": 0,
        "max_eval_batches": 0,
    }
    merged = dict(defaults)
    merged.update(state_args or {})
    merged["batch_size"] = batch_size
    merged["num_workers"] = 0
    merged["no_cuda"] = no_cuda
    merged["conflict_temp_gamma"] = gamma
    merged["feature_mode"] = "m3net"
    merged["require_m3net_features"] = True
    return SimpleNamespace(**merged)


@torch.no_grad()
def benchmark_baseline(name, spec, args, device):
    process = psutil.Process()
    before_load = rss_mb(process)
    model, _, _ = base_eval.load_model(args, device)
    after_load = rss_mb(process)
    loader = base_eval.make_loader(args, "test", conflict_types=[], conflict_prob=0.0)
    total, trainable = param_count(model)
    batches = list(loader)
    warmup = min(2, len(batches))
    measured = min(args.measure_batches, max(1, len(batches) - warmup))
    for batch in batches[:warmup]:
        batch = base_eval.move_batch(batch, device)
        base_eval.forward_log_probs(model, batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    utterances = 0
    peak = rss_mb(process)
    for batch in batches[warmup : warmup + measured]:
        batch = base_eval.move_batch(batch, device)
        _, lengths = base_eval.forward_log_probs(model, batch)
        utterances += sum(lengths)
        peak = max(peak, rss_mb(process))
    if device.type == "cuda":
        torch.cuda.synchronize()
        cuda_peak_allocated = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        cuda_peak_reserved = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    else:
        cuda_peak_allocated = None
        cuda_peak_reserved = None
    elapsed = max(time.perf_counter() - start, 1e-9)
    del model, loader, batches
    gc.collect()
    return {
        "method": name,
        "params": total,
        "trainable_params": trainable,
        "params_m": total / 1e6,
        "batch_size": args.batch_size,
        "measure_batches": measured,
        "utterances": utterances,
        "latency_ms_per_batch": elapsed * 1000.0 / measured,
        "latency_ms_per_utterance": elapsed * 1000.0 / max(utterances, 1),
        "throughput_utt_per_s": utterances / elapsed,
        "rss_after_load_mb": after_load,
        "model_rss_delta_mb": max(0.0, after_load - before_load),
        "peak_rss_mb": peak,
        "cuda_peak_allocated_mb": cuda_peak_allocated,
        "cuda_peak_reserved_mb": cuda_peak_reserved,
        "device": str(device),
    }


@torch.no_grad()
def benchmark_cast(name, spec, batch_size, measure_batches, device, no_cuda):
    process = psutil.Process()
    before_load = rss_mb(process)
    model, state = load_checkpoint(str(ROOT / spec["checkpoint"]), device)
    after_load = rss_mb(process)
    args = cast_args(state.get("args", {}), batch_size, spec.get("gamma", 0.0), no_cuda)
    _, _, test_ds, _, _ = build_meld_datasets(args, train_conflict=False)
    loader = build_loader(test_ds, batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    total, trainable = param_count(model)
    batches = list(loader)
    warmup = min(2, len(batches))
    measured = min(measure_batches, max(1, len(batches) - warmup))
    for batch in batches[:warmup]:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(batch)
        apply_conflict_temperature(out, args)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    utterances = 0
    peak = rss_mb(process)
    for batch in batches[warmup : warmup + measured]:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out = model(batch)
        apply_conflict_temperature(out, args)
        utterances += int(batch["utt_mask"].sum().item())
        peak = max(peak, rss_mb(process))
    if device.type == "cuda":
        torch.cuda.synchronize()
        cuda_peak_allocated = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        cuda_peak_reserved = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)
    else:
        cuda_peak_allocated = None
        cuda_peak_reserved = None
    elapsed = max(time.perf_counter() - start, 1e-9)
    del model, loader, batches
    gc.collect()
    return {
        "method": name,
        "params": total,
        "trainable_params": trainable,
        "params_m": total / 1e6,
        "batch_size": batch_size,
        "measure_batches": measured,
        "utterances": utterances,
        "latency_ms_per_batch": elapsed * 1000.0 / measured,
        "latency_ms_per_utterance": elapsed * 1000.0 / max(utterances, 1),
        "throughput_utt_per_s": utterances / elapsed,
        "rss_after_load_mb": after_load,
        "model_rss_delta_mb": max(0.0, after_load - before_load),
        "peak_rss_mb": peak,
        "cuda_peak_allocated_mb": cuda_peak_allocated,
        "cuda_peak_reserved_mb": cuda_peak_reserved,
        "device": str(device),
    }


def build_markdown(rows):
    lines = [
        "# Efficiency Benchmark",
        "",
        "CPU RSS memory is approximate process resident memory measured with psutil. Latency/throughput are measured on clean MELD test batches after two warmup batches and exclude data loading from disk.",
        "",
        "| Method | Params M | Batch | Latency ms/batch | Latency ms/utt | Throughput utt/s | CUDA peak alloc MB | CUDA peak reserved MB | Peak RSS MB | Device |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {method} | {params} | {batch} | {batch_ms} | {utt_ms} | {thr} | {cuda_alloc} | {cuda_reserved} | {peak} | {device} |".format(
                method=row["method"],
                params=fmt(row["params_m"], 2),
                batch=row["batch_size"],
                batch_ms=fmt(row["latency_ms_per_batch"], 2),
                utt_ms=fmt(row["latency_ms_per_utterance"], 3),
                thr=fmt(row["throughput_utt_per_s"], 1),
                cuda_alloc=fmt(row.get("cuda_peak_allocated_mb"), 1),
                cuda_reserved=fmt(row.get("cuda_peak_reserved_mb"), 1),
                peak=fmt(row["peak_rss_mb"], 1),
                device=row["device"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="experiments/required")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--measure-batches", type=int, default=20)
    parser.add_argument("--no-cuda", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    rows = []
    for name, spec in METHODS.items():
        print(f"benchmark {name} on {device}")
        if spec["kind"] == "baseline":
            bargs = baseline_args(spec, args.batch_size, args.no_cuda)
            bargs.measure_batches = args.measure_batches
            rows.append(benchmark_baseline(name, spec, bargs, device))
        else:
            rows.append(benchmark_cast(name, spec, args.batch_size, args.measure_batches, device, args.no_cuda))
    out_dir = ROOT / args.output_dir
    write_json(out_dir / "efficiency_benchmark.json", {"rows": rows})
    write_text(out_dir / "efficiency_benchmark.md", build_markdown(rows))
    print(build_markdown(rows))


if __name__ == "__main__":
    main()
