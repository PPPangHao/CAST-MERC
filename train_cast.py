import argparse
import datetime as dt
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cast_data import (
    DEFAULT_SEEN_CONFLICTS,
    DEFAULT_UNSEEN_CONFLICTS,
    ID_TO_SOURCE,
    MELDCASTDataset,
    SOURCE_LABELS,
    build_loader,
    build_meld_datasets,
    build_raw_speaker_map,
    move_batch_to_device,
    parse_conflict_types,
)
from cast_metrics import paired_conflict_sensitivity, summarize_rows, write_json, write_jsonl
from model_cast import CASTMERC, CASTMERCConfig, build_cast_model_from_dataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def masked_ce(logits, labels, mask):
    classes = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, classes),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(labels.shape)
    return (loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def masked_weighted_ce(logits, labels, mask, class_weights=None):
    classes = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, classes),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(labels.shape)
    if class_weights is not None:
        safe_labels = labels.clamp_min(0)
        weights = class_weights.to(logits.device)[safe_labels] * mask.float()
    else:
        weights = mask.float()
    return (loss * weights).sum() / weights.sum().clamp_min(1.0)


def masked_bce(logits, targets, mask):
    loss = F.binary_cross_entropy_with_logits(logits, targets.float(), reduction="none")
    return (loss * mask.float()).sum() / mask.float().sum().clamp_min(1.0)


def compute_loss(model, batch, args):
    if "clean" in batch and "conflict" in batch:
        clean = batch["clean"]
        conflict = batch["conflict"]
    else:
        clean = batch
        conflict = None

    out_clean = model(clean, mode="clean")
    mask = clean["utt_mask"]
    y = clean["label"]

    loss_clean = masked_ce(out_clean["logits"], y, mask)
    loss_uni = sum(masked_ce(out_clean["unimodal_logits"][m], y, mask) for m in ["t", "a", "v"]) / 3.0
    loss_cal = masked_ce(out_clean["logits_cal"], y, mask)
    zeros = torch.zeros_like(clean["conflict_label"])
    source_none = torch.zeros_like(clean["conflict_source"])
    source_weights = torch.tensor(
        [args.source_none_weight, 1.0, 1.0, 1.0, args.source_context_weight, args.source_multi_weight],
        device=out_clean["source_logits"].device,
    )
    loss_conflict_head = args.clean_conflict_weight * masked_bce(out_clean["conflict_logit"], zeros, mask)
    if args.no_source_head:
        loss_source = torch.zeros((), device=loss_clean.device)
    else:
        loss_source = args.clean_source_weight * masked_weighted_ce(
            out_clean["source_logits"],
            source_none,
            mask,
            source_weights,
        )
    loss_conf_cls = torch.zeros((), device=loss_clean.device)
    loss_risk = torch.zeros((), device=loss_clean.device)
    loss_mono = torch.zeros((), device=loss_clean.device)
    loss_cir = torch.zeros((), device=loss_clean.device)

    if conflict is not None:
        out_conf = model(conflict, mode="conflict")
        c_mask = conflict["utt_mask"]
        c_y = conflict["label"]
        loss_conf_cls = masked_ce(out_conf["logits"], c_y, c_mask)
        loss_cal = loss_cal + args.beta * masked_ce(out_conf["logits_cal"], c_y, c_mask)
        loss_conflict_head = loss_conflict_head + masked_bce(
            out_conf["conflict_logit"],
            conflict["conflict_label"],
            c_mask,
        )
        if not args.no_source_head:
            loss_source = loss_source + masked_weighted_ce(
                out_conf["source_logits"],
                conflict["conflict_source"],
                c_mask,
                source_weights,
            )

        p_conf = torch.softmax(out_conf["logits"], dim=-1)
        safe_y = c_y.clamp_min(0)
        p_y_conf = p_conf.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
        risk_target = (1.0 - p_y_conf.detach()).clamp(0.0, 1.0)
        if not args.no_risk_head:
            loss_risk = masked_bce(out_conf["risk_logit"], risk_target, c_mask)

        p_clean = torch.softmax(out_clean["logits"], dim=-1)
        p_y_clean = p_clean.gather(-1, y.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        mono = torch.relu(p_y_conf - p_y_clean + args.mono_margin)
        loss_mono = (mono * c_mask.float()).sum() / c_mask.float().sum().clamp_min(1.0)

        p_clean_cal = torch.softmax(out_clean["logits_cal"], dim=-1)
        p_conf_cal = torch.softmax(out_conf["logits_cal"], dim=-1)
        clean_conf = p_clean_cal.max(dim=-1).values.detach()
        conf_conf = p_conf_cal.max(dim=-1).values
        conflict_mask = c_mask.float()
        if "conflict_label" in conflict:
            conflict_mask = conflict_mask * conflict["conflict_label"].float()
        cir_penalty = torch.relu(conf_conf - clean_conf + args.cir_margin)
        loss_cir = (cir_penalty * conflict_mask).sum() / conflict_mask.sum().clamp_min(1.0)

    loss = (
        loss_clean
        + args.beta * loss_conf_cls
        + args.lambda_uni * loss_uni
        + args.lambda_conf * loss_conflict_head
        + args.lambda_src * loss_source
        + args.lambda_risk * loss_risk
        + args.lambda_mono * loss_mono
        + args.lambda_cir * loss_cir
        + args.lambda_cal * loss_cal
    )

    parts = {
        "loss": loss.detach().item(),
        "clean": loss_clean.detach().item(),
        "conf_cls": loss_conf_cls.detach().item(),
        "uni": loss_uni.detach().item(),
        "conflict": loss_conflict_head.detach().item(),
        "source": loss_source.detach().item(),
        "risk": loss_risk.detach().item(),
        "mono": loss_mono.detach().item(),
        "cir": loss_cir.detach().item(),
        "cal": loss_cal.detach().item(),
    }
    return loss, parts


def train_one_epoch(model, loader, optimizer, device, args):
    model.train()
    totals = {}
    steps = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = compute_loss(model, batch, args)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        for key, value in parts.items():
            totals[key] = totals.get(key, 0.0) + value
        steps += 1
        if args.max_train_batches and steps >= args.max_train_batches:
            break
    return {key: value / max(steps, 1) for key, value in totals.items()}


def apply_conflict_temperature(out, args):
    gamma = getattr(args, "conflict_temp_gamma", 0.0)
    if not gamma:
        return out
    adjusted = dict(out)
    scale = 1.0 + float(gamma) * out["conflict_score"].unsqueeze(-1).detach()
    adjusted["logits_cal"] = out["logits_cal"] / scale.clamp_min(1.0)
    adjusted["prob_cal"] = torch.softmax(adjusted["logits_cal"], dim=-1)
    return adjusted


def _rows_from_batch(batch, out, abstain_threshold=0.5, request_threshold=0.5):
    prob = out["prob"].detach().cpu().numpy()
    prob_cal = out["prob_cal"].detach().cpu().numpy()
    logits_cal = out["logits_cal"].detach().cpu().numpy()
    pred = prob_cal.argmax(axis=-1)
    confidence = prob.max(axis=-1)
    confidence_cal = prob_cal.max(axis=-1)
    risk = out["risk"].detach().cpu().numpy()
    alpha = out["alpha"].detach().cpu().numpy()
    conflict_score = out["conflict_score"].detach().cpu().numpy()
    source_prob = F.softmax(out["source_logits"], dim=-1).detach().cpu().numpy()
    source_pred = source_prob.argmax(axis=-1)
    source_confidence = source_prob.max(axis=-1)

    labels = batch["label"].detach().cpu().numpy()
    mask = batch["utt_mask"].detach().cpu().numpy().astype(bool)
    utterance_ids = batch["utterance_id"].detach().cpu().numpy()
    conflict_label = batch["conflict_label"].detach().cpu().numpy().astype(int)
    conflict_source = batch["conflict_source"].detach().cpu().numpy().astype(int)
    severity = batch["severity"].detach().cpu().numpy()
    random_seed = batch.get("random_seed")
    target_emotion_label = batch.get("target_emotion_label")
    donor_utterance_id = batch.get("donor_utterance_id")
    donor_emotion_label = batch.get("donor_emotion_label")
    same_dialogue = batch.get("same_dialogue")
    same_speaker = batch.get("same_speaker")
    random_seed = random_seed.detach().cpu().numpy().astype(int) if random_seed is not None else None
    target_emotion_label = (
        target_emotion_label.detach().cpu().numpy().astype(int) if target_emotion_label is not None else None
    )
    donor_utterance_id = donor_utterance_id.detach().cpu().numpy().astype(int) if donor_utterance_id is not None else None
    donor_emotion_label = (
        donor_emotion_label.detach().cpu().numpy().astype(int) if donor_emotion_label is not None else None
    )
    same_dialogue = same_dialogue.detach().cpu().numpy().astype(int) if same_dialogue is not None else None
    same_speaker = same_speaker.detach().cpu().numpy().astype(int) if same_speaker is not None else None

    rows = []
    for bidx, dialogue_id in enumerate(batch["dialogue_id"]):
        for tidx in np.where(mask[bidx])[0]:
            source_pred_id = int(source_pred[bidx, tidx])
            decision = "predict"
            if risk[bidx, tidx] >= abstain_threshold:
                decision = "abstain"
            elif conflict_score[bidx, tidx] >= request_threshold and source_pred_id > 0:
                decision = "request_more_modality"
            row = {
                "dialogue_id": str(dialogue_id),
                "utterance_id": int(utterance_ids[bidx, tidx]),
                "label": int(labels[bidx, tidx]),
                "pred": int(pred[bidx, tidx]),
                "correct": int(pred[bidx, tidx] == labels[bidx, tidx]),
                "prob": [float(x) for x in prob[bidx, tidx].tolist()],
                "prob_cal": [float(x) for x in prob_cal[bidx, tidx].tolist()],
                "logits_cal": [float(x) for x in logits_cal[bidx, tidx].tolist()],
                "confidence": float(confidence[bidx, tidx]),
                "confidence_cal": float(confidence_cal[bidx, tidx]),
                "risk": float(risk[bidx, tidx]),
                "alpha_text": float(alpha[bidx, tidx, 0]),
                "alpha_audio": float(alpha[bidx, tidx, 1]),
                "alpha_visual": float(alpha[bidx, tidx, 2]),
                "conflict_score": float(conflict_score[bidx, tidx]),
                "conflict_label": int(conflict_label[bidx, tidx]),
                "source_pred_id": source_pred_id,
                "source_pred": ID_TO_SOURCE.get(source_pred_id, str(source_pred_id)),
                "source_prob": [float(x) for x in source_prob[bidx, tidx].tolist()],
                "source_confidence": float(source_confidence[bidx, tidx]),
                "source_gold_id": int(conflict_source[bidx, tidx]),
                "source_gold": ID_TO_SOURCE.get(int(conflict_source[bidx, tidx]), str(conflict_source[bidx, tidx])),
                "conflict_type": batch["conflict_type"][bidx][tidx],
                "severity": float(severity[bidx, tidx]),
                "selective_decision": decision,
            }
            if "split" in batch:
                trace_text = batch.get("donor_trace", [["[]"]])[bidx][tidx]
                try:
                    trace = json.loads(trace_text) if trace_text else []
                except json.JSONDecodeError:
                    trace = []
                row.update(
                    {
                        "split": batch["split"][bidx][tidx],
                        "intervention_family": batch["intervention_family"][bidx][tidx],
                        "source_modality": batch["source_modality"][bidx][tidx],
                        "random_seed": int(random_seed[bidx, tidx]) if random_seed is not None else None,
                        "target_emotion_label": int(target_emotion_label[bidx, tidx])
                        if target_emotion_label is not None
                        else int(labels[bidx, tidx]),
                        "donor_dialogue_id": batch["donor_dialogue_id"][bidx][tidx],
                        "donor_utterance_id": int(donor_utterance_id[bidx, tidx])
                        if donor_utterance_id is not None
                        else -1,
                        "donor_split": batch["donor_split"][bidx][tidx],
                        "donor_emotion_label": int(donor_emotion_label[bidx, tidx])
                        if donor_emotion_label is not None
                        else -1,
                        "same_dialogue": bool(same_dialogue[bidx, tidx])
                        if same_dialogue is not None and same_dialogue[bidx, tidx] >= 0
                        else None,
                        "same_speaker": bool(same_speaker[bidx, tidx])
                        if same_speaker is not None and same_speaker[bidx, tidx] >= 0
                        else None,
                        "dialogue_relation": batch["dialogue_relation"][bidx][tidx],
                        "speaker_relation": batch["speaker_relation"][bidx][tidx],
                        "donor_trace": trace,
                    }
                )
            rows.append(row)
    return rows


@torch.no_grad()
def evaluate(model, loader, device, args, view="auto"):
    model.eval()
    rows = []
    steps = 0
    for batch in loader:
        if isinstance(batch, dict) and "clean" in batch and "conflict" in batch:
            selected = batch["conflict"] if view == "conflict" else batch["clean"]
        else:
            selected = batch
        selected = move_batch_to_device(selected, device)
        out = model(selected, mode=view)
        out = apply_conflict_temperature(out, args)
        rows.extend(
            _rows_from_batch(
                selected,
                out,
                abstain_threshold=args.abstain_threshold,
                request_threshold=args.request_threshold,
            )
        )
        steps += 1
        if args.max_eval_batches and steps >= args.max_eval_batches:
            break
    return rows, summarize_rows(rows, n_classes=args.n_classes)


def save_checkpoint(path, model, args, epoch, score, dataset):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": model.config.to_dict(),
            "args": vars(args),
            "epoch": epoch,
            "score": score,
            "feature_mode": dataset.effective_feature_mode,
        },
        path,
    )


def selection_score(clean_report, stress_report, args):
    clean_wf1 = clean_report.get("w_f1_all") or 0.0
    if args.selection_metric == "clean":
        return clean_wf1
    stress_wf1 = stress_report.get("w_f1_all") if stress_report else 0.0
    source_acc = 0.0
    if stress_report:
        source_acc = stress_report.get("conflict", {}).get("source_accuracy") or 0.0
    ece = clean_report.get("calibration", {}).get("ece_cal") or 0.0
    cir = 0.0
    if stress_report:
        cir = stress_report.get("conflict_sensitivity", {}).get("cir") or 0.0
    return (
        clean_wf1
        + args.selection_conflict_weight * stress_wf1
        + args.selection_source_weight * source_acc
        - args.selection_ece_weight * ece * 100.0
        - args.selection_cir_weight * cir * 100.0
    )


def load_checkpoint(path, device):
    state = torch.load(path, map_location=device)
    config = CASTMERCConfig(**state["config"])
    model = CASTMERC(config)
    model.load_state_dict(state["model_state"])
    model.to(device)
    return model, state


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


def make_stress_loader(args, split, conflict_types, batch_size=None, manifest_path=None):
    speaker_map = build_raw_speaker_map(args.dataset_root)
    dataset = MELDCASTDataset(
        split,
        dataset_root=args.dataset_root,
        feature_pickle=args.feature_pickle,
        roberta_pickle=args.roberta_pickle,
        feature_mode=args.feature_mode,
        require_m3net_features=args.require_m3net_features,
        text_dim=args.raw_text_dim,
        audio_dim=args.raw_audio_dim,
        visual_dim=args.raw_visual_dim,
        speaker_map=speaker_map,
        dataset_name=getattr(args, "Dataset", "MELD"),
        use_conflict=True,
        conflict_types=conflict_types,
        conflict_prob=1.0,
        conflict_severity=args.conflict_severity,
        seed=args.seed + 777,
        manifest_path=manifest_path,
    )
    return build_loader(
        dataset,
        batch_size=batch_size or args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available() and not args.no_cuda,
    )


def run_final_evaluations(model, test_loader, args, device, output_dir):
    output_dir = Path(output_dir)
    rows, report = evaluate(model, test_loader, device, args)
    write_jsonl(output_dir / "test_clean.jsonl", rows)
    write_json(output_dir / "test_clean_report.json", report)
    print(f"test clean W-F1={report.get('w_f1_all')} ECE={report.get('calibration', {}).get('ece_cal')}")

    stress_sets = {
        "seen": parse_conflict_types(args.seen_eval_conflicts),
        "unseen": parse_conflict_types(args.unseen_eval_conflicts),
    }
    emitted_manifest = []
    for name, conflict_types in stress_sets.items():
        if not conflict_types:
            continue
        stress_loader = make_stress_loader(
            args,
            "test",
            conflict_types,
            manifest_path=args.manifest if name == "unseen" else None,
        )
        clean_rows, _ = evaluate(model, stress_loader, device, args, view="clean")
        conflict_rows, stress_report = evaluate(model, stress_loader, device, args, view="conflict")
        sensitivity = paired_conflict_sensitivity(
            [row["confidence_cal"] for row in clean_rows],
            [row["confidence_cal"] for row in conflict_rows],
            [row["conflict_score"] for row in clean_rows],
            [row["conflict_score"] for row in conflict_rows],
        )
        stress_report["conflict_sensitivity"] = sensitivity
        write_jsonl(output_dir / f"test_{name}_conflict.jsonl", conflict_rows)
        write_json(output_dir / f"test_{name}_conflict_report.json", stress_report)
        if name == "unseen" and args.emit_manifest:
            emitted_manifest.extend(manifest_rows_from_predictions(conflict_rows))
        print(
            f"test {name} conflict W-F1={stress_report.get('w_f1_all')} "
            f"source_acc={stress_report.get('conflict', {}).get('source_accuracy')} "
            f"CIR={sensitivity.get('cir')}"
        )
    if args.emit_manifest:
        write_jsonl(args.emit_manifest, emitted_manifest)
        print(f"manifest: wrote {len(emitted_manifest)} unseen rows to {args.emit_manifest}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train CAST-MERC.")
    parser.add_argument("--Dataset", default="MELD", choices=["MELD", "IEMOCAP"])
    parser.add_argument("--dataset_root", default=r"D:\LNNU\idea2\Dataset\MELD.Raw")
    parser.add_argument("--feature_pickle", default="MELD_features/MELD_features_raw1.pkl")
    parser.add_argument("--roberta_pickle", default="MELD_features/meld_features_roberta.pkl")
    parser.add_argument("--feature_mode", default="auto", choices=["auto", "m3net", "raw_text"])
    parser.add_argument("--require_m3net_features", action="store_true")
    parser.add_argument("--raw_text_dim", type=int, default=1024)
    parser.add_argument("--raw_audio_dim", type=int, default=300)
    parser.add_argument("--raw_visual_dim", type=int, default=342)
    parser.add_argument("--n_classes", type=int, default=7)

    parser.add_argument("--stage", default="cast", choices=["clean", "cast"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=3e-5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--d_common", type=int, default=256)
    parser.add_argument("--d_evidence", type=int, default=128)
    parser.add_argument("--router_eta", type=float, default=0.5)
    parser.add_argument("--no_router", action="store_true")
    parser.add_argument("--no_ccts", action="store_true")
    parser.add_argument("--no_source_head", action="store_true")
    parser.add_argument("--no_risk_head", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=5.0)

    parser.add_argument("--conflict_types", default=",".join(DEFAULT_SEEN_CONFLICTS))
    parser.add_argument("--seen_eval_conflicts", default=",".join(DEFAULT_SEEN_CONFLICTS))
    parser.add_argument("--unseen_eval_conflicts", default=",".join(DEFAULT_UNSEEN_CONFLICTS))
    parser.add_argument("--conflict_prob", type=float, default=0.5)
    parser.add_argument("--conflict_severity", type=float, default=0.5)

    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--lambda_uni", type=float, default=0.3)
    parser.add_argument("--lambda_conf", type=float, default=0.5)
    parser.add_argument("--lambda_src", type=float, default=0.5)
    parser.add_argument("--lambda_risk", type=float, default=0.3)
    parser.add_argument("--lambda_mono", type=float, default=0.1)
    parser.add_argument("--lambda_cir", type=float, default=0.0)
    parser.add_argument("--lambda_cal", type=float, default=0.05)
    parser.add_argument("--mono_margin", type=float, default=0.05)
    parser.add_argument("--cir_margin", type=float, default=0.0)
    parser.add_argument("--clean_conflict_weight", type=float, default=0.2)
    parser.add_argument("--clean_source_weight", type=float, default=0.05)
    parser.add_argument("--source_none_weight", type=float, default=0.2)
    parser.add_argument("--source_context_weight", type=float, default=1.0)
    parser.add_argument("--source_multi_weight", type=float, default=1.0)
    parser.add_argument("--abstain_threshold", type=float, default=0.55)
    parser.add_argument("--request_threshold", type=float, default=0.65)
    parser.add_argument("--conflict_temp_gamma", type=float, default=0.0)
    parser.add_argument("--selection_metric", default="clean", choices=["clean", "robust"])
    parser.add_argument("--selection_conflict_weight", type=float, default=0.3)
    parser.add_argument("--selection_source_weight", type=float, default=0.05)
    parser.add_argument("--selection_ece_weight", type=float, default=0.2)
    parser.add_argument("--selection_cir_weight", type=float, default=0.0)

    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--emit_manifest", "--emit-manifest", dest="emit_manifest", default=None)
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    parser.add_argument("--seed", type=int, default=67137)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.d_common % 2 != 0:
        raise ValueError("--d_common must be even because bidirectional GRU uses d_common // 2")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    if args.output_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = str(Path("runs") / f"cast_meld_{args.stage}_{stamp}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_only:
        if not args.checkpoint:
            raise ValueError("--eval_only requires --checkpoint")
        model, state = load_checkpoint(args.checkpoint, device)
        args_from_ckpt = state.get("args", {})
        for key in ["Dataset", "d_common", "d_evidence", "n_classes", "raw_text_dim", "raw_audio_dim", "raw_visual_dim"]:
            if key in args_from_ckpt:
                setattr(args, key, args_from_ckpt[key])
        _, _, test_ds, _, _ = build_meld_datasets(args, train_conflict=False)
        test_loader = build_loader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)
        run_final_evaluations(model, test_loader, args, device, output_dir)
        return

    train_conflict = args.stage == "cast"
    train_ds, dev_ds, test_ds, _, _ = build_meld_datasets(args, train_conflict=train_conflict)
    if train_ds.effective_feature_mode == "raw_text_fallback":
        print("WARNING: using raw_text_fallback. This is for pipeline smoke tests, not final multimodal MELD results.")

    train_loader = build_loader(
        train_ds,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    dev_loader = build_loader(dev_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    test_loader = build_loader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    selection_stress_loader = None
    if args.selection_metric == "robust":
        selection_stress_loader = make_stress_loader(args, "dev", parse_conflict_types(args.seen_eval_conflicts))

    model = build_cast_model_from_dataset(train_ds, args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1.0
    best_path = output_dir / "best_cast.pt"
    write_json(output_dir / "run_config.json", vars(args))

    for epoch in range(1, args.epochs + 1):
        train_losses = train_one_epoch(model, train_loader, optimizer, device, args)
        dev_rows, dev_report = evaluate(model, dev_loader, device, args)
        stress_report = None
        if selection_stress_loader is not None:
            stress_clean_rows, _ = evaluate(model, selection_stress_loader, device, args, view="clean")
            stress_conflict_rows, stress_report = evaluate(model, selection_stress_loader, device, args, view="conflict")
            stress_report["conflict_sensitivity"] = paired_conflict_sensitivity(
                [row["confidence_cal"] for row in stress_clean_rows],
                [row["confidence_cal"] for row in stress_conflict_rows],
                [row["conflict_score"] for row in stress_clean_rows],
                [row["conflict_score"] for row in stress_conflict_rows],
            )
        score = selection_score(dev_report, stress_report, args)
        write_jsonl(output_dir / f"dev_epoch_{epoch:03d}.jsonl", dev_rows)
        write_json(output_dir / f"dev_epoch_{epoch:03d}_report.json", dev_report)
        if stress_report is not None:
            write_json(output_dir / f"dev_seen_conflict_epoch_{epoch:03d}_report.json", stress_report)
        if score > best_score:
            best_score = score
            save_checkpoint(best_path, model, args, epoch, score, train_ds)
        print(
            f"epoch={epoch:03d} loss={train_losses.get('loss', 0):.4f} "
            f"dev_wf1={dev_report.get('w_f1_all'):.2f} score={score:.2f} "
            f"dev_ece={dev_report.get('calibration', {}).get('ece_cal')} "
            f"best={best_score:.2f}"
        )

    model, _ = load_checkpoint(best_path, device)
    run_final_evaluations(model, test_loader, args, device, output_dir)
    print(f"Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
