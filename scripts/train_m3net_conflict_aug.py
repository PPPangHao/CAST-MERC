import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval_conflict_protocol import M3NetConflictDataset, build_model, collate_m3net
from model import FocalLoss
from train import safe_torch_save


DEFAULT_SEEN = "text_swap,audio_swap,visual_swap,dropout,noise"


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class PairedM3NetConflictDataset(Dataset):
    def __init__(self, clean_dataset, conflict_dataset):
        if clean_dataset.keys != conflict_dataset.keys:
            raise ValueError("clean/conflict datasets must use the same dialogue order")
        self.clean = clean_dataset
        self.conflict = conflict_dataset
        self.keys = clean_dataset.keys

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        return {
            "clean": self.clean[index],
            "conflict": self.conflict[index],
        }


def collate_paired_m3net(batch):
    return {
        "clean": collate_m3net([item["clean"] for item in batch]),
        "conflict": collate_m3net([item["conflict"] for item in batch]),
    }


def restrict_keys(dataset, keys):
    dataset.keys = list(keys)
    dataset.records, dataset.pools = dataset.build_candidate_pools()
    return dataset


def make_dataset(args, split, conflict_prob=0.0):
    dataset_name = args.Dataset or "MELD"
    speaker_dim = 2 if str(dataset_name).upper() == "IEMOCAP" else 9
    audio_dim = 1582 if str(dataset_name).upper() == "IEMOCAP" else 300
    return M3NetConflictDataset(
        args.feature_pickle,
        args.roberta_pickle,
        split=split,
        conflict_types=args.conflict_types,
        conflict_prob=conflict_prob,
        severity=args.conflict_severity,
        seed=args.seed,
        speaker_dim=speaker_dim,
        audio_dim=audio_dim,
        dataset_name=dataset_name,
    )


def make_loaders(args, device):
    dev_clean = make_dataset(args, "dev", conflict_prob=0.0)
    train_clean = make_dataset(args, "train", conflict_prob=0.0)
    train_conflict = make_dataset(args, "train", conflict_prob=args.conflict_prob)

    if args.exclude_dev_from_train:
        dev_keys = set(dev_clean.keys)
        train_keys = [key for key in train_clean.keys if key not in dev_keys]
        train_clean = restrict_keys(train_clean, train_keys)
        train_conflict = restrict_keys(train_conflict, train_keys)

    paired_train = PairedM3NetConflictDataset(train_clean, train_conflict)
    test_clean = make_dataset(args, "test", conflict_prob=0.0)
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        paired_train,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=args.num_workers,
        collate_fn=collate_paired_m3net,
        pin_memory=pin_memory,
    )
    dev_loader = DataLoader(
        dev_clean,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_m3net,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_clean,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_m3net,
        pin_memory=pin_memory,
    )
    return train_loader, dev_loader, test_loader, {
        "train_dialogues": len(paired_train),
        "dev_dialogues": len(dev_clean),
        "test_dialogues": len(test_clean),
    }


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


def flatten_labels(labels, lengths, device):
    flat = [labels[row, :length].to(device) for row, length in enumerate(lengths) if length > 0]
    return torch.cat(flat, dim=0) if flat else torch.empty(0, dtype=torch.long, device=device)


def train_one_epoch(model, loader, loss_fn, optimizer, device, args, epoch):
    model.train()
    losses = []
    steps = 0
    for paired in loader:
        optimizer.zero_grad(set_to_none=True)
        clean = move_batch(paired["clean"], device)
        conflict = move_batch(paired["conflict"], device)

        clean_log_probs, clean_lengths = forward_log_probs(model, clean, epoch=epoch)
        clean_labels = flatten_labels(clean["labels"], clean_lengths, device)
        clean_loss = loss_fn(clean_log_probs, clean_labels)

        conflict_log_probs, conflict_lengths = forward_log_probs(model, conflict, epoch=epoch)
        conflict_labels = flatten_labels(conflict["labels"], conflict_lengths, device)
        conflict_loss = loss_fn(conflict_log_probs, conflict_labels)

        loss = clean_loss + args.conflict_loss_weight * conflict_loss
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()
        losses.append(float(loss.detach().item()))
        steps += 1
        if args.max_train_batches and steps >= args.max_train_batches:
            break
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, epoch=0, max_batches=0):
    model.eval()
    losses = []
    preds = []
    labels = []
    for step, batch in enumerate(loader, start=1):
        batch = move_batch(batch, device)
        log_probs, lengths = forward_log_probs(model, batch, epoch=epoch)
        label = flatten_labels(batch["labels"], lengths, device)
        loss = loss_fn(log_probs, label)
        losses.append(float(loss.item()))
        preds.append(torch.argmax(log_probs, dim=1).detach().cpu().numpy())
        labels.append(label.detach().cpu().numpy())
        if max_batches and step >= max_batches:
            break
    if not preds:
        return {
            "loss": float("nan"),
            "accuracy": float("nan"),
            "w_f1": float("nan"),
        }
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(labels, preds) * 100.0),
        "w_f1": float(f1_score(labels, preds, average="weighted") * 100.0),
    }


def build_loss(args, device):
    if args.Dataset == "MELD":
        return FocalLoss()
    if args.Dataset == "IEMOCAP" and args.class_weight:
        weights = torch.FloatTensor([1 / 0.086747, 1 / 0.144406, 1 / 0.227883, 1 / 0.160585, 1 / 0.127711, 1 / 0.252668])
        return nn.NLLLoss(weights.to(device))
    return nn.NLLLoss()


def save_checkpoint(path, model, args, epoch, dev_report, test_report):
    safe_torch_save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "dev_fscore": dev_report["w_f1"],
            "dev_loss": dev_report["loss"],
            "test_fscore": test_report["w_f1"],
            "test_acc": test_report["accuracy"],
            "test_loss": test_report["loss"],
        },
        path,
    )


def checkpoint_prefix(args):
    return args.checkpoint_prefix or str(args.model_kind)


def parse_args():
    parser = argparse.ArgumentParser(description="Train M3Net/CMERC with the same seen-conflict augmentation used by CAST.")
    parser.add_argument("--Dataset", default="MELD", choices=["MELD", "IEMOCAP"])
    parser.add_argument("--feature-pickle", default="MELD_features/MELD_features_raw1.pkl")
    parser.add_argument("--roberta-pickle", default="MELD_features/meld_features_roberta.pkl")
    parser.add_argument("--output-dir", default="runs/m3net_meld_conflict_aug_seed2026")
    parser.add_argument("--model-kind", choices=["m3net", "cmerc"], default="m3net")
    parser.add_argument("--code-root", default=".")
    parser.add_argument("--checkpoint-prefix", default=None)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--l2", type=float, default=3e-5)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--base-model", default="GRU")
    parser.add_argument("--modals", default="avl")
    parser.add_argument("--mm_fusion_mthd", default="concat_DHT")
    parser.add_argument("--multi_modal", action="store_true", default=True)
    parser.add_argument("--graph_type", default="hyper")
    parser.add_argument("--graph_construct", default="direct")
    parser.add_argument("--norm", default="BN")
    parser.add_argument("--num_L", type=int, default=3)
    parser.add_argument("--num_K", type=int, default=3)
    parser.add_argument("--windowp", type=int, default=10)
    parser.add_argument("--windowf", type=int, default=10)
    parser.add_argument("--attention", default="general")
    parser.add_argument("--alpha", type=float, default=0.2)
    parser.add_argument("--multiheads", type=int, default=6)
    parser.add_argument("--Deep_GCN_nlayers", type=int, default=4)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--class-weight", action="store_true", default=True)
    parser.add_argument("--conflict-types", default=DEFAULT_SEEN)
    parser.add_argument("--conflict-prob", type=float, default=1.0)
    parser.add_argument("--conflict-severity", type=float, default=0.5)
    parser.add_argument("--conflict-loss-weight", type=float, default=1.5)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-eval-batches", type=int, default=0)
    parser.add_argument("--exclude-dev-from-train", action="store_true", default=True)

    # Attributes consumed by eval_conflict_protocol.build_model.
    parser.set_defaults(
        nodal_attention=True,
        active_listener=False,
        use_topic=False,
        use_gcn=False,
        use_residue=False,
        av_using_lstm=False,
        use_speaker=True,
        use_modal=False,
    )
    return parser.parse_args()


def run():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, dev_loader, test_loader, split_info = make_loaders(args, device)
    model = build_model(args, saved_args={}, device=device)
    loss_fn = build_loss(args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    ckpt_prefix = checkpoint_prefix(args)

    write_json(output_dir / "run_config.json", {**vars(args), **split_info, "device": str(device)})
    best_score = -1.0
    best_report = None
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device, args, epoch)
        dev_report = evaluate(model, dev_loader, loss_fn, device, epoch=epoch, max_batches=args.max_eval_batches)
        test_report = evaluate(model, test_loader, loss_fn, device, epoch=epoch, max_batches=args.max_eval_batches)
        epoch_report = {
            "epoch": epoch,
            "train_loss": train_loss,
            "dev": dev_report,
            "test": test_report,
            "best_dev_fscore": max(best_score, dev_report["w_f1"]),
            "time_sec": round(time.time() - start, 2),
        }
        write_json(output_dir / f"epoch_{epoch:03d}_report.json", epoch_report)
        save_checkpoint(output_dir / f"last_{ckpt_prefix}.pt", model, args, epoch, dev_report, test_report)
        write_json(output_dir / "last_epoch_report.json", epoch_report)
        if dev_report["w_f1"] > best_score:
            best_score = dev_report["w_f1"]
            best_report = epoch_report
            save_checkpoint(output_dir / f"best_{ckpt_prefix}.pt", model, args, epoch, dev_report, test_report)
            write_json(output_dir / "best_report.json", epoch_report)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} "
            f"dev_wf1={dev_report['w_f1']:.2f} test_wf1={test_report['w_f1']:.2f} "
            f"best_dev={best_score:.2f} time={epoch_report['time_sec']:.1f}s"
        )
    if best_report is not None:
        print(f"Best dev W-F1: {best_report['dev']['w_f1']:.2f} at epoch {best_report['epoch']}")


if __name__ == "__main__":
    run()
