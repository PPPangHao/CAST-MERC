import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_module(name, path, code_root):
    code_root = Path(code_root).resolve()
    if str(code_root) in sys.path:
        sys.path.remove(str(code_root))
    sys.path.insert(0, str(code_root))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def save_checkpoint(path, model, args, epoch, metrics, checkpoint_name):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    safe_torch_save(
        {
            "model_state": model.state_dict(),
            "args": vars(args),
            "epoch": epoch,
            "selection_split": "dev",
            "selection_metric": "dev_w_f1",
            **metrics,
        },
        path,
    )
    write_json(path.parent / "best_report.json", {"checkpoint": checkpoint_name, "epoch": epoch, **metrics})


def safe_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    last_error = None
    for _ in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as exc:
            last_error = exc
            time.sleep(0.2)
    raise last_error


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def clone_args(saved_args, output_dir, epochs=None):
    values = dict(saved_args)
    values["output_dir"] = str(output_dir)
    values["selection_split"] = "dev"
    values["selection_metric"] = "dev_w_f1"
    values["official_dev_selection"] = True
    values["valid_ratio"] = 0.0
    if epochs is not None:
        values["epochs"] = int(epochs)
    values.setdefault("num_workers", 0)
    values.setdefault("tensorboard", False)
    values.setdefault("testing", False)
    return SimpleNamespace(**values)


def load_saved_args(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    return state.get("args", {})


def set_dataset_keys(dataset, keys):
    dataset.keys = list(keys)
    dataset.len = len(dataset.keys)
    return dataset


def m3_loaders(train_mod, args):
    trainset = train_mod.MELDDataset("MELD_features/MELD_features_raw1.pkl", train=True)
    validset = train_mod.MELDDataset("MELD_features/MELD_features_raw1.pkl", train=True)
    testset = train_mod.MELDDataset("MELD_features/MELD_features_raw1.pkl", train=False)
    set_dataset_keys(trainset, trainset.trainIds)
    set_dataset_keys(validset, validset.validIds)
    pin = torch.cuda.is_available() and not args.no_cuda
    generator = torch.Generator()
    generator.manual_seed(int(args.seed))
    return (
        DataLoader(
            trainset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=trainset.collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin,
        ),
        DataLoader(
            validset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=validset.collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin,
        ),
        DataLoader(
            testset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=testset.collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin,
        ),
    )


def build_m3_model(train_mod, args):
    d_audio = 300
    d_visual = 342
    d_text = 1024
    if args.multi_modal:
        if args.mm_fusion_mthd == "concat":
            dims = {"avl": d_audio + d_visual + d_text, "av": d_audio + d_visual, "al": d_audio + d_text, "vl": d_visual + d_text}
            d_m = dims[args.modals]
        else:
            d_m = 1024
    else:
        d_m = {"a": d_audio, "v": d_visual, "l": d_text}[args.modals]
    model = train_mod.Model(
        args.base_model,
        d_m,
        1024,
        150,
        100,
        100,
        100,
        512,
        n_speakers=9,
        max_seq_len=200,
        window_past=args.windowp,
        window_future=args.windowf,
        n_classes=7,
        listener_state=args.active_listener,
        context_attention=args.attention,
        dropout=args.dropout,
        nodal_attention=args.nodal_attention,
        no_cuda=args.no_cuda,
        graph_type=args.graph_type,
        use_topic=args.use_topic,
        alpha=args.alpha,
        multiheads=args.multiheads,
        graph_construct=args.graph_construct,
        use_GCN=args.use_gcn,
        use_residue=args.use_residue,
        D_m_v=d_visual,
        D_m_a=d_audio,
        modals=args.modals,
        att_type=args.mm_fusion_mthd,
        av_using_lstm=args.av_using_lstm,
        Deep_GCN_nlayers=args.Deep_GCN_nlayers,
        dataset=args.Dataset,
        use_speaker=args.use_speaker,
        use_modal=args.use_modal,
        norm=args.norm,
        num_L=args.num_L,
        num_K=args.num_K,
    )
    return model


def train_m3(args):
    os.chdir(PROJECT_ROOT)
    train_mod = load_module("m3net_train_mod", PROJECT_ROOT / "train.py", PROJECT_ROOT)
    train_mod.args = args
    args.cuda = torch.cuda.is_available() and not args.no_cuda
    train_mod.cuda = args.cuda
    set_seed(args.seed)
    model = build_m3_model(train_mod, args)
    if args.cuda:
        model.cuda()
    loss_function = train_mod.FocalLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    train_loader, valid_loader, test_loader = m3_loaders(train_mod, args)
    best_dev = None
    best_payload = None
    history = []
    for epoch in range(args.epochs):
        start = time.time()
        train_loss, train_acc, _, _, train_fscore, _, _, _, _, _ = train_mod.train_or_eval_graph_model(
            model, loss_function, train_loader, epoch, args.cuda, args.modals, optimizer, True, dataset=args.Dataset
        )
        valid_loss, valid_acc, valid_label, valid_pred, valid_fscore, _, _, _, _, _ = train_mod.train_or_eval_graph_model(
            model, loss_function, valid_loader, epoch, args.cuda, args.modals, dataset=args.Dataset
        )
        test_loss, test_acc, test_label, test_pred, test_fscore, _, _, _, _, _ = train_mod.train_or_eval_graph_model(
            model, loss_function, test_loader, epoch, args.cuda, args.modals, dataset=args.Dataset
        )
        metrics = {
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_fscore": train_fscore,
            "dev_loss": valid_loss,
            "dev_acc": valid_acc,
            "dev_fscore": valid_fscore,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_fscore": test_fscore,
        }
        history.append({"epoch": epoch + 1, **metrics})
        if best_dev is None or valid_fscore > best_dev:
            best_dev = valid_fscore
            best_payload = (valid_label, valid_pred, test_label, test_pred)
            save_checkpoint(Path(args.output_dir) / "best_m3net.pt", model, args, epoch + 1, metrics, "best_m3net.pt")
        safe_torch_save({"model_state": model.state_dict(), "args": vars(args), "epoch": epoch + 1, **metrics}, Path(args.output_dir) / "last_m3net.pt")
        write_json(Path(args.output_dir) / "last_epoch_report.json", {"epoch": epoch + 1, "best_dev_fscore": best_dev, **metrics})
        print(
            f"[M3Net] epoch {epoch+1}/{args.epochs} train_f1={train_fscore:.2f} "
            f"dev_f1={valid_fscore:.2f} test_f1={test_fscore:.2f} time={time.time()-start:.1f}s"
        )
    write_json(Path(args.output_dir) / "history.json", history)
    if best_payload is not None:
        valid_label, valid_pred, test_label, test_pred = best_payload
        write_json(
            Path(args.output_dir) / "best_classification_reports.json",
            {
                "dev": classification_report(valid_label, valid_pred, output_dict=True, zero_division=0),
                "test": classification_report(test_label, test_pred, output_dict=True, zero_division=0),
                "test_confusion": confusion_matrix(test_label, test_pred).tolist(),
            },
        )


def cmerc_loaders(train_mod, args, epoch_ratio=-1):
    trainset = train_mod.MELDDataset("data/MELD_features_raw1.pkl", train=True, epoch_ratio=-1)
    validset = train_mod.MELDDataset("data/MELD_features_raw1.pkl", train=True, epoch_ratio=-1)
    testset = train_mod.MELDDataset("data/MELD_features_raw1.pkl", train=False, epoch_ratio=-1)
    train_keys = list(trainset.trainIds)
    if epoch_ratio != -1:
        diff = train_mod.pickle.load(open("caldiff/MELD_diff.pkl", "rb"))
        train_key_set = set(train_keys)
        sorted_keys = [item[0] for item in sorted(diff.items(), key=lambda x: x[1]) if item[0] in train_key_set]
        chosen = set(sorted_keys[: max(1, int(epoch_ratio * len(sorted_keys)))])
        train_keys = [key for key in train_keys if key in chosen]
    set_dataset_keys(trainset, train_keys)
    set_dataset_keys(validset, validset.validIds)
    pin = torch.cuda.is_available() and not args.no_cuda
    generator = torch.Generator()
    generator.manual_seed(int(args.seed))
    return (
        DataLoader(
            trainset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            collate_fn=trainset.collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin,
        ),
        DataLoader(
            validset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=validset.collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin,
        ),
        DataLoader(
            testset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=testset.collate_fn,
            num_workers=args.num_workers,
            pin_memory=pin,
        ),
    )


def build_cmerc_models(train_mod, args):
    d_audio = 300
    d_visual = 342
    d_text = 1024
    if args.multi_modal:
        if args.mm_fusion_mthd == "concat":
            dims = {"avl": d_audio + d_visual + d_text, "av": d_audio + d_visual, "al": d_audio + d_text, "vl": d_visual + d_text}
            d_m = dims[args.modals]
        else:
            d_m = 1024
    else:
        d_m = {"a": d_audio, "v": d_visual, "l": d_text}[args.modals]
    common = dict(
        n_speakers=9,
        max_seq_len=200,
        window_past=args.windowp,
        window_future=args.windowf,
        n_classes=7,
        listener_state=args.active_listener,
        context_attention=args.attention,
        dropout=args.dropout,
        nodal_attention=args.nodal_attention,
        no_cuda=args.no_cuda,
        graph_type=args.graph_type,
        use_topic=args.use_topic,
        alpha=args.alpha,
        multiheads=args.multiheads,
        graph_construct=args.graph_construct,
        use_GCN=args.use_gcn,
        use_residue=args.use_residue,
        D_m_v=d_visual,
        D_m_a=d_audio,
        modals=args.modals,
        att_type=args.mm_fusion_mthd,
        av_using_lstm=args.av_using_lstm,
        Deep_GCN_nlayers=args.Deep_GCN_nlayers,
        dataset=args.Dataset,
        use_speaker=args.use_speaker,
        use_modal=args.use_modal,
        norm=args.norm,
        num_L=args.num_L,
        num_K=args.num_K,
    )
    base = (args.base_model, d_m, 1024, 150, 100, 100, 100, 512)
    return (
        train_mod.Model(*base, **common),
        train_mod.Model(*base, **common),
        train_mod.Model_Intra(*base, **common),
        train_mod.Model_Inter(*base, **common),
    )


def train_cmerc(args):
    os.chdir(PROJECT_ROOT / "CMERC")
    train_mod = load_module("cmerc_train_mod", PROJECT_ROOT / "CMERC" / "train_cm.py", PROJECT_ROOT / "CMERC")
    train_mod.args = args
    args.cuda = torch.cuda.is_available() and not args.no_cuda
    train_mod.cuda = args.cuda
    set_seed(args.seed)
    model, model_mm, model_intra, model_inter = build_cmerc_models(train_mod, args)
    if args.cuda:
        model.cuda()
        model_mm.cuda()
        model_intra.cuda()
        model_inter.cuda()
    loss_function = train_mod.FocalLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2)
    best_dev = None
    best_payload = None
    history = []
    for epoch in range(args.epochs):
        if args.courselearning:
            epoch_ratio = min(1, round(args.epoch_ratio * int(epoch / args.scheduler_steps + 1), 2))
        else:
            epoch_ratio = -1
        train_loader, valid_loader, test_loader = cmerc_loaders(train_mod, args, epoch_ratio=epoch_ratio)
        start = time.time()
        train_loss, train_acc, _, _, train_fscore, _, _, _, _, _, _ = train_mod.train_or_eval_graph_model(
            model, model_mm, model_intra, model_inter, loss_function, train_loader, epoch, args.cuda, args.modals, optimizer, True, dataset=args.Dataset
        )
        valid_loss, valid_acc, valid_label, valid_pred, valid_fscore, _, _, _, _, _, valid_cal = train_mod.train_or_eval_graph_model(
            model, model_mm, model_intra, model_inter, loss_function, valid_loader, epoch, args.cuda, args.modals, dataset=args.Dataset
        )
        test_loss, test_acc, test_label, test_pred, test_fscore, _, _, _, _, _, test_cal = train_mod.train_or_eval_graph_model(
            model, model_mm, model_intra, model_inter, loss_function, test_loader, epoch, args.cuda, args.modals, dataset=args.Dataset
        )
        metrics = {
            "epoch_ratio": epoch_ratio,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "train_fscore": train_fscore,
            "dev_loss": valid_loss,
            "dev_acc": valid_acc,
            "dev_fscore": valid_fscore,
            "dev_calibration": valid_cal,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "test_fscore": test_fscore,
            "test_calibration": test_cal,
        }
        history.append({"epoch": epoch + 1, **metrics})
        if best_dev is None or valid_fscore > best_dev:
            best_dev = valid_fscore
            best_payload = (valid_label, valid_pred, test_label, test_pred)
            save_checkpoint(Path(args.output_dir) / "best_cmerc.pt", model, args, epoch + 1, metrics, "best_cmerc.pt")
        safe_torch_save({"model_state": model.state_dict(), "args": vars(args), "epoch": epoch + 1, **metrics}, Path(args.output_dir) / "last_cmerc.pt")
        write_json(Path(args.output_dir) / "last_epoch_report.json", {"epoch": epoch + 1, "best_dev_fscore": best_dev, **metrics})
        print(
            f"[CMERC] epoch {epoch+1}/{args.epochs} ratio={epoch_ratio} train_f1={train_fscore:.2f} "
            f"dev_f1={valid_fscore:.2f} test_f1={test_fscore:.2f} time={time.time()-start:.1f}s"
        )
    write_json(Path(args.output_dir) / "history.json", history)
    if best_payload is not None:
        valid_label, valid_pred, test_label, test_pred = best_payload
        write_json(
            Path(args.output_dir) / "best_classification_reports.json",
            {
                "dev": classification_report(valid_label, valid_pred, output_dict=True, zero_division=0),
                "test": classification_report(test_label, test_pred, output_dict=True, zero_division=0),
                "test_confusion": confusion_matrix(test_label, test_pred).tolist(),
            },
        )


def main():
    parser = argparse.ArgumentParser(description="Train clean baselines with official MELD dev checkpoint selection.")
    parser.add_argument("--model-kind", choices=["m3net", "cmerc"], required=True)
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=67137)
    parser.add_argument("--no-cuda", action="store_true")
    cli = parser.parse_args()
    saved = load_saved_args(cli.source_checkpoint)
    args = clone_args(saved, Path(cli.output_dir).resolve(), epochs=cli.epochs)
    args.seed = int(cli.seed)
    args.no_cuda = bool(cli.no_cuda)
    args.num_workers = int(getattr(args, "num_workers", 0) or 0)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.output_dir) / "run_args.json", vars(args))
    if cli.model_kind == "m3net":
        train_m3(args)
    else:
        train_cmerc(args)


if __name__ == "__main__":
    main()
