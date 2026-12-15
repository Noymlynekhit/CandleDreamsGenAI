"""Fine-tune SegFormer on one training condition.

    python -m src.training.train --config configs/train_segformer_A.yaml

Condition A = traditional edits only, B = generative edits only (a hybrid A+B
config can be added the same way); the config's ``train_editors`` list is the
*only* thing that differs between them
(same sources, same budget, same seed list, same schedule) -- that is the
controlled comparison behind H2.

Checkpoint selection uses DEV page-AUROC (ties -> dev pixel-F1). Test splits are
never loaded here. A leakage assertion runs before the first step.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.registry import assert_no_leakage
from src.evaluation.metrics import page_metrics, page_score, pixel_scores
from src.models.segformer import SegFormerTamper, bce_dice_loss, sliding_window_predict
from src.training.dataset import CropDataset, load_banlist, load_pair, load_records, sample_groups
from src.utils.io import load_config, read_jsonl, seed_everything


def evaluate_dev(model, data_dir: Path, recs: list[dict], device: str, tile: int) -> dict[str, float]:
    ys, ss, f1s = [], [], []
    for r in recs:
        img, mask = load_pair(data_dir, r)
        prob = sliding_window_predict(model, img, tile=tile, stride=tile * 3 // 4, device=device)
        ys.append(int(r["label"] == "tampered"))
        ss.append(page_score(prob))
        if ys[-1]:
            f1s.append(pixel_scores(prob, mask)["pixel_f1"])
    m = page_metrics(ys, ss)
    m["pixel_f1"] = float(np.mean(f1s)) if f1s else 0.0
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None, help="override config seed (repeated runs)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg.get("seed", 0)
    seed_everything(seed)

    data_dir = Path(cfg["data_dir"])
    run_name = f"{cfg['run_name']}_s{seed}"
    out_dir = Path(cfg.get("out_dir", "results/checkpoints")) / run_name
    log_dir = Path("results/experiment_logs")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    assert_no_leakage(read_jsonl(data_dir / "metadata.jsonl"))
    editors = cfg.get("train_editors")
    ban = load_banlist(cfg.get("exclude_docs_file"))  # AIForge-Doc T2/T3 source receipts (leakage, slide 14)
    train_recs = load_records(data_dir, "train", editors, exclude_docs=ban)
    dev_recs = load_records(data_dir, "dev", cfg.get("dev_editors", editors), exclude_docs=ban)
    k_small = int(cfg.get("oversample_small", 1))  # dev ablation: repeat small-box edits k times per epoch
    if k_small > 1:
        small = [r for r in train_recs if r["label"] == "tampered" and r.get("qc", {}).get("size_bin") == "small"]
        train_recs = train_recs + small * (k_small - 1)
        print(f"oversample_small={k_small}: {len(small)} small-box edits repeated")
    select = cfg.get("checkpoint_select", "best_dev")  # dev ablation: "last" = fixed-length training, no early stop
    assert select in ("best_dev", "last"), select
    if cfg.get("max_dev"):
        dev_recs = sample_groups(dev_recs, cfg["max_dev"], seed=0)  # same subset for every run/seed
    print(f"train {len(train_recs)} pages | dev {len(dev_recs)} pages | editors={editors} | device={device}")

    ds = CropDataset(data_dir, train_recs, crop=cfg.get("crop", 512), p_roi=cfg.get("p_roi", 0.7),
                     crops_per_image=cfg.get("crops_per_image", 4), seed=seed)
    dl = DataLoader(ds, batch_size=cfg.get("batch_size", 8), shuffle=True, num_workers=cfg.get("num_workers", 2),
                    drop_last=True, pin_memory=device == "cuda")

    model = SegFormerTamper(cfg.get("backbone", "nvidia/mit-b2"), pretrained=cfg.get("pretrained", True)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 6e-5), weight_decay=cfg.get("weight_decay", 0.01))
    total = cfg.get("epochs", 10) * max(1, len(dl))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (1 - s / max(1, total)) ** 0.9)  # poly, as in SegFormer
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    best, step, patience_left = -1.0, 0, cfg.get("patience", 3)
    log_path = log_dir / f"{run_name}.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "step", "train_loss", "dev_auroc", "dev_pixel_f1", "lr", "seconds"])
    t0 = time.time()
    for epoch in range(cfg.get("epochs", 10)):
        model.train()
        ds.set_epoch(epoch)
        losses = []
        for x, m, _ in dl:
            x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = bce_dice_loss(model(x).float(), m, pos_weight=cfg.get("pos_weight", 10.0))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            step += 1
        dev = evaluate_dev(model, data_dir, dev_recs, device, cfg.get("crop", 512))
        score = dev.get("auroc", 0.0) + 1e-3 * dev["pixel_f1"]
        row = [epoch, step, float(np.mean(losses)), dev.get("auroc"), dev["pixel_f1"],
               sched.get_last_lr()[0], round(time.time() - t0)]
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"epoch {epoch}: loss {row[2]:.4f} dev_auroc {dev.get('auroc')} dev_pixF1 {dev['pixel_f1']:.3f}")
        if select == "last":  # fixed length: the checkpoint used is simply the final epoch's
            best = score
            torch.save({"model": model.state_dict(), "config": cfg, "seed": seed, "epoch": epoch, "dev": dev},
                       out_dir / "best.pt")
        elif score > best:
            best, patience_left = score, cfg.get("patience", 3)
            torch.save({"model": model.state_dict(), "config": cfg, "seed": seed, "epoch": epoch, "dev": dev},
                       out_dir / "best.pt")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("early stop")
                break
    (out_dir / "train_summary.json").write_text(json.dumps(
        {"run": run_name, "best_dev_score": best, "steps": step, "seconds": round(time.time() - t0),
         "n_train_pages": len(train_recs), "checkpoint_select": select, "oversample_small": k_small, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None},
        indent=2))


if __name__ == "__main__":
    main()
