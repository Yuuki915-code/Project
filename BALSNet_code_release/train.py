# -*- coding: utf-8 -*-
"""Training entry for BALSNet (Boundary Loss + TAM-Seg Head).

Usage:
    python train.py \
        --data /path/to/data.yaml \
        --weights /path/to/yolo11m-seg.pt \
        --epochs 100 --batch 8 --name balsnet

The dataset is expected in Ultralytics segmentation format (20 classes in the
paper). Dataset files and pretrained weights are not redistributed in this
repository.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

import tam_head
import bl_loss
from bl_loss import BLsegLoss

tam_head.patch()   # tasks.Segment -> TAMSegment
bl_loss.patch()    # v8SegmentationLoss -> BLsegLoss

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train BALSNet on a 20-class segmentation dataset.")
    parser.add_argument("--data", default=os.environ.get("DATA", str(ROOT / "data.yaml")),
                        help="Path to the Ultralytics dataset YAML.")
    parser.add_argument("--weights", default=os.environ.get("WEIGHTS", "yolo11m-seg.pt"),
                        help="Path to the YOLO11m-seg pretrained checkpoint or model name.")
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("IE", "100")))
    parser.add_argument("--batch", type=int, default=int(os.environ.get("IB", "8")))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--name", default=os.environ.get("IN", "balsnet"))
    parser.add_argument("--project", default=str(ROOT / "runs"))
    parser.add_argument("--device", default="0")
    parser.add_argument("--fraction", type=float, default=float(os.environ.get("FRAC", "1.0")))
    return parser.parse_args()


def main():
    args = parse_args()
    if not Path(args.data).exists():
        raise FileNotFoundError(
            f"Dataset YAML not found: {args.data}. Pass --data /path/to/data.yaml."
        )

    model = YOLO(str(ROOT / "configs" / "yolo11m-seg-tam.yaml"))
    model.load(args.weights)

    state = {}

    def _check(trainer):
        head = trainer.model.model[-1]
        assert isinstance(head, tam_head.TAMSegment), (
            f"[balsnet] head was not replaced, got {type(head).__name__}"
        )

        crit = trainer.model.init_criterion()
        assert isinstance(crit, BLsegLoss), (
            f"[balsnet] loss was not replaced, got {type(crit).__name__}"
        )
        trainer.model.criterion = crit
        assert crit.overlap, "[balsnet] overlap_mask must be True"

        n_all = sum(p.numel() for p in trainer.model.parameters()) / 1e6
        n_tam = tam_head.tam_param_count(trainer.model) / 1e6
        nc = getattr(trainer.model, "nc", None) or len(getattr(trainer.model, "names", {}))
        print(
            f"[balsnet] nc={nc} params={n_all:.2f}M (TAM {n_tam:.3f}M) "
            f"lambda={crit.lam} head={type(head).__name__} loss={type(crit).__name__}",
            flush=True,
        )
        assert nc == 20, f"[balsnet] expected 20 classes, got {nc}"
        assert 22.4 < n_all < 23.0, f"[balsnet] unexpected parameter count: {n_all:.2f}M"
        assert n_tam > 0.03, f"[balsnet] TAM parameter count too small: {n_tam:.4f}M"

        state["snap"] = {
            n: p.detach().clone()
            for n, p in trainer.model.model[-1].named_parameters()
            if n.startswith("tam.")
        }

    def _guard(trainer):
        t = trainer.tloss
        if t is not None and torch.isnan(t).any():
            raise RuntimeError(f"[balsnet] NaN loss at epoch {trainer.epoch}: {t.tolist()}")
        if trainer.epoch % 5 == 0 and "snap" in state:
            cur = {
                n: p.detach()
                for n, p in trainer.model.model[-1].named_parameters()
                if n.startswith("tam.")
            }
            drift = max((cur[n] - s).abs().max().item() for n, s in state["snap"].items())
            crit = trainer.model.criterion
            rate = crit.none_cnt / max(crit.call_cnt, 1)
            print(
                f"[balsnet] epoch {trainer.epoch} TAM drift={drift:.3e} "
                f"boundary fallback rate={rate:.4f}",
                flush=True,
            )

    def _audit(trainer):
        crit = trainer.model.criterion
        rate = crit.none_cnt / max(crit.call_cnt, 1)
        print(
            f"[balsnet] final boundary fallback rate={rate:.4f} "
            f"({crit.none_cnt}/{crit.call_cnt})",
            flush=True,
        )
        assert rate < 0.05, f"[balsnet] too many boundary fallbacks: {rate:.3f}"
        if "snap" in state:
            cur = {
                n: p.detach()
                for n, p in trainer.model.model[-1].named_parameters()
                if n.startswith("tam.")
            }
            drift = max((cur[n] - s).abs().max().item() for n, s in state["snap"].items())
            print(f"[balsnet] final TAM drift={drift:.3e}", flush=True)
            assert drift > 1e-6, "[balsnet] TAM parameters did not update; training invalid"

    model.add_callback("on_train_start", _check)
    model.add_callback("on_fit_epoch_end", _guard)
    model.add_callback("on_train_end", _audit)

    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        workers=4,
        device=args.device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        cos_lr=False,
        mosaic=1.0,
        close_mosaic=15,
        scale=0.5,
        fliplr=0.5,
        degrees=0.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        val=True,
        patience=50,
        plots=True,
        cache=False,
        amp=True,
        seed=0,
        deterministic=False,
        verbose=True,
        pretrained=True,
        fraction=args.fraction,
    )


if __name__ == "__main__":
    main()