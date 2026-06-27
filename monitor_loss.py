#!/usr/bin/env python3
"""Live terminal monitor for the no-ERA5 training log."""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path


STEP_RE = re.compile(
    r"epoch\s+(\d+)\s+step\s+(\d+)/(\d+)\s+loss\s+([0-9.eE+-]+)\s+global_sps\s+([0-9.eE+-]+)"
)
EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)\s+\|\s+train\s+([0-9.eE+-]+)\s+\|\s+val\s+([0-9.eE+-]+|skipped)\s+\|\s+([0-9.eE+-]+)s"
)


def parse_log(path: Path):
    latest_step = None
    epochs = []
    if not path.exists():
        return latest_step, epochs
    for line in path.read_text(errors="ignore").splitlines():
        step_match = STEP_RE.search(line)
        if step_match:
            latest_step = {
                "epoch": int(step_match.group(1)),
                "step": int(step_match.group(2)),
                "steps": int(step_match.group(3)),
                "loss": float(step_match.group(4)),
                "global_sps": float(step_match.group(5)),
            }
            continue
        epoch_match = EPOCH_RE.search(line)
        if epoch_match:
            val_raw = epoch_match.group(3)
            epochs.append(
                {
                    "epoch": int(epoch_match.group(1)),
                    "train": float(epoch_match.group(2)),
                    "val": None if val_raw == "skipped" else float(val_raw),
                    "seconds": float(epoch_match.group(4)),
                }
            )
    return latest_step, epochs


def render(path: Path):
    latest_step, epochs = parse_log(path)
    now = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"Loss monitor | {now}")
    print(f"log: {path}")
    if latest_step:
        progress = latest_step["step"] / latest_step["steps"]
        print(
            "current: "
            f"epoch {latest_step['epoch']:03d} "
            f"step {latest_step['step']:03d}/{latest_step['steps']} "
            f"({100 * progress:5.1f}%) "
            f"step_loss {latest_step['loss']:.6f} "
            f"global_sps {latest_step['global_sps']:.1f}"
        )
    else:
        print("current: no step line yet")

    if epochs:
        print("\nrecent completed epochs:")
        print("epoch    train_loss      val_loss      seconds")
        for row in epochs[-10:]:
            val = "skipped" if row["val"] is None else f"{row['val']:.6f}"
            print(
                f"{row['epoch']:>5d}    "
                f"{row['train']:.6f}      "
                f"{val:>8}      "
                f"{row['seconds']:.1f}"
            )

        last = epochs[-1]
        epoch_time = last["seconds"]
        eta_epoch = 99 - last["epoch"]
        if latest_step and latest_step["epoch"] > last["epoch"]:
            eta_epoch = 99 - latest_step["epoch"]
            eta_epoch += max(0.0, 1.0 - latest_step["step"] / latest_step["steps"])
        eta_seconds = max(0.0, eta_epoch * epoch_time)
        print(
            f"\nrough ETA to 100 epochs: {eta_seconds / 3600:.2f} h "
            f"(using last epoch {epoch_time:.1f}s)"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--log",
        type=Path,
        default=Path("runs/temp_no_era5_prior_ddp/train.log"),
    )
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=20.0)
    args = parser.parse_args()

    while True:
        if args.watch:
            os.system("clear")
        render(args.log)
        if not args.watch:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
