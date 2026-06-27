"""Generate evaluation plots for the no-ERA5 AORC temperature prior."""

from pathlib import Path
import argparse
import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from config import CFG
from dataset import AORCDataset
from diffusion import EDM
from model import build_model
from train_ddp import accepted_run_fingerprints, run_fingerprint


def denorm_target(x, stats):
    return x * stats["temp_std"] + stats["temp_mean"]


def metrics(pred, truth, mask=None):
    valid = np.isfinite(pred) & np.isfinite(truth)
    if mask is not None:
        valid &= mask.astype(bool)
    if not np.any(valid):
        return {"rmse": np.nan, "mae": np.nan, "bias": np.nan, "corr": np.nan}

    pred = pred[valid]
    truth = truth[valid]
    diff = pred - truth
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    if pred.size < 2 or np.std(pred) == 0 or np.std(truth) == 0:
        corr = np.nan
    else:
        corr = float(np.corrcoef(pred.ravel(), truth.ravel())[0, 1])
    return {"rmse": rmse, "mae": mae, "bias": bias, "corr": corr}


def npz_scalar(stats, key):
    if key not in stats.files:
        return None
    value = stats[key]
    if getattr(value, "shape", None) == ():
        return value.item()
    return value.tolist()


def set_torch_seed(seed, device):
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def strip_compile_prefix(state_dict):
    if not any(key.startswith("_orig_mod.") for key in state_dict):
        return state_dict
    return {key.replace("_orig_mod.", "", 1): value for key, value in state_dict.items()}


@torch.no_grad()
def sample_diffusion_ensemble(
    model,
    edm,
    cond_b,
    ensemble_size,
    ensemble_batch_size,
    base_seed,
    device,
):
    if ensemble_size < 1:
        raise ValueError("ensemble_size must be >= 1")
    if ensemble_batch_size < 1:
        raise ValueError("ensemble_batch_size must be >= 1")

    members = []
    amp_dtype = torch.bfloat16 if CFG.amp_dtype == "bf16" else torch.float16
    use_amp = CFG.amp and device.type == "cuda"
    for start in range(0, ensemble_size, ensemble_batch_size):
        batch_size = min(ensemble_batch_size, ensemble_size - start)
        seed = int((base_seed + start * 1009) % (2**31 - 1))
        set_torch_seed(seed, device)
        cond_rep = cond_b.expand(batch_size, -1, -1, -1).contiguous()
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred = edm.sample(
                model,
                cond_rep,
                n_steps=CFG.sample_steps,
                n_target_channels=CFG.target_channels,
                device=str(device),
            )
        members.append(pred[:, 0].float().detach().cpu().numpy())
    return np.concatenate(members, axis=0)


def parse_loss_log(log_path):
    epoch_rows = []
    step_rows = []
    if not log_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    epoch_pat = re.compile(
        r"Epoch\s+(\d+)\s+\|\s+train\s+([0-9.eE+-]+)\s+\|\s+val\s+([0-9.eE+-]+|skipped)"
    )
    step_pat = re.compile(
        r"epoch\s+(\d+)\s+step\s+(\d+)/(\d+)\s+loss\s+([0-9.eE+-]+)"
    )
    for line in log_path.read_text(errors="ignore").splitlines():
        m = step_pat.search(line)
        if m:
            epoch = int(m.group(1))
            step = int(m.group(2))
            steps_per_epoch = max(1, int(m.group(3)))
            loss = float(m.group(4))
            global_step = epoch * steps_per_epoch + step
            step_rows.append(
                {
                    "epoch": epoch + step / steps_per_epoch,
                    "global_step": global_step,
                    "train_step_loss": loss,
                }
            )
            continue
        m = epoch_pat.search(line)
        if m:
            epoch = int(m.group(1))
            train = float(m.group(2))
            val = np.nan if m.group(3) == "skipped" else float(m.group(3))
            epoch_rows.append({"epoch": epoch, "train_loss": train, "val_loss": val})
    return pd.DataFrame(epoch_rows), pd.DataFrame(step_rows)


def radial_power_spectrum(field):
    valid = np.isfinite(field)
    if not np.any(valid):
        return np.zeros(1, dtype=np.float64)
    fill = float(np.mean(field[valid]))
    arr = np.where(valid, field, fill)
    arr = arr - np.mean(arr)
    fft = np.fft.fftshift(np.fft.fft2(arr))
    power = np.abs(fft) ** 2
    y, x = np.indices(power.shape)
    r = np.sqrt((x - x.mean()) ** 2 + (y - y.mean()) ** 2).astype(int)
    sums = np.bincount(r.ravel(), weights=power.ravel())
    counts = np.bincount(r.ravel())
    return sums / np.maximum(counts, 1)


def plot_loss_curves(out_dir):
    epoch_df, step_df = parse_loss_log(Path(CFG.output_dir) / "train.log")
    if epoch_df.empty and step_df.empty:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    if not step_df.empty:
        smooth = max(1, min(50, len(step_df) // 100))
        train = step_df["train_step_loss"].rolling(smooth, min_periods=1).mean()
        ax.plot(
            step_df["global_step"],
            train,
            label=f"train step loss ({smooth}-pt mean)" if smooth > 1 else "train step loss",
            linewidth=1.2,
            alpha=0.85,
        )
    if not epoch_df.empty:
        if "global_step" not in epoch_df.columns and not step_df.empty:
            steps_per_epoch = max(1.0, step_df["global_step"].max() / max(step_df["epoch"].max(), 1.0))
            epoch_x = epoch_df["epoch"] * steps_per_epoch
        else:
            epoch_x = epoch_df["epoch"]
        ax.plot(epoch_x, epoch_df["train_loss"], label="train epoch avg", linewidth=2)
        if epoch_df["val_loss"].notna().any():
            ax.plot(
                epoch_x,
                epoch_df["val_loss"],
                label="validation epoch avg",
                marker="o",
                linewidth=2,
            )
    ax.set_xlabel("Global optimizer step")
    ax.set_ylabel("EDM loss")
    ax.set_title("Training progress")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "loss_curves_train_vs_validation.png", dpi=180)
    plt.close(fig)


@torch.no_grad()
def collect_predictions(n_samples, ensemble_size, ensemble_batch_size, checkpoint_path=None):
    return collect_predictions_with_bias(
        n_samples=n_samples,
        ensemble_size=ensemble_size,
        ensemble_batch_size=ensemble_batch_size,
        checkpoint_path=checkpoint_path,
        bias_correction_k=0.0,
    )


@torch.no_grad()
def collect_predictions_with_bias(
    n_samples,
    ensemble_size,
    ensemble_batch_size,
    checkpoint_path=None,
    bias_correction_k=0.0,
    use_ema=False,
):
    device = torch.device(CFG.device if torch.cuda.is_available() else "cpu")
    stats = np.load(CFG.stats_file)
    set_torch_seed(CFG.seed, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = False

    ds = AORCDataset(CFG, split="val")
    model = build_model().to(device)
    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else Path(CFG.output_dir) / "last.pt"
    ckpt = torch.load(ckpt_path, map_location=device)
    expected = run_fingerprint(CFG)
    accepted = accepted_run_fingerprints(CFG)
    if ckpt.get("run_fingerprint") not in accepted:
        raise RuntimeError(
            f"{ckpt_path} does not match the current no-ERA5 DDP config; "
            "retrain before regenerating plots."
        )
    state_key = "ema_model" if use_ema and ckpt.get("ema_model") is not None else "model"
    model.load_state_dict(strip_compile_prefix(ckpt[state_key]))
    model.eval()

    edm = EDM(sigma_data=1.0)
    rng = np.random.default_rng(CFG.seed)
    sample_ids = rng.choice(len(ds), size=min(n_samples, len(ds)), replace=False)
    manifest = {
        "checkpoint": str(ckpt_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_global_step": int(ckpt.get("global_step", -1)),
        "run_fingerprint": expected,
        "checkpoint_run_fingerprint": ckpt.get("run_fingerprint"),
        "stats_file": str(CFG.stats_file),
        "stats_fingerprint": npz_scalar(stats, "stats_fingerprint"),
        "eval_num_samples_requested": int(n_samples),
        "eval_num_samples": int(len(sample_ids)),
        "ensemble_size": int(ensemble_size),
        "ensemble_batch_size": int(ensemble_batch_size),
        "sample_steps": int(CFG.sample_steps),
        "seed": int(CFG.seed),
        "conditioning": "topo_svf_csza_lat_lon_doy_hour_no_era5",
        "target_mode": str(getattr(CFG, "target_mode", "temperature")),
        "linear_climatology_file": str(getattr(CFG, "linear_climatology_file", "")),
        "state_key": state_key,
        "bias_correction_k": float(bias_correction_k),
        "bias_correction_formula": "prediction_k = raw_prediction_k + bias_correction_k",
        "samples": [],
    }
    print(
        f"Evaluating {len(sample_ids)} validation samples with "
        f"{ensemble_size} diffusion members each "
        f"(batch {ensemble_batch_size}, {CFG.sample_steps} EDM steps).",
        flush=True,
    )

    rows = []
    samples = []
    for sample_num, idx in enumerate(sample_ids):
        item = ds[int(idx)]
        if len(item) == 3:
            cond, target, mask = item
        else:
            cond, target = item
            mask = torch.isfinite(target).float()
        zarr_idx, t_idx, i, j = ds.index[int(idx)]
        half = CFG.patch_size // 2
        lat = ds.lat[i - half:i + half]
        lon = ds.lon[j - half:j + half]
        timestamp = str(ds.zarr_times[zarr_idx][t_idx])

        cond_b = cond.unsqueeze(0).to(device)
        base_seed = int((CFG.seed + int(idx) * 1000003) % (2**31 - 1))
        pred_members = sample_diffusion_ensemble(
            model,
            edm,
            cond_b,
            ensemble_size,
            ensemble_batch_size,
            base_seed,
            device,
        )

        valid_mask = mask[0].numpy().astype(bool)
        truth_k_raw = ds.normalized_to_kelvin(
            target[0].numpy(), zarr_idx, t_idx, i, j
        )
        pred_members_k_raw = ds.normalized_to_kelvin(
            pred_members, zarr_idx, t_idx, i, j
        ).astype(np.float32)
        if bias_correction_k != 0.0:
            pred_members_k_raw = pred_members_k_raw + np.float32(bias_correction_k)
        pred_k_raw = pred_members_k_raw.mean(axis=0)
        spread_k_raw = pred_members_k_raw.std(axis=0)

        truth_k = np.where(valid_mask, truth_k_raw, np.nan)
        pred_k = np.where(valid_mask, pred_k_raw, np.nan)
        spread_k = np.where(valid_mask, spread_k_raw, np.nan)

        for name, arr in [("diffusion_ensemble_mean", pred_k_raw)]:
            row = {
                "sample": sample_num,
                "source": name,
                "member": np.nan,
                "time": timestamp,
                "dataset_index": int(idx),
                "bias_correction_k": float(bias_correction_k),
            }
            row.update(metrics(arr, truth_k_raw, valid_mask))
            rows.append(row)
        for member_num, member_arr in enumerate(pred_members_k_raw):
            row = {
                "sample": sample_num,
                "source": "diffusion_member",
                "member": member_num,
                "time": timestamp,
                "dataset_index": int(idx),
                "bias_correction_k": float(bias_correction_k),
            }
            row.update(metrics(member_arr, truth_k_raw, valid_mask))
            rows.append(row)

        samples.append(
            {
                "sample": sample_num,
                "time": timestamp,
                "dataset_index": int(idx),
                "lat": lat,
                "lon": lon,
                "truth": truth_k,
                "pred": pred_k,
                "spread": spread_k,
                "bias_correction_k": float(bias_correction_k),
            }
        )
        manifest["samples"].append(
            {
                "sample": sample_num,
                "dataset_index": int(idx),
                "time": timestamp,
                "zarr_index": int(zarr_idx),
                "time_index": int(t_idx),
                "center_i": int(i),
                "center_j": int(j),
                "base_seed": base_seed,
                "valid_fraction": float(valid_mask.mean()),
            }
        )
        print(
            f"  sample {sample_num + 1:03d}/{len(sample_ids):03d} "
            f"idx={int(idx)} time={timestamp}",
            flush=True,
        )

    return samples, pd.DataFrame(rows), manifest


def prediction_label(samples):
    if samples and abs(float(samples[0].get("bias_correction_k", 0.0))) > 0:
        return "Bias-corrected diffusion ensemble"
    return "Diffusion ensemble"


def plot_panels(samples, out_dir):
    n = len(samples)
    fig, axes = plt.subplots(n, 4, figsize=(15, 3.5 * n), squeeze=False)
    pred_label = prediction_label(samples)
    for r, sample in enumerate(samples):
        truth = sample["truth"]
        pred = sample["pred"]
        spread = sample["spread"]
        spread_vmax = max(float(np.nanpercentile(spread, 98)), 0.1)
        fields = [
            ("AORC temp", truth, "turbo", None),
            (f"{pred_label} mean", pred, "turbo", None),
            (f"{pred_label} std", spread, "magma", (0, spread_vmax)),
            ("Ensemble mean - AORC", pred - truth, "RdBu_r", (-5, 5)),
        ]
        extent = [
            sample["lon"][0],
            sample["lon"][-1],
            sample["lat"][0],
            sample["lat"][-1],
        ]
        vmin = min(np.nanpercentile(truth, 2), np.nanpercentile(pred, 2))
        vmax = max(np.nanpercentile(truth, 98), np.nanpercentile(pred, 98))
        for c, (title, arr, cmap, lim) in enumerate(fields):
            ax = axes[r, c]
            if lim is None:
                im = ax.imshow(arr, origin="lower", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
            else:
                im = ax.imshow(arr, origin="lower", extent=extent, cmap=cmap, vmin=lim[0], vmax=lim[1])
            ax.set_title(f"Sample {sample['sample']} | {title}\n{sample['time']}", fontsize=9)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label("K")
    fig.tight_layout()
    fig.savefig(out_dir / "aorc_diffusion_no_era5_ensemble_temperature_panels.png", dpi=180)
    plt.close(fig)


def plot_sample_locations(samples, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(-125, -66.5)
    ax.set_ylim(24, 50)
    ax.set_title("Validation sample locations over USA domain")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(alpha=0.25)
    for sample in samples:
        lon0, lon1 = float(sample["lon"][0]), float(sample["lon"][-1])
        lat0, lat1 = float(sample["lat"][0]), float(sample["lat"][-1])
        ax.add_patch(
            plt.Rectangle(
                (min(lon0, lon1), min(lat0, lat1)),
                abs(lon1 - lon0),
                abs(lat1 - lat0),
                fill=False,
                linewidth=1.5,
            )
        )
        ax.text(
            (lon0 + lon1) / 2,
            (lat0 + lat1) / 2,
            str(sample["sample"]),
            ha="center",
            va="center",
            fontsize=10,
            weight="bold",
        )
    fig.tight_layout()
    fig.savefig(out_dir / "us_domain_validation_sample_locations.png", dpi=180)
    plt.close(fig)


def plot_metrics_summary(metrics_df, out_dir):
    source_order = ["diffusion_member", "diffusion_ensemble_mean"]
    keep = metrics_df[metrics_df["source"].isin(source_order)]
    summary = keep.groupby("source")[["rmse", "mae", "bias", "corr"]].mean()
    summary.to_csv(out_dir / "metrics_summary_mean.csv")

    fig, axes = plt.subplots(1, 4, figsize=(12, 4))
    labels = ["Member avg", "Ens mean"]
    colors = ["#94a3b8", "#2563eb"]
    for ax, metric in zip(axes, ["rmse", "mae", "bias", "corr"]):
        vals = summary[metric].reindex(source_order)
        ax.bar(labels, vals.values, color=colors)
        ax.set_title(metric.upper())
        ax.grid(axis="y", alpha=0.25)
        if metric in {"rmse", "mae", "bias"}:
            ax.set_ylabel("K")
        if metric == "bias":
            ax.axhline(0, color="black", linewidth=1)
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_summary_diffusion_no_era5_ensemble.png", dpi=180)
    plt.close(fig)


def plot_scatter_and_distributions(samples, out_dir):
    truth = np.concatenate([sample["truth"].ravel() for sample in samples])
    pred = np.concatenate([sample["pred"].ravel() for sample in samples])
    valid = np.isfinite(truth) & np.isfinite(pred)
    truth, pred = truth[valid], pred[valid]
    if truth.size == 0:
        return
    rng = np.random.default_rng(CFG.seed)
    take = rng.choice(len(truth), size=min(200000, len(truth)), replace=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    pred_label = prediction_label(samples)
    axes[0].hist(truth, bins=80, alpha=0.6, label="AORC")
    axes[0].hist(pred, bins=80, alpha=0.6, label=f"{pred_label} mean")
    axes[0].set_title("Temperature distributions")
    axes[0].set_xlabel("K")
    axes[0].legend()

    axes[1].scatter(truth[take], pred[take], s=1, alpha=0.08)
    axes[1].set_title(f"AORC vs {pred_label.lower()}")
    axes[1].set_xlabel("AORC K")
    axes[1].set_ylabel(f"{pred_label} K")

    err = pred - truth
    axes[2].hist(err, bins=90, histtype="step", linewidth=2, density=True)
    axes[2].axvline(0, color="black", linewidth=1)
    axes[2].set_title("Signed error distribution")
    axes[2].set_xlabel("Ensemble - AORC (K)")
    axes[2].set_ylabel("Density")

    lo, hi = np.nanpercentile(truth, [1, 99])
    axes[1].plot([lo, hi], [lo, hi], color="black", linewidth=1)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "temperature_distributions_scatter_error.png", dpi=180)
    plt.close(fig)


def plot_power_spectrum(samples, out_dir):
    pred_label = prediction_label(samples)
    spectra = {"AORC": [], pred_label: []}
    for sample in samples:
        spectra["AORC"].append(radial_power_spectrum(sample["truth"]))
        spectra[pred_label].append(radial_power_spectrum(sample["pred"]))

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, vals in spectra.items():
        n = min(len(v) for v in vals)
        arr = np.stack([v[:n] for v in vals])
        ax.loglog(np.arange(n), arr.mean(axis=0), label=name)
    ax.set_title("Radial power spectrum")
    ax.set_xlabel("Spatial frequency bin")
    ax.set_ylabel("Power")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "temperature_power_spectrum.png", dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate no-ERA5 diffusion ensemble plots.")
    parser.add_argument("--num-samples", type=int, default=CFG.eval_num_samples)
    parser.add_argument("--ensemble-size", type=int, default=CFG.eval_ensemble_size)
    parser.add_argument("--ensemble-batch-size", type=int, default=CFG.eval_ensemble_batch_size)
    parser.add_argument("--patch-size", type=int, default=CFG.patch_size)
    parser.add_argument("--index-stride", type=int, default=CFG.index_stride)
    parser.add_argument("--index-cache-version", type=int, default=CFG.index_cache_version)
    parser.add_argument("--base-ch", type=int, default=CFG.base_ch)
    parser.add_argument("--output-dir-for-run", type=Path, default=None)
    parser.add_argument(
        "--target-mode",
        choices=("temperature", "linear_anomaly"),
        default=CFG.target_mode,
    )
    parser.add_argument("--linear-climatology-file", default=CFG.linear_climatology_file)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument(
        "--bias-correction-k",
        type=float,
        default=0.0,
        help="Scalar value added to generated temperatures in Kelvin before metrics/plots.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint to evaluate. Defaults to the live last.pt checkpoint.",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    CFG.patch_size = args.patch_size
    CFG.index_stride = args.index_stride
    CFG.index_cache_version = args.index_cache_version
    CFG.base_ch = args.base_ch
    CFG.target_mode = args.target_mode
    CFG.linear_climatology_file = args.linear_climatology_file
    if args.output_dir_for_run is not None:
        CFG.output_dir = str(args.output_dir_for_run)

    out_dir = args.out_dir
    if out_dir is None:
        out_dir = Path(CFG.plots_dir) / f"no_era5_ensemble_{args.ensemble_size:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_loss_curves(out_dir)
    samples, metrics_df, manifest = collect_predictions_with_bias(
        n_samples=args.num_samples,
        ensemble_size=args.ensemble_size,
        ensemble_batch_size=args.ensemble_batch_size,
        checkpoint_path=args.checkpoint,
        bias_correction_k=args.bias_correction_k,
        use_ema=args.use_ema,
    )
    panel_samples = samples[:CFG.eval_panel_samples]
    metrics_df.to_csv(out_dir / "sample_metrics_diffusion_no_era5_ensemble.csv", index=False)
    (out_dir / "ensemble_eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True)
    )
    plot_sample_locations(panel_samples, out_dir)
    plot_metrics_summary(metrics_df, out_dir)
    plot_panels(panel_samples, out_dir)
    plot_scatter_and_distributions(samples, out_dir)
    plot_power_spectrum(samples, out_dir)
    print(f"Saved plots and metrics -> {out_dir}")


if __name__ == "__main__":
    main()
