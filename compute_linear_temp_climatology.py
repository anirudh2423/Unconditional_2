"""Fit a lightweight AORC temperature climatology for anomaly training."""

from datetime import datetime
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np

from config import CFG
from dataset import AORCDataset, compute_csza, time_feature_maps
from temperature_climatology import (
    FEATURE_NAMES,
    build_climatology_features,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Fit linear temperature climatology.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(CFG.output_dir) / "linear_temp_climatology_v1.npz",
    )
    parser.add_argument(
        "--index-output-dir",
        type=Path,
        default=Path(CFG.output_dir),
        help="Directory used for/reusing the valid patch index cache.",
    )
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--index-stride", type=int, default=128)
    parser.add_argument("--index-cache-version", type=int, default=1)
    parser.add_argument("--max-index-patches", type=int, default=50000)
    parser.add_argument("--fit-patches", type=int, default=6000)
    parser.add_argument("--points-per-patch", type=int, default=96)
    parser.add_argument("--ridge", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=CFG.seed)
    return parser.parse_args()


def fingerprint_payload(args, n_points):
    payload = {
        "kind": "linear_temp_climatology",
        "feature_names": list(FEATURE_NAMES),
        "aorc_zarr": [str(p) for p in CFG.aorc_zarr],
        "topo_nc": str(CFG.topo_nc),
        "svf_nc": str(CFG.svf_nc),
        "stats_file": str(CFG.stats_file),
        "patch_size": int(args.patch_size),
        "index_stride": int(args.index_stride),
        "max_index_patches": int(args.max_index_patches),
        "fit_patches": int(args.fit_patches),
        "points_per_patch": int(args.points_per_patch),
        "ridge": float(args.ridge),
        "seed": int(args.seed),
        "n_points": int(n_points),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return payload


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    CFG.patch_size = args.patch_size
    CFG.index_stride = args.index_stride
    CFG.index_cache_version = args.index_cache_version
    CFG.max_patches = args.max_index_patches
    CFG.max_val_patches = min(1000, args.max_index_patches)
    CFG.output_dir = str(args.index_output_dir)
    CFG.seed = args.seed
    CFG.target_mode = "temperature"

    ds = AORCDataset(CFG, split="train")
    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(
        len(ds),
        size=min(args.fit_patches, len(ds)),
        replace=False,
    )

    n_feat = len(FEATURE_NAMES)
    xtx = np.zeros((n_feat, n_feat), dtype=np.float64)
    xty = np.zeros(n_feat, dtype=np.float64)
    xsum = np.zeros(n_feat, dtype=np.float64)
    ysum = 0.0
    yty = 0.0
    n_points = 0

    for count, ds_idx in enumerate(chosen, 1):
        zarr_idx, t_idx, i, j = ds.index[int(ds_idx)]
        half = ds.patch_size // 2
        lat_sl = slice(i - half, i + half)
        lon_sl = slice(j - half, j + half)
        sl = (lat_sl, lon_sl)

        raw = ds._get_aorc_ds(zarr_idx)["TMP_2maboveground"].isel(
            time=t_idx,
            latitude=lat_sl,
            longitude=lon_sl,
        ).values.astype(np.float32)
        valid = np.isfinite(raw)
        if not np.any(valid):
            continue

        patch_lat = ds.lat[i - half:i + half]
        patch_lon = ds.lon[j - half:j + half]
        timestamp = ds.zarr_times[zarr_idx][t_idx]
        ts = timestamp.astype("datetime64[s]").astype(datetime)

        topo = (ds.topo[sl] - ds.topo_mean) / ds.topo_std
        topo = np.nan_to_num(topo, nan=0.0, posinf=0.0, neginf=0.0)
        svf = np.nan_to_num(ds.svf[sl], nan=0.0, posinf=0.0, neginf=0.0)
        csza = compute_csza(patch_lat, patch_lon, ts)
        lat_lon_time = time_feature_maps(patch_lat, patch_lon, timestamp, CFG)
        features = build_climatology_features(topo, svf, csza, lat_lon_time)

        valid_flat = np.flatnonzero(valid.ravel())
        take = rng.choice(
            valid_flat,
            size=min(args.points_per_patch, len(valid_flat)),
            replace=False,
        )
        x = features.reshape(n_feat, -1)[:, take].T.astype(np.float64)
        y = raw.ravel()[take].astype(np.float64)

        xtx += x.T @ x
        xty += x.T @ y
        xsum += x.sum(axis=0)
        ysum += float(y.sum())
        yty += float(y @ y)
        n_points += int(len(y))

        if count == 1 or count % 250 == 0:
            print(
                f"fit patch {count:05d}/{len(chosen):05d} "
                f"points={n_points}",
                flush=True,
            )

    if n_points <= n_feat:
        raise RuntimeError(f"Not enough fit points: {n_points}")

    reg = np.eye(n_feat, dtype=np.float64) * float(args.ridge)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(xtx + reg, xty)
    resid_sum = ysum - float(xsum @ beta)
    resid_mean = resid_sum / n_points
    sse = yty - 2.0 * float(beta @ xty) + float(beta @ xtx @ beta)
    resid_var = max(sse / n_points - resid_mean**2, 1.0e-12)
    resid_std = float(np.sqrt(resid_var))

    payload = fingerprint_payload(args, n_points)
    np.savez(
        args.output,
        clim_beta=beta.astype(np.float32),
        feature_names=np.asarray(FEATURE_NAMES),
        resid_mean=np.asarray(resid_mean, dtype=np.float32),
        resid_std=np.asarray(resid_std, dtype=np.float32),
        ridge=np.asarray(args.ridge, dtype=np.float32),
        n_points=np.asarray(n_points, dtype=np.int64),
        climatology_fingerprint=np.asarray(payload["fingerprint"]),
        metadata_json=np.asarray(json.dumps(payload, sort_keys=True)),
    )
    print(f"Saved {args.output}", flush=True)
    print(f"n_points={n_points} resid_mean={resid_mean:.6f} resid_std={resid_std:.6f}")


if __name__ == "__main__":
    main()
