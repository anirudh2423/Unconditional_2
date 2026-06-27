"""
Compute normalization statistics for the no-ERA5 AORC temperature prior.

Outputs:
    norm_stats_temp_no_era5_prior.npz
"""

from pathlib import Path
import argparse
import hashlib
import json
import warnings

import numpy as np
import xarray as xr
from xarray.conventions import SerializationWarning

from config import CFG

warnings.filterwarnings(
    "ignore",
    message=r"variable .* has multiple fill values .* decoding all values to NaN\.",
    category=SerializationWarning,
)

N_AORC_SAMPLE_PER_ZARR = 25
STATS_VERSION = 1


def stats_metadata():
    payload = {
        "version": STATS_VERSION,
        "aorc_zarr": [str(p) for p in CFG.aorc_zarr],
        "topo_nc": str(CFG.topo_nc),
        "target_vars": list(CFG.target_vars),
        "seed": int(CFG.seed),
        "n_aorc_sample_per_zarr": int(N_AORC_SAMPLE_PER_ZARR),
        "conditioning": "topo_svf_csza_lat_lon_doy_hour_no_era5",
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return payload


def existing_stats_match(path, expected_meta):
    if not path.exists():
        return False
    try:
        stats = np.load(path, allow_pickle=False)
        found = str(stats["stats_fingerprint"])
    except Exception:
        return False
    return found == expected_meta["fingerprint"]


def compute_aorc_temp_stats():
    print("Computing AORC TMP_2maboveground stats...", flush=True)
    rng = np.random.default_rng(CFG.seed)
    count = 0
    sum_x = 0.0
    sum_x2 = 0.0

    for path in CFG.aorc_zarr:
        ds = xr.open_zarr(
            path,
            consolidated=False,
            drop_variables=[
                "APCP_surface",
                "DLWRF_surface",
                "DSWRF_surface",
                "PRES_surface",
                "SPFH_2maboveground",
                "UGRD_10maboveground",
                "VGRD_10maboveground",
            ],
        )
        t_count = ds.sizes["time"]
        t_sample = rng.choice(
            t_count,
            size=min(N_AORC_SAMPLE_PER_ZARR, t_count),
            replace=False,
        )
        for t in t_sample:
            slab = ds["TMP_2maboveground"].isel(time=int(t)).values
            valid = slab[~np.isnan(slab)].astype(np.float64)
            count += valid.size
            sum_x += valid.sum(dtype=np.float64)
            sum_x2 += np.square(valid, dtype=np.float64).sum(dtype=np.float64)
        ds.close()

    mean = sum_x / count
    var = sum_x2 / count - mean**2
    std = np.sqrt(max(var, 0.0))
    print(f"  AORC temp mean={mean:.6f} std={std:.6f}", flush=True)
    return float(mean), float(std)


def compute_topo_stats():
    print("Computing topo stats on AORC grid...", flush=True)
    ref_ds = xr.open_zarr(CFG.aorc_zarr[0], consolidated=False, drop_variables=CFG.target_vars)
    topo_ds = xr.open_dataset(CFG.topo_nc)
    topo_fine = (
        topo_ds["z"]
        .rename({"lat": "latitude", "lon": "longitude"})
        .interp(latitude=ref_ds.latitude, longitude=ref_ds.longitude, method="linear")
        .values.astype(np.float32)
    )
    ref_ds.close()
    topo_ds.close()
    valid = topo_fine[~np.isnan(topo_fine)]
    mean = float(valid.mean())
    std = float(valid.std())
    print(f"  Topo mean={mean:.6f} std={std:.6f}", flush=True)
    return mean, std


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="recompute even if stats fingerprint matches")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(CFG.stats_file)
    meta = stats_metadata()
    if not args.force and existing_stats_match(out, meta):
        print(f"Stats already match current config at {out}, skipping.", flush=True)
        return

    out.parent.mkdir(parents=True, exist_ok=True)
    temp_mean, temp_std = compute_aorc_temp_stats()
    topo_mean, topo_std = compute_topo_stats()

    np.savez(
        out,
        temp_mean=temp_mean,
        temp_std=temp_std,
        topo_mean=topo_mean,
        topo_std=topo_std,
        stats_fingerprint=meta["fingerprint"],
        stats_metadata=json.dumps(meta, sort_keys=True),
    )
    print(f"Saved -> {out}", flush=True)


if __name__ == "__main__":
    main()
