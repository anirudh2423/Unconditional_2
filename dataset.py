from datetime import datetime
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import torch
import xarray as xr
from torch.utils.data import Dataset
from xarray.conventions import SerializationWarning

from temperature_climatology import build_climatology_features, predict_linear_climatology

warnings.filterwarnings(
    "ignore",
    message=r"variable .* has multiple fill values .* decoding all values to NaN\.",
    category=SerializationWarning,
)


AORC_VARS = (
    "APCP_surface",
    "DLWRF_surface",
    "DSWRF_surface",
    "PRES_surface",
    "SPFH_2maboveground",
    "TMP_2maboveground",
    "UGRD_10maboveground",
    "VGRD_10maboveground",
)


def compute_csza(lat, lon, time):
    doy = time.timetuple().tm_yday
    hour_utc = time.hour + time.minute / 60.0
    decl = np.radians(23.45 * np.sin(np.radians(360 / 365 * (doy - 81))))
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    hour_angle = np.radians(15 * (hour_utc + lon_grid / 15.0 - 12))
    lat_r = np.radians(lat_grid)
    csza = (
        np.sin(lat_r) * np.sin(decl)
        + np.cos(lat_r) * np.cos(decl) * np.cos(hour_angle)
    )
    return np.clip(csza, 0, 1).astype(np.float32)


def time_feature_maps(lat, lon, timestamp, cfg):
    ts = timestamp.astype("datetime64[s]").astype(datetime)
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    lon_signed = ((lon_grid + 180.0) % 360.0) - 180.0

    lat_center = 0.5 * (cfg.domain_lat_min + cfg.domain_lat_max)
    lat_half = max(1.0, 0.5 * (cfg.domain_lat_max - cfg.domain_lat_min))
    lon_min_signed = ((cfg.domain_lon_min_360 + 180.0) % 360.0) - 180.0
    lon_max_signed = ((cfg.domain_lon_max_360 + 180.0) % 360.0) - 180.0
    lon_center = 0.5 * (lon_min_signed + lon_max_signed)
    lon_half = max(1.0, 0.5 * (lon_max_signed - lon_min_signed))

    lat_norm = np.clip((lat_grid - lat_center) / lat_half, -2.0, 2.0)
    lon_norm = np.clip((lon_signed - lon_center) / lon_half, -2.0, 2.0)

    doy_phase = 2.0 * np.pi * (ts.timetuple().tm_yday - 1) / 366.0
    hour_phase = 2.0 * np.pi * (ts.hour + ts.minute / 60.0) / 24.0
    shape = lat_grid.shape
    return [
        lat_norm.astype(np.float32),
        lon_norm.astype(np.float32),
        np.full(shape, np.sin(doy_phase), dtype=np.float32),
        np.full(shape, np.cos(doy_phase), dtype=np.float32),
        np.full(shape, np.sin(hour_phase), dtype=np.float32),
        np.full(shape, np.cos(hour_phase), dtype=np.float32),
    ]


def _open_aorc(path, target_vars):
    keep = set(target_vars)
    drop_variables = [v for v in AORC_VARS if v not in keep]
    return xr.open_zarr(path, consolidated=False, drop_variables=drop_variables)


def _as_seconds(values):
    return values.astype("datetime64[s]")


def _index_cache_metadata(cfg):
    payload = {
        "version": getattr(cfg, "index_cache_version", 1),
        "aorc_zarr": [str(p) for p in cfg.aorc_zarr],
        "target_vars": list(cfg.target_vars),
        "patch_size": int(cfg.patch_size),
        "nan_threshold": float(cfg.nan_threshold),
        "index_stride": int(cfg.index_stride),
        "seed": int(cfg.seed),
        "domain": {
            "lat_min": float(cfg.domain_lat_min),
            "lat_max": float(cfg.domain_lat_max),
            "lon_min_360": float(cfg.domain_lon_min_360),
            "lon_max_360": float(cfg.domain_lon_max_360),
        },
        "conditioning": "topo_svf_csza_lat_lon_doy_hour_no_era5",
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["fingerprint"] = hashlib.sha256(encoded).hexdigest()
    return payload


def build_valid_index(
    zarr_paths,
    target_vars,
    patch_size,
    nan_threshold=0.05,
    stride=128,
    seed=42,
    lat=None,
    lon=None,
    domain_lat_min=None,
    domain_lat_max=None,
    domain_lon_min_360=None,
    domain_lon_max_360=None,
):
    rng = np.random.default_rng(seed)
    half = patch_size // 2
    valid = []

    for zarr_idx, path in enumerate(zarr_paths):
        print(f"  Building spatial mask from zarr {zarr_idx}: {path}", flush=True)
        ds = _open_aorc(path, target_vars)
        t_count = ds.sizes["time"]
        height = ds.sizes["latitude"]
        width = ds.sizes["longitude"]

        ref_t = t_count // 2
        ref_slabs = [ds[v][ref_t].values for v in target_vars]

        valid_centers = []
        for i in range(half, height - half, stride):
            patch_lat = lat[i - half:i + half]
            if domain_lat_min is not None:
                if patch_lat.min() < domain_lat_min or patch_lat.max() > domain_lat_max:
                    continue

            for j in range(half, width - half, stride):
                patch_lon_360 = np.mod(lon[j - half:j + half], 360.0)
                if domain_lon_min_360 is not None:
                    if (
                        patch_lon_360.min() < domain_lon_min_360
                        or patch_lon_360.max() > domain_lon_max_360
                    ):
                        continue

                patches = [
                    slab[i - half:i + half, j - half:j + half]
                    for slab in ref_slabs
                ]
                if all(np.isnan(p).mean() < nan_threshold for p in patches):
                    valid_centers.append((i, j))

        print(
            f"    Valid spatial centres: {len(valid_centers)} x {t_count} timesteps",
            flush=True,
        )
        for t in range(t_count):
            for i, j in valid_centers:
                valid.append((zarr_idx, t, i, j))

        ds.close()

    rng.shuffle(valid)
    return valid


class AORCTemperaturePriorDataset(Dataset):
    def __init__(self, cfg, split="train"):
        self.cfg = cfg
        self.patch_size = cfg.patch_size
        self.zarr_paths = cfg.aorc_zarr
        self.target_vars = cfg.target_vars
        self._aorc_ds_list = [None] * len(self.zarr_paths)

        ds0 = _open_aorc(self.zarr_paths[0], self.target_vars)
        self.lat = ds0.latitude.values.astype(np.float64)
        self.lon = ds0.longitude.values.astype(np.float64)
        ds0.close()

        self.zarr_times = []
        for path in self.zarr_paths:
            ds = _open_aorc(path, self.target_vars)
            self.zarr_times.append(_as_seconds(ds.time.values))
            ds.close()

        topo_ds = xr.open_dataset(cfg.topo_nc)
        self.topo = (
            topo_ds["z"]
            .rename({"lat": "latitude", "lon": "longitude"})
            .interp(latitude=self.lat, longitude=self.lon, method="linear")
            .values.astype(np.float32)
        )
        topo_ds.close()

        svf_ds = xr.open_dataset(cfg.svf_nc)
        self.svf = svf_ds["svf"].values.astype(np.float32)
        svf_ds.close()

        cache_version = getattr(cfg, "index_cache_version", 1)
        index_cache = Path(cfg.output_dir) / f"valid_no_era5_index_v{cache_version}.npy"
        index_meta = index_cache.with_suffix(".json")
        expected_meta = _index_cache_metadata(cfg)
        use_cache = False
        if index_cache.exists() and index_meta.exists():
            try:
                found_meta = json.loads(index_meta.read_text())
                use_cache = found_meta.get("fingerprint") == expected_meta["fingerprint"]
            except (OSError, json.JSONDecodeError):
                use_cache = False

        if use_cache:
            self.index = np.load(index_cache, allow_pickle=True).tolist()
        else:
            print("Building valid patch index for no-ERA5 AORC temperature prior...", flush=True)
            self.index = build_valid_index(
                self.zarr_paths,
                self.target_vars,
                self.patch_size,
                cfg.nan_threshold,
                stride=cfg.index_stride,
                seed=cfg.seed,
                lat=self.lat,
                lon=self.lon,
                domain_lat_min=cfg.domain_lat_min,
                domain_lat_max=cfg.domain_lat_max,
                domain_lon_min_360=cfg.domain_lon_min_360,
                domain_lon_max_360=cfg.domain_lon_max_360,
            )
            index_cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(index_cache, self.index)
            index_meta.write_text(json.dumps(expected_meta, indent=2, sort_keys=True))
        print(f"Total valid patches: {len(self.index)}", flush=True)

        offsets = [0]
        for zt in self.zarr_times:
            offsets.append(offsets[-1] + len(zt))

        def global_t(zarr_idx, t_in_zarr):
            return offsets[zarr_idx] + t_in_zarr

        all_global_t = sorted(set(global_t(z, t) for z, t, _, _ in self.index))
        n_val = max(1, int(len(all_global_t) * cfg.val_fraction))
        t_set = (
            set(all_global_t[:-n_val]) if split == "train"
            else set(all_global_t[-n_val:])
        )
        self.index = [
            (z, t, i, j)
            for z, t, i, j in self.index
            if global_t(z, t) in t_set
        ]

        cap = cfg.max_patches if split == "train" else cfg.max_val_patches
        if cap and len(self.index) > cap:
            rng = np.random.default_rng(cfg.seed)
            idxs = rng.choice(len(self.index), size=cap, replace=False)
            self.index = [self.index[k] for k in idxs]
        print(f"  {split} patches after subsample: {len(self.index)}", flush=True)

        stats = np.load(cfg.stats_file)
        self.temp_mean = float(stats["temp_mean"])
        self.temp_std = float(stats["temp_std"])
        self.topo_mean = float(stats["topo_mean"])
        self.topo_std = float(stats["topo_std"])
        self.target_mode = getattr(cfg, "target_mode", "temperature")
        self.clim_beta = None
        self.resid_mean = 0.0
        self.resid_std = 1.0
        if self.target_mode == "linear_anomaly":
            clim_path = Path(getattr(cfg, "linear_climatology_file", ""))
            if not clim_path.exists():
                raise FileNotFoundError(
                    f"target_mode='linear_anomaly' requires {clim_path}."
                )
            clim = np.load(clim_path, allow_pickle=False)
            self.clim_beta = clim["clim_beta"].astype(np.float32)
            self.resid_mean = float(clim["resid_mean"])
            self.resid_std = max(float(clim["resid_std"]), 1e-6)

    def _get_aorc_ds(self, zarr_idx):
        if self._aorc_ds_list[zarr_idx] is None:
            print(f"OPENING AORC ZARR {zarr_idx} IN WORKER", flush=True)
            self._aorc_ds_list[zarr_idx] = _open_aorc(
                self.zarr_paths[zarr_idx], self.target_vars
            )
        return self._aorc_ds_list[zarr_idx]

    def __len__(self):
        return len(self.index)

    def linear_climatology_patch(self, zarr_idx, t_idx, i, j):
        if self.target_mode != "linear_anomaly":
            return None
        half = self.patch_size // 2
        lat_sl = slice(i - half, i + half)
        lon_sl = slice(j - half, j + half)
        sl = (lat_sl, lon_sl)
        patch_lat = self.lat[i - half:i + half]
        patch_lon = self.lon[j - half:j + half]
        timestamp = self.zarr_times[zarr_idx][t_idx]
        topo = (self.topo[sl] - self.topo_mean) / self.topo_std
        topo = np.nan_to_num(topo, nan=0.0, posinf=0.0, neginf=0.0)
        svf = np.nan_to_num(self.svf[sl], nan=0.0, posinf=0.0, neginf=0.0)
        ts = timestamp.astype("datetime64[s]").astype(datetime)
        csza = compute_csza(patch_lat, patch_lon, ts)
        lat_lon_time = time_feature_maps(patch_lat, patch_lon, timestamp, self.cfg)
        features = build_climatology_features(topo, svf, csza, lat_lon_time)
        return predict_linear_climatology(features, self.clim_beta)

    def normalized_to_kelvin(self, values, zarr_idx, t_idx, i, j):
        arr = np.asarray(values, dtype=np.float32)
        if self.target_mode == "linear_anomaly":
            clim = self.linear_climatology_patch(zarr_idx, t_idx, i, j)
            while clim.ndim < arr.ndim:
                clim = clim[None, ...]
            return arr * self.resid_std + self.resid_mean + clim
        return arr * self.temp_std + self.temp_mean

    def __getitem__(self, idx):
        zarr_idx, t_idx, i, j = self.index[idx]
        half = self.patch_size // 2
        lat_sl = slice(i - half, i + half)
        lon_sl = slice(j - half, j + half)
        sl = (lat_sl, lon_sl)

        ds = self._get_aorc_ds(zarr_idx)
        temp_raw = ds["TMP_2maboveground"].isel(
            time=t_idx, latitude=lat_sl, longitude=lon_sl
        ).values.astype(np.float32)
        target_mask = np.isfinite(temp_raw)

        target_mask = target_mask.astype(np.float32)

        patch_lat = self.lat[i - half:i + half]
        patch_lon = self.lon[j - half:j + half]
        timestamp = self.zarr_times[zarr_idx][t_idx]

        topo = (self.topo[sl] - self.topo_mean) / self.topo_std
        topo = np.nan_to_num(topo, nan=0.0, posinf=0.0, neginf=0.0)
        svf = np.nan_to_num(self.svf[sl], nan=0.0, posinf=0.0, neginf=0.0)
        ts = timestamp.astype("datetime64[s]").astype(datetime)
        csza = compute_csza(patch_lat, patch_lon, ts)
        lat_lon_time = time_feature_maps(patch_lat, patch_lon, timestamp, self.cfg)
        clim_features = None

        if self.target_mode == "linear_anomaly":
            clim_features = build_climatology_features(topo, svf, csza, lat_lon_time)
            clim = predict_linear_climatology(clim_features, self.clim_beta)
            temp = (temp_raw - clim - self.resid_mean) / self.resid_std
        else:
            temp = (temp_raw - self.temp_mean) / self.temp_std
        temp = np.where(target_mask.astype(bool), temp, 0.0)
        temp = np.nan_to_num(temp, nan=0.0, posinf=0.0, neginf=0.0)

        target = temp[None, :, :]
        mask = target_mask[None, :, :]
        cond = np.stack([topo, svf, csza, *lat_lon_time], axis=0)

        return (
            torch.from_numpy(np.ascontiguousarray(cond.astype(np.float32))),
            torch.from_numpy(np.ascontiguousarray(target.astype(np.float32))),
            torch.from_numpy(np.ascontiguousarray(mask.astype(np.float32))),
        )


AORCDataset = AORCTemperaturePriorDataset
