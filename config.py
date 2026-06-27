from dataclasses import dataclass, field


@dataclass
class Config:
    # --- Data ---
    aorc_zarr: list = field(default_factory=lambda: [
        "/Datastorage/scdlds_anirudhavireddy/aorc_2020_jan_jun_3hr.zarr",
        "/Datastorage/scdlds_anirudhavireddy/aorc_2020_jul_dec_3hr.zarr",
    ])
    topo_nc: str = (
        "/Datastorage/scdlds_anirudhavireddy/diffusion/us_topography_diffusion/"
        "data/topography/ETOPO_2022_v1_60s_N90W180_bed.nc"
    )
    svf_nc: str = "/Datastorage/scdlds_anirudhavireddy/Scipts_Training/svf_conus.nc"
    stats_file: str = (
        "/Datastorage/scdlds_anirudhavireddy/Unconditional_2/"
        "norm_stats_temp_no_era5_prior.npz"
    )
    output_dir: str = (
        "/Datastorage/scdlds_anirudhavireddy/Unconditional_2/"
        "runs/temp_no_era5_prior_ddp"
    )
    plots_dir: str = (
        "/Datastorage/scdlds_anirudhavireddy/Unconditional_2/Plots"
    )

    target_vars: list = field(default_factory=lambda: ["TMP_2maboveground"])
    target_channels: int = 1
    patch_size: int = 256
    target_mode: str = "temperature"  # "temperature" or "linear_anomaly"
    linear_climatology_file: str = ""

    # No ERA5 channels. Conditioning is topo, SVF, CSZA, lat, lon, doy sin/cos,
    # hour sin/cos. This is a high-res AORC prior, not ERA5-conditioned.
    cond_channels: int = 9
    input_channels: int = 10

    # Match the previous USA/ERA5-covered spatial domain for fair comparison,
    # but do not read ERA5.
    domain_lat_min: float = 24.0
    domain_lat_max: float = 50.0
    domain_lon_min_360: float = 235.0
    domain_lon_max_360: float = 293.5

    val_fraction: float = 0.1
    nan_threshold: float = 0.05
    index_stride: int = 128
    index_cache_version: int = 1

    eval_num_samples: int = 64
    eval_panel_samples: int = 4
    eval_ensemble_size: int = 64
    eval_ensemble_batch_size: int = 8

    # Normalisation stats; compute_stats_temp.py overwrites these at runtime.
    temp_mean: float = 290.0
    temp_std: float = 12.0
    topo_mean: float = -833.606
    topo_std: float = 2315.990

    # --- Diffusion / sampling ---
    sampler: str = "edm"
    sample_steps: int = 32
    lcm_steps: int = 4

    # --- Model ---
    base_ch: int = 64
    ch_mult: tuple = (1, 2, 4, 8)
    num_res_blocks: int = 2
    attn_resolutions: tuple = (32, 16)

    # --- Training ---
    max_patches: int = 50000
    max_val_patches: int = 3000
    batch_size: int = 64          # per GPU under DDP
    grad_accum_steps: int = 1
    lr: float = 1.5e-4            # global batch 128 on two GPUs
    weight_decay: float = 0.0
    num_epochs: int = 100
    max_steps: int = 0             # 0 means run full epochs
    warmup_steps: int = 0
    cosine_lr: bool = False
    num_workers: int = 6          # per rank
    prefetch_factor: int = 4
    grad_clip: float = 1.0
    save_every: int = 10
    save_steps: int = 0
    val_every: int = 10
    log_every: int = 10
    seed: int = 42
    amp: bool = True
    amp_dtype: str = "bf16"
    device: str = "cuda"
    compile_model: bool = True
    use_fused_optimizer: bool = True
    ema_decay: float = 0.0

    # --- GPU monitoring ---
    gpu_util_low: int = 90
    gpu_util_high: int = 98


CFG = Config()
