# Unconditional_Diffusion

No-ERA5 AORC 2 m temperature diffusion prior.

This pipeline removes the low-resolution ERA5 conditioning channel. It still
conditions on high-resolution/static and calendar context, so it is a
high-resolution AORC prior rather than a blind sampler.

## Data Contract

- Target: AORC `TMP_2maboveground` from the 2020 Jan-Jun and Jul-Dec Zarr stores in `config.py`.
- Conditioning: topography, SVF, solar zenith cosine, normalized lat/lon, day-of-year sin/cos, hour sin/cos.
- ERA5: not read by the dataset and not passed to the network.
- Target NaNs are masked out of the EDM loss.
- Spatial bounds are kept to the prior USA/ERA5-covered domain for fair comparison.

## Fresh Run

Run from this directory:

```bash
/home/scdlds_anirudhavireddy/.conda/envs/diffusion/bin/python compute_stats_temp.py
bash train_ddp_job.sh
```

Monitor:

```bash
tail -f runs/temp_no_era5_prior_ddp/train.log
tensorboard --logdir runs/temp_no_era5_prior_ddp/tb_logs --port 6006
```

The DDP trainer fingerprints the data, stats, model I/O channel contract, and
loss configuration. If those change, it starts a fresh run instead of resuming
an incompatible checkpoint.
