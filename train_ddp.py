"""Two-GPU DDP EDM training for the no-ERA5 AORC temperature prior."""

import argparse
import copy
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from config import CFG
from dataset import AORCDataset
from diffusion import EDM
from gpu_monitor import GPUMonitor
from model import build_model


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=CFG.device)
    parser.add_argument("--batch_size", type=int, default=CFG.batch_size)
    parser.add_argument("--grad_accum_steps", type=int, default=CFG.grad_accum_steps)
    parser.add_argument("--lr", type=float, default=CFG.lr)
    parser.add_argument("--weight_decay", type=float, default=CFG.weight_decay)
    parser.add_argument("--num_epochs", type=int, default=CFG.num_epochs)
    parser.add_argument("--max_steps", type=int, default=CFG.max_steps)
    parser.add_argument("--warmup_steps", type=int, default=CFG.warmup_steps)
    parser.add_argument("--cosine_lr", action="store_true")
    parser.add_argument("--num_workers", type=int, default=CFG.num_workers)
    parser.add_argument("--max_patches", type=int, default=CFG.max_patches)
    parser.add_argument("--max_val_patches", type=int, default=CFG.max_val_patches)
    parser.add_argument("--val_every", type=int, default=CFG.val_every)
    parser.add_argument("--save_every", type=int, default=CFG.save_every)
    parser.add_argument("--save_steps", type=int, default=CFG.save_steps)
    parser.add_argument("--output_dir", default=CFG.output_dir)
    parser.add_argument("--patch_size", type=int, default=CFG.patch_size)
    parser.add_argument("--index_stride", type=int, default=CFG.index_stride)
    parser.add_argument("--index_cache_version", type=int, default=CFG.index_cache_version)
    parser.add_argument("--base_ch", type=int, default=CFG.base_ch)
    parser.add_argument(
        "--target_mode",
        choices=("temperature", "linear_anomaly"),
        default=CFG.target_mode,
    )
    parser.add_argument("--linear_climatology_file", default=CFG.linear_climatology_file)
    parser.add_argument("--ema_decay", type=float, default=CFG.ema_decay)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_compile", action="store_true")
    return parser.parse_args()


def apply_overrides(args):
    CFG.device = args.device
    CFG.batch_size = args.batch_size
    CFG.grad_accum_steps = args.grad_accum_steps
    CFG.lr = args.lr
    CFG.weight_decay = args.weight_decay
    CFG.num_epochs = args.num_epochs
    CFG.max_steps = args.max_steps
    CFG.warmup_steps = args.warmup_steps
    CFG.cosine_lr = args.cosine_lr
    CFG.num_workers = args.num_workers
    CFG.max_patches = args.max_patches
    CFG.max_val_patches = args.max_val_patches
    CFG.val_every = args.val_every
    CFG.save_every = args.save_every
    CFG.save_steps = args.save_steps
    CFG.output_dir = args.output_dir
    CFG.patch_size = args.patch_size
    CFG.index_stride = args.index_stride
    CFG.index_cache_version = args.index_cache_version
    CFG.base_ch = args.base_ch
    CFG.target_mode = args.target_mode
    CFG.linear_climatology_file = args.linear_climatology_file
    CFG.ema_decay = args.ema_decay
    CFG.amp = CFG.amp and not args.no_amp
    CFG.compile_model = CFG.compile_model and not args.no_compile


def init_distributed():
    if "RANK" not in os.environ:
        raise RuntimeError("train_ddp.py must be launched with torchrun.")

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    try:
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
    except TypeError:
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def rank0_print(rank, *args):
    if rank == 0:
        print(*args, flush=True)


def stats_fingerprint(path):
    try:
        stats = np.load(path, allow_pickle=False)
        if "stats_fingerprint" in stats:
            return str(stats["stats_fingerprint"])
    except Exception:
        return "missing"
    return "unknown"


def file_fingerprint(path):
    if not path:
        return "none"
    path = Path(path)
    if not path.exists():
        return "missing"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_fingerprint(cfg):
    payload = {
        "task": "no_era5_aorc_temperature_prior_ddp",
        "masked_target_loss": True,
        "target_mode": str(getattr(cfg, "target_mode", "temperature")),
        "linear_climatology_file": str(getattr(cfg, "linear_climatology_file", "")),
        "linear_climatology_fingerprint": file_fingerprint(
            getattr(cfg, "linear_climatology_file", "")
        )
        if getattr(cfg, "target_mode", "temperature") == "linear_anomaly"
        else "none",
        "aorc_zarr": [str(p) for p in cfg.aorc_zarr],
        "stats_file": str(cfg.stats_file),
        "stats_fingerprint": stats_fingerprint(cfg.stats_file),
        "target_vars": list(cfg.target_vars),
        "patch_size": int(cfg.patch_size),
        "nan_threshold": float(cfg.nan_threshold),
        "index_stride": int(cfg.index_stride),
        "index_cache_version": int(getattr(cfg, "index_cache_version", 1)),
        "target_channels": int(cfg.target_channels),
        "cond_channels": int(cfg.cond_channels),
        "input_channels": int(cfg.input_channels),
        "base_ch": int(cfg.base_ch),
        "ch_mult": tuple(int(x) for x in cfg.ch_mult),
        "num_res_blocks": int(cfg.num_res_blocks),
        "attn_resolutions": tuple(int(x) for x in cfg.attn_resolutions),
        "conditioning": "topo_svf_csza_lat_lon_doy_hour_no_era5",
        "domain": {
            "lat_min": float(cfg.domain_lat_min),
            "lat_max": float(cfg.domain_lat_max),
            "lon_min_360": float(cfg.domain_lon_min_360),
            "lon_max_360": float(cfg.domain_lon_max_360),
        },
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def legacy_run_fingerprint(cfg):
    payload = {
        "task": "no_era5_aorc_temperature_prior_ddp",
        "masked_target_loss": True,
        "aorc_zarr": [str(p) for p in cfg.aorc_zarr],
        "stats_file": str(cfg.stats_file),
        "stats_fingerprint": stats_fingerprint(cfg.stats_file),
        "target_vars": list(cfg.target_vars),
        "patch_size": int(cfg.patch_size),
        "nan_threshold": float(cfg.nan_threshold),
        "index_stride": int(cfg.index_stride),
        "index_cache_version": int(getattr(cfg, "index_cache_version", 1)),
        "target_channels": int(cfg.target_channels),
        "cond_channels": int(cfg.cond_channels),
        "input_channels": int(cfg.input_channels),
        "conditioning": "topo_svf_csza_lat_lon_doy_hour_no_era5",
        "domain": {
            "lat_min": float(cfg.domain_lat_min),
            "lat_max": float(cfg.domain_lat_max),
            "lon_min_360": float(cfg.domain_lon_min_360),
            "lon_max_360": float(cfg.domain_lon_max_360),
        },
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def accepted_run_fingerprints(cfg):
    values = {run_fingerprint(cfg)}
    if (
        getattr(cfg, "target_mode", "temperature") == "temperature"
        and int(cfg.base_ch) == 64
    ):
        values.add(legacy_run_fingerprint(cfg))
    return values


def unpack_batch(batch):
    if len(batch) == 3:
        return batch
    cond, target = batch
    return cond, target, None


def distributed_mean(value, device, world_size):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.item() / world_size


def strip_compile_prefix(state_dict):
    if not any(key.startswith("_orig_mod.") for key in state_dict):
        return state_dict
    return {key.replace("_orig_mod.", "", 1): value for key, value in state_dict.items()}


def build_optimizer(params):
    if CFG.use_fused_optimizer and torch.cuda.is_available():
        try:
            return torch.optim.AdamW(
                params, lr=CFG.lr, weight_decay=CFG.weight_decay, fused=True
            )
        except TypeError:
            pass
    return torch.optim.AdamW(params, lr=CFG.lr, weight_decay=CFG.weight_decay)


def set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def scheduled_lr(step):
    max_steps = int(getattr(CFG, "max_steps", 0))
    warmup = int(getattr(CFG, "warmup_steps", 0))
    base_lr = float(CFG.lr)
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    if not getattr(CFG, "cosine_lr", False) or max_steps <= warmup:
        return base_lr
    progress = min(1.0, max(0.0, (step - warmup) / max(1, max_steps - warmup)))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_ema_model(raw_model):
    decay = float(getattr(CFG, "ema_decay", 0.0))
    if decay <= 0.0:
        return None
    ema_model = copy.deepcopy(raw_model)
    ema_model.eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    return ema_model


@torch.no_grad()
def update_ema_model(ema_model, raw_model):
    if ema_model is None:
        return
    decay = float(CFG.ema_decay)
    ema_params = dict(ema_model.named_parameters())
    raw_params = dict(raw_model.named_parameters())
    for name, ema_p in ema_params.items():
        ema_p.mul_(decay).add_(raw_params[name].detach(), alpha=1.0 - decay)
    ema_buffers = dict(ema_model.named_buffers())
    raw_buffers = dict(raw_model.named_buffers())
    for name, ema_b in ema_buffers.items():
        ema_b.copy_(raw_buffers[name])


def checkpoint_payload(epoch, global_step, fingerprint, raw_model, ema_model, optimizer=None):
    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "run_fingerprint": fingerprint,
        "model": raw_model.state_dict(),
        "ema_model": ema_model.state_dict() if ema_model is not None else None,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    return payload


def make_ddp(model, local_rank):
    kwargs = {
        "device_ids": [local_rank],
        "output_device": local_rank,
        "gradient_as_bucket_view": True,
    }
    try:
        return DDP(model, static_graph=True, **kwargs)
    except TypeError:
        return DDP(model, **kwargs)


def ensure_stats_file():
    stats_path = Path(CFG.stats_file)
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Missing stats file {stats_path}. Run python compute_stats_temp.py first."
        )


def ddp_barrier(local_rank):
    try:
        dist.barrier(device_ids=[local_rank])
    except TypeError:
        dist.barrier()


def build_datasets_with_rank0_cache(rank, local_rank):
    if rank == 0:
        AORCDataset(CFG, split="train")
        AORCDataset(CFG, split="val")
    ddp_barrier(local_rank)
    train_ds = AORCDataset(CFG, split="train")
    val_ds = AORCDataset(CFG, split="val")
    ddp_barrier(local_rank)
    return train_ds, val_ds


def configure_torch():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def train():
    args = parse_args()
    apply_overrides(args)

    rank, local_rank, world_size, device = init_distributed()
    configure_torch()
    torch.manual_seed(CFG.seed + rank)
    np.random.seed(CFG.seed + rank)

    out_dir = Path(CFG.output_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    ddp_barrier(local_rank)

    ensure_stats_file()
    fingerprint = run_fingerprint(CFG)
    accepted_fingerprints = accepted_run_fingerprints(CFG)

    rank0_print(rank, "=== No-ERA5 AORC temperature prior DDP training ===")
    rank0_print(rank, f"  world_size        : {world_size}")
    rank0_print(rank, f"  per_gpu_batch     : {CFG.batch_size}")
    rank0_print(rank, f"  global_batch      : {CFG.batch_size * world_size * CFG.grad_accum_steps}")
    rank0_print(rank, f"  max_patches       : {CFG.max_patches}")
    rank0_print(rank, f"  max_val_patches   : {CFG.max_val_patches}")
    rank0_print(rank, f"  epochs            : {CFG.num_epochs}")
    rank0_print(rank, f"  max_steps         : {CFG.max_steps}")
    rank0_print(rank, f"  save_steps        : {CFG.save_steps}")
    rank0_print(rank, f"  lr                : {CFG.lr}")
    rank0_print(rank, f"  weight_decay      : {CFG.weight_decay}")
    rank0_print(rank, f"  warmup_steps      : {CFG.warmup_steps}")
    rank0_print(rank, f"  cosine_lr         : {CFG.cosine_lr}")
    rank0_print(rank, f"  patch_size        : {CFG.patch_size}")
    rank0_print(rank, f"  index_stride      : {CFG.index_stride}")
    rank0_print(rank, f"  base_ch           : {CFG.base_ch}")
    rank0_print(rank, f"  target_mode       : {CFG.target_mode}")
    rank0_print(rank, f"  climatology_file  : {CFG.linear_climatology_file}")
    rank0_print(rank, f"  ema_decay         : {CFG.ema_decay}")
    rank0_print(rank, f"  amp               : {CFG.amp} ({CFG.amp_dtype})")
    rank0_print(rank, f"  compile           : {CFG.compile_model}")
    rank0_print(rank, f"  output_dir        : {CFG.output_dir}")
    rank0_print(rank, f"  run_fingerprint   : {fingerprint}")

    rank0_print(rank, "Building datasets/index cache...")
    train_ds, val_ds = build_datasets_with_rank0_cache(rank, local_rank)

    train_sampler = DistributedSampler(
        train_ds,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=CFG.seed,
        drop_last=True,
    )
    val_sampler = DistributedSampler(
        val_ds,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        seed=CFG.seed,
        drop_last=True,
    )

    loader_kwargs = {
        "num_workers": CFG.num_workers,
        "pin_memory": True,
        "persistent_workers": CFG.num_workers > 0,
        "sampler": train_sampler,
        "drop_last": True,
    }
    if CFG.num_workers > 0:
        loader_kwargs["prefetch_factor"] = CFG.prefetch_factor

    train_dl = DataLoader(train_ds, batch_size=CFG.batch_size, **loader_kwargs)
    val_loader_kwargs = dict(loader_kwargs)
    val_loader_kwargs["sampler"] = val_sampler
    val_loader_kwargs["drop_last"] = True
    val_dl = DataLoader(val_ds, batch_size=CFG.batch_size, **val_loader_kwargs)

    rank0_print(rank, f"Train patches: {len(train_ds)}  Val patches: {len(val_ds)}")
    rank0_print(rank, f"Train steps/rank/epoch: {len(train_dl)}")

    raw_model = build_model().to(device)
    raw_model = raw_model.to(memory_format=torch.channels_last)

    ckpt_path = out_dir / "last.pt"
    ckpt = None
    start_epoch = 0
    global_step = 0
    if ckpt_path.exists():
        rank0_print(rank, f"Found checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device)
        if ckpt.get("run_fingerprint") in accepted_fingerprints:
            raw_model.load_state_dict(strip_compile_prefix(ckpt["model"]))
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            global_step = int(ckpt.get("global_step", 0))
            rank0_print(rank, f"Resuming from epoch {start_epoch}, global_step {global_step}")
        else:
            rank0_print(rank, "Checkpoint fingerprint mismatch; starting from scratch.")
            ckpt = None

    ema_model = build_ema_model(raw_model)
    if ckpt is not None and ema_model is not None and "ema_model" in ckpt:
        try:
            ema_model.load_state_dict(strip_compile_prefix(ckpt["ema_model"]))
            rank0_print(rank, "EMA state restored.")
        except Exception as exc:
            rank0_print(rank, f"EMA restore failed ({exc}); reinitializing EMA from model.")
            ema_model.load_state_dict(raw_model.state_dict())

    model_for_train = raw_model
    if CFG.compile_model:
        try:
            model_for_train = torch.compile(raw_model, mode="reduce-overhead")
            rank0_print(rank, "Model compiled with torch.compile(mode='reduce-overhead').")
        except Exception as exc:
            rank0_print(rank, f"torch.compile failed ({exc}); continuing uncompiled.")

    ddp_model = make_ddp(model_for_train, local_rank)
    optimizer = build_optimizer(ddp_model.parameters())
    if ckpt is not None and "optimizer" in ckpt:
        try:
            optimizer.load_state_dict(ckpt["optimizer"])
            rank0_print(rank, "Optimizer state restored.")
        except Exception as exc:
            rank0_print(rank, f"Optimizer restore failed ({exc}); using fresh optimizer.")

    edm = EDM(sigma_data=1.0)
    amp_dtype = torch.bfloat16 if CFG.amp_dtype == "bf16" else torch.float16
    use_scaler = CFG.amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    writer = None
    monitor = None
    if rank == 0:
        tb_dir = out_dir / "tb_logs"
        writer = SummaryWriter(log_dir=str(tb_dir))
        monitor = GPUMonitor(gpu_id=0, interval=1.0, window=10)
        rank0_print(rank, f"TensorBoard logs -> {tb_dir}")
        rank0_print(rank, "GPU monitor on physical GPU 0 started.")

    accum = max(1, int(CFG.grad_accum_steps))
    train_loss = float("nan")
    val_loss = float("nan")

    try:
        for epoch in range(start_epoch, CFG.num_epochs):
            train_sampler.set_epoch(epoch)
            ddp_model.train()
            optimizer.zero_grad(set_to_none=True)
            local_epoch_loss = 0.0
            local_step_count = 0
            t0 = time.time()
            last_log = t0

            for step, batch in enumerate(train_dl):
                cond, target, mask = unpack_batch(batch)
                cond = cond.to(device, non_blocking=True).contiguous(
                    memory_format=torch.channels_last
                )
                target = target.to(device, non_blocking=True).contiguous(
                    memory_format=torch.channels_last
                )
                if mask is not None:
                    mask = mask.to(device, non_blocking=True).contiguous(
                        memory_format=torch.channels_last
                    )

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=CFG.amp):
                    loss = edm.loss(ddp_model, target, cond, mask=mask) / accum

                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                do_step = (step + 1) % accum == 0 or (step + 1) == len(train_dl)
                if do_step:
                    current_lr = scheduled_lr(global_step)
                    set_optimizer_lr(optimizer, current_lr)
                    if use_scaler:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), CFG.grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), CFG.grad_clip)
                        optimizer.step()
                    update_ema_model(ema_model, raw_model)
                    optimizer.zero_grad(set_to_none=True)

                step_loss = float(loss.detach().item() * accum)
                local_epoch_loss += step_loss
                local_step_count += 1
                global_step += 1

                if rank == 0 and writer is not None:
                    writer.add_scalar("loss/train_step_rank0", step_loss, global_step)
                    writer.add_scalar("lr", optimizer.param_groups[0]["lr"], global_step)

                if (
                    rank == 0
                    and CFG.save_steps
                    and global_step > 0
                    and global_step % CFG.save_steps == 0
                ):
                    step_ckpt = out_dir / f"ckpt_step{global_step:06d}.pt"
                    tmp_ckpt = step_ckpt.with_suffix(".tmp")
                    torch.save(
                        checkpoint_payload(
                            epoch,
                            global_step,
                            fingerprint,
                            raw_model,
                            ema_model,
                        ),
                        tmp_ckpt,
                    )
                    tmp_ckpt.replace(step_ckpt)
                    print(f"Saved step checkpoint -> {step_ckpt}", flush=True)

                if rank == 0 and step % CFG.log_every == 0:
                    now = time.time()
                    secs = max(now - last_log, 1e-6)
                    global_sps = (
                        CFG.log_every * CFG.batch_size * world_size / secs if step else 0.0
                    )
                    gpu_str = (
                        monitor.log_and_warn(step, CFG.gpu_util_low, CFG.gpu_util_high)
                        if monitor is not None
                        else "gpu monitor unavailable"
                    )
                    print(
                        f"epoch {epoch:03d} step {step:05d}/{len(train_dl)} "
                        f"loss {step_loss:.6f} global_sps {global_sps:.1f} | {gpu_str}",
                        flush=True,
                    )
                    last_log = now

                if CFG.max_steps and global_step >= CFG.max_steps:
                    break

            local_train_loss = local_epoch_loss / max(1, local_step_count)
            train_loss = distributed_mean(local_train_loss, device, world_size)

            do_val = (
                epoch == start_epoch
                or (epoch + 1) % CFG.val_every == 0
                or (epoch + 1) == CFG.num_epochs
            )
            val_loss = float("nan")
            if do_val:
                eval_model = ema_model if ema_model is not None else ddp_model
                eval_model.eval()
                local_val_loss = 0.0
                with torch.no_grad():
                    for batch in val_dl:
                        cond, target, mask = unpack_batch(batch)
                        cond = cond.to(device, non_blocking=True).contiguous(
                            memory_format=torch.channels_last
                        )
                        target = target.to(device, non_blocking=True).contiguous(
                            memory_format=torch.channels_last
                        )
                        if mask is not None:
                            mask = mask.to(device, non_blocking=True).contiguous(
                                memory_format=torch.channels_last
                            )
                        with torch.autocast(
                            device_type="cuda", dtype=amp_dtype, enabled=CFG.amp
                        ):
                            local_val_loss += edm.loss(eval_model, target, cond, mask=mask).item()
                local_val_loss /= max(1, len(val_dl))
                val_loss = distributed_mean(local_val_loss, device, world_size)

            elapsed = time.time() - t0
            if rank == 0:
                if writer is not None:
                    writer.add_scalar("loss/train_epoch", train_loss, epoch)
                    if np.isfinite(val_loss):
                        writer.add_scalar("loss/val_epoch", val_loss, epoch)
                val_text = f"{val_loss:.6f}" if np.isfinite(val_loss) else "skipped"
                print(
                    f"Epoch {epoch:03d} | train {train_loss:.6f} | "
                    f"val {val_text} | {elapsed:.1f}s",
                    flush=True,
                )

                torch.save(
                    checkpoint_payload(
                        epoch,
                        global_step,
                        fingerprint,
                        raw_model,
                        ema_model,
                        optimizer=optimizer,
                    ),
                    ckpt_path,
                )
                if (epoch + 1) % CFG.save_every == 0:
                    torch.save(
                        checkpoint_payload(
                            epoch,
                            global_step,
                            fingerprint,
                            raw_model,
                            ema_model,
                        ),
                        out_dir / f"ckpt_epoch{epoch:03d}.pt",
                    )

            if CFG.max_steps and global_step >= CFG.max_steps:
                rank0_print(rank, f"Reached max_steps={CFG.max_steps}; stopping.")
                break

        if rank == 0 and writer is not None:
            writer.add_hparams(
                {
                    "lr": CFG.lr,
                    "per_gpu_batch": CFG.batch_size,
                    "global_batch": CFG.batch_size * world_size * CFG.grad_accum_steps,
                    "epochs": CFG.num_epochs,
                    "max_steps": CFG.max_steps,
                    "base_ch": CFG.base_ch,
                    "target_mode": CFG.target_mode,
                    "ema_decay": CFG.ema_decay,
                    "sampler": CFG.sampler,
                },
                {
                    "hparam/final_train_loss": train_loss,
                    "hparam/final_val_loss": val_loss,
                },
            )
    finally:
        if writer is not None:
            writer.close()
        if monitor is not None:
            monitor.stop()
        dist.destroy_process_group()


if __name__ == "__main__":
    train()
