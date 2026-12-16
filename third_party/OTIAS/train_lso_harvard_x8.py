import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from model.otias import otias_h_x8
from tools.lso_cave_dataset import LsoCaveX4Dataset
from tools.split import model_fuse_patchwise


DEFAULT_ROOT = "data/Harvard_x8"


def parse_args():
    parser = argparse.ArgumentParser(description="Train OTIAS on LSO Harvard x8 HSI-SR data (LSO gaussian degradation; LR read straight from (with_up) h5, same protocol as train_lso_cave_x8.py)")
    parser.add_argument("--data-root", default=DEFAULT_ROOT)
    parser.add_argument("--train-file", default="train_harvard(with_up)x8.h5")
    parser.add_argument("--val-file", default="validation_harvard(with_up)x8.h5")
    parser.add_argument("--test-file", default="test_harvardv3(with_up)x8.h5")
    parser.add_argument("--output-dir", default="runs/lso_harvard_x8_full")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--start-epoch", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-train-iters", type=int, default=0, help="0 means a full epoch")
    parser.add_argument("--val-max-batches", type=int, default=20, help="0 means all validation batches")
    parser.add_argument("--eval-test-samples", type=int, default=0)
    parser.add_argument("--test-patch-size", type=int, default=64)
    parser.add_argument("--test-stride", type=int, default=64)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--resume", default="")
    parser.add_argument("--save-every", type=int, default=0)
    return parser.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_file(root, name):
    path = Path(name)
    if not path.is_absolute():
        path = Path(root) / name
    return path


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def psnr_batch(pred, target, max_val=1.0):
    mse = torch.mean((pred - target) ** 2, dim=(1, 2, 3)).clamp_min(1e-12)
    return 20.0 * torch.log10(torch.tensor(max_val, device=pred.device)) - 10.0 * torch.log10(mse)


def make_loader(dataset, batch_size, shuffle, num_workers):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def evaluate_patches(model, loader, criterion, device, max_batches=0):
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            rgb, lrhsi, hsi_up, gt = [x.to(device, non_blocking=True) for x in batch]
            out = model(rgb, hsi_up, lrhsi)
            loss = criterion(out, gt)
            batch_size = gt.shape[0]
            total_loss += loss.item() * batch_size
            total_psnr += psnr_batch(out, gt).sum().item()
            total_samples += batch_size
            if max_batches and batch_idx >= max_batches:
                break

    model.train()
    return {
        "loss": total_loss / max(total_samples, 1),
        "psnr": total_psnr / max(total_samples, 1),
        "samples": total_samples,
    }


def evaluate_test_subset(model, dataset, device, max_samples, patch_size, stride):
    if max_samples <= 0:
        return None

    model.eval()
    total_psnr = 0.0
    total_samples = min(max_samples, len(dataset))

    with torch.no_grad():
        for index in range(total_samples):
            rgb, lrhsi, hsi_up, gt = dataset[index]
            rgb = rgb.unsqueeze(0).to(device)
            lrhsi = lrhsi.unsqueeze(0).to(device)
            hsi_up = hsi_up.unsqueeze(0).to(device)
            gt = gt.unsqueeze(0).to(device)
            out = model_fuse_patchwise(
                model,
                rgb,
                hsi_up,
                lrhsi,
                patch_size=patch_size,
                stride=stride,
                dim=31,
                rate=8,
            )
            total_psnr += psnr_batch(out, gt).item()

    model.train()
    return {"psnr": total_psnr / max(total_samples, 1), "samples": total_samples}


def save_checkpoint(path, model, optimizer, epoch, args, param_count):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
            "param_count": param_count,
        },
        path,
    )


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = resolve_file(args.data_root, args.train_file)
    val_path = resolve_file(args.data_root, args.val_file)
    test_path = resolve_file(args.data_root, args.test_file)

    train_set = LsoCaveX4Dataset(train_path)
    val_set = LsoCaveX4Dataset(val_path)
    train_loader = make_loader(train_set, args.batch_size, True, args.num_workers)
    val_loader = make_loader(val_set, args.val_batch_size, False, args.num_workers)

    model = otias_h_x8(n_select_bands=3, n_bands=31, feat_dim=128, guide_dim=128, sz=64).to(device)
    criterion = nn.L1Loss().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    param_count = count_parameters(model)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        model.load_state_dict(state_dict)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    run_config = {
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "train_path": str(train_path),
        "val_path": str(val_path),
        "test_path": str(test_path),
        "train_shapes": train_set.shapes,
        "val_shapes": val_set.shapes,
        "param_count": param_count,
        "args": vars(args),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    print(json.dumps(run_config, indent=2), flush=True)
    print(f"PARAM_COUNT trainable={param_count} total_million={param_count / 1e6:.3f}", flush=True)

    all_losses = []
    start_time = time.time()
    model.train()

    for epoch in range(args.start_epoch, args.start_epoch + args.epochs):
        epoch_loss = 0.0
        epoch_samples = 0
        epoch_steps = 0

        for iteration, batch in enumerate(train_loader, start=1):
            rgb, lrhsi, hsi_up, gt = [x.to(device, non_blocking=True) for x in batch]
            out = model(rgb, hsi_up, lrhsi)
            loss = criterion(out, gt)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            batch_size = gt.shape[0]
            epoch_loss += loss.item() * batch_size
            epoch_samples += batch_size
            epoch_steps += 1
            all_losses.append(loss.item())

            if iteration == 1 or iteration % 10 == 0:
                print(
                    f"TRAIN epoch={epoch} iter={iteration}/{len(train_loader)} "
                    f"loss={loss.item():.8f}",
                    flush=True,
                )

            if args.max_train_iters and iteration >= args.max_train_iters:
                break

        avg_train = epoch_loss / max(epoch_samples, 1)
        val_metrics = evaluate_patches(model, val_loader, criterion, device, args.val_max_batches)
        elapsed = time.time() - start_time
        print(
            f"EPOCH_SUMMARY epoch={epoch} train_l1={avg_train:.8f} "
            f"val_l1={val_metrics['loss']:.8f} val_psnr={val_metrics['psnr']:.4f} "
            f"val_samples={val_metrics['samples']} steps={epoch_steps} elapsed_sec={elapsed:.1f}",
            flush=True,
        )

        save_checkpoint(output_dir / "last.pth.tar", model, optimizer, epoch, args, param_count)
        if args.save_every and epoch % args.save_every == 0:
            save_checkpoint(output_dir / f"epoch_{epoch}.pth.tar", model, optimizer, epoch, args, param_count)

    if all_losses:
        print(
            f"PILOT_LOSS_TREND first={all_losses[0]:.8f} "
            f"last={all_losses[-1]:.8f} min={min(all_losses):.8f}",
            flush=True,
        )

    if args.eval_test_samples:
        test_set = LsoCaveX4Dataset(test_path, max_samples=args.eval_test_samples)
        test_metrics = evaluate_test_subset(
            model,
            test_set,
            device,
            args.eval_test_samples,
            args.test_patch_size,
            args.test_stride,
        )
        print(
            f"TEST_SUBSET test_psnr={test_metrics['psnr']:.4f} "
            f"test_samples={test_metrics['samples']} patch={args.test_patch_size} stride={args.test_stride}",
            flush=True,
        )


if __name__ == "__main__":
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    main()

