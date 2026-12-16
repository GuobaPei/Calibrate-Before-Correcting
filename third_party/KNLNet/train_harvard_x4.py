import os, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data import DatasetFromHdf5
from model import KNLNet

SEED = 1
torch.manual_seed(SEED); torch.cuda.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
cudnn.benchmark = True; cudnn.deterministic = True

ap = argparse.ArgumentParser()
DATA = "data/Harvard_x4"
ap.add_argument("--train_h5", default=os.path.join(DATA, "train_harvard(with_up)x4.h5"))
ap.add_argument("--val_h5",   default=os.path.join(DATA, "validation_harvard(with_up)x4.h5"))
ap.add_argument("--model_folder", default="weights_harvard_x4/")
ap.add_argument("--epochs", type=int, default=1000)
ap.add_argument("--ckpt_step", type=int, default=50)
ap.add_argument("--batch_size", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--smoke", type=int, default=0, help="if >0, run only N iters of 1 epoch and exit")
args = ap.parse_args()

model_folder = args.model_folder
os.makedirs(model_folder, exist_ok=True)

model = KNLNet().cuda()
PLoss = nn.L1Loss().cuda()
optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=0)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer=optimizer, step_size=200, gamma=0.1)
writer = SummaryWriter(os.path.join("train_logs", model_folder))

def save_checkpoint(model, epoch):
    out = os.path.join(model_folder, "{}.pth".format(epoch))
    torch.save({"net": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "lr": args.lr}, out)
    print("Checkpoint saved to {}".format(out), flush=True)

def train(training_data_loader, validate_data_loader, start_epoch=0):
    print("Start training...", flush=True)
    time_s = time.time()
    for epoch in range(start_epoch, args.epochs, 1):
        epoch += 1
        epoch_train_loss = []
        model.train()
        for iteration, batch in enumerate(training_data_loader, 1):
            GT, LRHSI, HRMSI = batch[0].cuda(), batch[1].cuda(), batch[2].cuda()
            optimizer.zero_grad()
            output_HRHSI = model(LRHSI, HRMSI)
            loss = PLoss(output_HRHSI, GT)
            epoch_train_loss.append(loss.item())
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            else:
                optimizer.zero_grad()
            if iteration % 10 == 0:
                print("===> Epoch[{}]({}/{}): Loss: {:.6f}".format(epoch, iteration, len(training_data_loader), loss.item()), flush=True)
            if args.smoke and iteration >= args.smoke:
                print("SMOKE_OK last_loss={:.6f}".format(loss.item()), flush=True); return
        lr_scheduler.step()
        t_loss = np.nanmean(np.array(epoch_train_loss))
        writer.add_scalar("mse_loss/t_loss", t_loss, epoch)
        print("Epoch: {}/{} training loss: {:.7f}  lr: {:.2e}  elapsed: {:.1f}s".format(
            epoch, args.epochs, t_loss, optimizer.param_groups[0]["lr"], time.time()-time_s), flush=True)
        if epoch % args.ckpt_step == 0:
            save_checkpoint(model, epoch)
        if epoch % 50 == 0:
            model.eval(); epoch_val_loss = []
            with torch.no_grad():
                for _, batch in enumerate(validate_data_loader, 1):
                    GT, LRHSI, HRMSI = batch[0].cuda(), batch[1].cuda(), batch[2].cuda()
                    out = model(LRHSI, HRMSI)
                    epoch_val_loss.append(PLoss(out, GT).item())
            v_loss = np.nanmean(np.array(epoch_val_loss))
            writer.add_scalar("val/loss", v_loss, epoch)
            print("             validate loss: {:.7f}".format(v_loss), flush=True)
    writer.close()

if __name__ == "__main__":
    print("cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0), "ndev", torch.cuda.device_count(), flush=True)
    train_set = DatasetFromHdf5(args.train_h5)
    print("train samples", len(train_set), flush=True)
    training_data_loader = DataLoader(dataset=train_set, num_workers=4, batch_size=args.batch_size,
                                      shuffle=True, pin_memory=True, drop_last=True)
    validate_set = DatasetFromHdf5(args.val_h5)
    print("val samples", len(validate_set), flush=True)
    validate_data_loader = DataLoader(dataset=validate_set, num_workers=4, batch_size=args.batch_size,
                                      shuffle=False, pin_memory=True, drop_last=True)
    train(training_data_loader, validate_data_loader)
