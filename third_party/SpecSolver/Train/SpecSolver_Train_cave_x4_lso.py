"""
SpecSolver CAVE x4 training on LSO-protocol data.

Degradation: chosen by env LSO_COMPLEX_DEGRAD (data.LSO_H5_Dataset).
  unset/0 -> LSO GAUSSIAN (sigma=0.5*sf=2.0, ksize=13, stride-4 on GT). This is the
             matched-gaussian baseline (already trained: BestModel 49.32 dB @ ep166).
  1       -> COMPOSITE non-linear degradation: anisotropic-gaussian(3.0,1.2,30) *
             motion-blur(7,45), 21x21 PSF + per-pixel gamma (LSO_CX_GAMMA, default
             0.6). Byte-identical to Efficient-MIF _composed_otf, so this competitor
             matches EMIF's lformer/MIMO/FeINFN composite runs.

NOT SpecSolver's own .mat sigma=2.0/ksize=sf kernel, NOT the stored bicubic LRHSI.

Data: h5 (GT/RGB (N,31,64,64)); model build, COORD, RGB, GT identical to the
original SpecSolver_Train_cave.py / SpecSolver_Train_cave_x8.py — only sf and the
LR pipeline differ.
"""
import os, sys, time, datetime, argparse, logging
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as tud
from torch import optim
from torch.optim.lr_scheduler import MultiStepLR
from torch.autograd import Variable
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from data.LSO_H5_Dataset import LSO_H5_Dataset
from utils.utils import cal_psnr
from Model.SpecSolver import Modelcave


def check_and_create_path_and_file(save_path, filename=None):
    os.makedirs(save_path, exist_ok=True)
    if filename is not None:
        fp = os.path.join(save_path, filename)
        if not os.path.exists(fp):
            open(fp, 'w').close()


class LossWithAlpha(nn.Module):
    def __init__(self):
        super().__init__()
        self.criterion = nn.L1Loss()
    def forward(self, out, HR):
        return self.criterion(out, HR)


@torch.no_grad()
def evaluate(test_ds, sf, save_path, H, W):
    """Full-image PSNR on the LSO h5 test set (paper-comparable degradation)."""
    loader = tud.DataLoader(test_ds, batch_size=1, num_workers=4)
    model = Modelcave(n_layers=1, n_hidden=64, dropout=0.0, n_head=8, mlp_ratio=1,
                      fun_dim=128, out_dim=31, slice_num=64, ref=8, H=H, W=W).cuda()
    model.load_state_dict(torch.load(save_path))
    model.eval()
    tot, k = 0., 0
    for LR, RGB, HR, COORD in loader:
        up_LR = F.interpolate(LR, scale_factor=sf, mode='bicubic', align_corners=False)
        out = model(COORD.cuda(), up_LR.cuda(), RGB.cuda()).clamp(0., 1.)
        HR = HR.clamp(0., 1.)
        tot += cal_psnr(out.cpu().data.squeeze().numpy().transpose(1, 2, 0),
                        HR.cpu().data.squeeze().numpy().transpose(1, 2, 0))
        k += 1
    return tot / k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpecSolver CAVE x4 (LSO protocol)")
    parser.add_argument('--train_h5', default='data/cave_x4/train_cave(with_up)x4.h5', type=str)
    parser.add_argument('--test_h5',  default='data/cave_x4/test_cave(with_up)x4.h5', type=str)
    parser.add_argument("--sizeI", default=64, type=int)
    parser.add_argument("--batch_size", default=50, type=int)
    parser.add_argument("--trainset_num", default=20000, type=int)
    parser.add_argument("--sf", default=4, type=int)
    parser.add_argument("--seed", default=24, type=int)
    parser.add_argument("--n_epochs", default=200, type=int)
    parser.add_argument("--test_H", default=512, type=int, help='cave test full-image size')
    parser.add_argument('--model', type=str, default='SpecSolverCave_x4')
    parser.add_argument('--save_root', default='', type=str, help='override experiment dir')
    opt = parser.parse_args()

    name = opt.model
    base = opt.save_root if opt.save_root else "./experiment"
    log_dir = os.path.join(base, name, str(opt.sf))
    log_check = os.path.join(log_dir, 'checkpoint')
    log_dir_tb = os.path.join(log_dir, 'tensorboard')
    check_and_create_path_and_file(log_dir)
    check_and_create_path_and_file(log_check)
    check_and_create_path_and_file(log_dir_tb)
    check_and_create_path_and_file(os.path.join(log_dir, 'logg'), '%s.txt' % name)

    logger = logging.getLogger("LOG")
    logger.setLevel(logging.INFO)
    fh = logging.FileHandler('%s/logg/%s.txt' % (log_dir, name))
    fh.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(fh)
    writer = SummaryWriter(log_dir_tb)

    torch.manual_seed(opt.seed); torch.cuda.manual_seed(opt.seed)
    print(opt)
    print(f"[DEGRAD] LSO_COMPLEX_DEGRAD={os.environ.get('LSO_COMPLEX_DEGRAD','0')} "
          f"LSO_CX_GAMMA={os.environ.get('LSO_CX_GAMMA','0.6')}")

    print("===> New Model (Modelcave, H=W=64 train)")
    model = Modelcave(n_layers=1, n_hidden=64, dropout=0.0, n_head=8, mlp_ratio=1,
                      fun_dim=128, out_dim=31, slice_num=64, ref=8, H=64, W=64).cuda()
    print(f'[INFO] #parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.5f} M')
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.xavier_uniform_(layer.weight)

    print("===> Loading LSO h5 datasets")
    train_ds = LSO_H5_Dataset(opt.train_h5, sf=opt.sf, istrain=True, num=opt.trainset_num)
    test_ds = LSO_H5_Dataset(opt.test_h5, sf=opt.sf, istrain=False)
    loader_train = tud.DataLoader(train_ds, num_workers=8, batch_size=opt.batch_size, shuffle=True)

    criterion = LossWithAlpha()
    optimizer = optim.Adam(model.parameters(), lr=0.0002, betas=(0.9, 0.999), eps=1e-8)
    scheduler = MultiStepLR(optimizer, milestones=list(range(1, 500, 75)), gamma=0.95)

    bestpsnr, ep = 0., 0
    for epoch in range(0, opt.n_epochs):
        model.train()
        epoch_loss = 0.
        t0 = time.time()
        for LR, RGB, HR, COORD in tqdm(loader_train, desc=f"Epoch {epoch}/{opt.n_epochs}", ascii=True):
            LR, RGB, HR, COORD = Variable(LR), Variable(RGB), Variable(HR), Variable(COORD)
            up_LR = F.interpolate(LR, scale_factor=opt.sf, mode='bicubic', align_corners=False)
            out = model(COORD.cuda(), up_LR.cuda(), RGB.cuda())
            loss = criterion(out, HR.cuda())
            epoch_loss += loss.item()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        scheduler.step()
        writer.add_scalar('Loss/train/epoch', epoch_loss / len(train_ds), epoch)

        save_path = os.path.join(log_check, 'model_%04d.pth' % (epoch + 1))
        torch.save(model.state_dict(), save_path)
        cur_lr = optimizer.param_groups[0]['lr']

        if epoch % 2 == 0:
            ave = evaluate(test_ds, opt.sf, save_path, opt.test_H, opt.test_H)
            if ave > bestpsnr:
                bestpsnr, ep = ave, epoch
                torch.save(model.state_dict(), os.path.join(log_check, 'BestModel.pth'))
            logger.info('Epoch: {}/{}, lr:{:.5f}, psnr: {:.5f} best: {:.5f} @ {}'.format(epoch, opt.n_epochs, cur_lr, ave, bestpsnr, ep))
            writer.add_scalar('PSNR/test', ave, epoch)
            print('Epoch {}/{} lr {:.5f} psnr {:.5f} best {:.5f} @ {}'.format(epoch, opt.n_epochs, cur_lr, ave, bestpsnr, ep))

        print('Epoch %4d  lr %.5f  loss %.8f  time %.2fs' % (epoch + 1, cur_lr, epoch_loss / len(train_ds), time.time() - t0))

        if epoch > 0:
            prev = os.path.join(log_check, 'model_%04d.pth' % epoch)
            if os.path.exists(prev):
                os.remove(prev)

    print('BEST psnr {:.6f} @ epoch {}'.format(bestpsnr, ep))
    logger.info('BEST psnr {:.6f} @ epoch {}'.format(bestpsnr, ep))
    writer.close()
