import os
import torch.nn.functional as F
import torch.nn as nn
import torch
import numpy as np
import math
try:
    from model.edsr import make_edsr_baseline
except ModuleNotFoundError:
    # Allows running this file directly: `python model/LSO.py`
    import os
    import sys

    _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _PROJECT_ROOT not in sys.path:
        sys.path.insert(0, _PROJECT_ROOT)
    from model.edsr import make_edsr_baseline


################################################################
# Multiscale modules 2D
################################################################
class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down = nn.Sequential(
            nn.Upsample(mode='bilinear',scale_factor=1/2),
            # nn.AvgPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.down(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        in_channels = in_channels + 3

        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels // 2, out_channels)
        self.use_sft = os.environ.get("USE_SFT", "0") == "1"
        if self.use_sft:
            self.sft = nn.Sequential(
                nn.Conv2d(3, out_channels, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(out_channels, out_channels * 2, 3, padding=1))

    def forward(self, x1, x2, rgb):
        x1 = self.up(x1)
        x = torch.cat([x1, x2, rgb], dim=1)
        out = self.conv(x)
        if self.use_sft:
            _g, _b = self.sft(rgb).chunk(2, dim=1)
            out = out * (1.0 + _g) + _b
        return out

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3,stride=1,padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(in_channels, out_channels, kernel_size=1),

        )
    def forward(self, x):
        return self.conv(x)


class SpectralTTTAdapter(nn.Module):
    def __init__(self, bands, hidden=32, kernel_size=7, scale=0.05):
        super().__init__()
        pad = kernel_size // 2
        self.scale = scale
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=kernel_size, padding=pad),
            nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=kernel_size, padding=pad),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x0, chunk_pixels=None):
        B, C, H, W = x0.shape
        spec = x0.permute(0, 2, 3, 1).reshape(B * H * W, 1, C)
        if chunk_pixels is not None and chunk_pixels > 0 and spec.shape[0] > chunk_pixels:
            chunks = []
            for start in range(0, spec.shape[0], chunk_pixels):
                chunks.append(self.net(spec[start:start + chunk_pixels]))
            delta = torch.cat(chunks, dim=0)
        else:
            delta = self.net(spec)
        delta = delta.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return x0 + self.scale * delta


def _inv_softplus(value):
    return value + math.log(-math.expm1(-value))


def _l2_normalize(x, eps=1e-5):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _silu_backprop(dy, x):
    sigma = torch.sigmoid(x)
    return dy * sigma * (1.0 + x * (1.0 - sigma))


def _zeropower_via_newtonschulz5(grad, steps=5):
    if steps <= 0:
        return grad
    x = grad.float()
    transposed = x.size(1) > x.size(2)
    if transposed:
        x = x.transpose(1, 2)
    x = x / x.norm(dim=(1, 2), keepdim=True).clamp_min(1e-7)
    coeffs = [
        (4.0848, -6.8946, 2.9270),
        (3.9505, -6.3029, 2.6377),
        (3.7418, -5.5913, 2.3037),
        (2.8769, -3.1427, 1.2046),
        (2.8366, -3.0525, 1.2012),
    ][:steps]
    for a, b, c in coeffs:
        xx_t = x @ x.transpose(1, 2)
        x = a * x + (b * xx_t + c * xx_t @ xx_t) @ x
    if transposed:
        x = x.transpose(1, 2)
    return x.to(dtype=grad.dtype)


def _bidirectional_lact_swiglu(w0, w1, w2, q, k, v, lr0, lr1, lr2, use_muon=False, muon_steps=5):
    w0_norm = w0.detach().norm(dim=2, keepdim=True)
    w1_norm = w1.detach().norm(dim=2, keepdim=True)
    w2_norm = w2.detach().norm(dim=2, keepdim=True)

    q_t = q.transpose(1, 2)
    v_t = v.transpose(1, 2)
    gate_before_act = torch.bmm(w0, k.transpose(1, 2))
    hidden_before_mul = torch.bmm(w2, k.transpose(1, 2))
    hidden = F.silu(gate_before_act, inplace=False) * hidden_before_mul

    dhidden = torch.bmm(w1.transpose(1, 2), v_t)
    dhidden_before_mul = dhidden * F.silu(gate_before_act, inplace=False)
    dgate = dhidden * hidden_before_mul
    dgate_before_act = _silu_backprop(dgate, gate_before_act)

    dw1 = torch.bmm(v_t, (hidden.transpose(1, 2) * lr1).to(dtype=v_t.dtype))
    dw0 = torch.bmm(dgate_before_act, (k * lr0).to(dtype=dgate_before_act.dtype))
    dw2 = torch.bmm(dhidden_before_mul, (k * lr2).to(dtype=dhidden_before_mul.dtype))

    if use_muon:
        dw1 = _zeropower_via_newtonschulz5(dw1, steps=muon_steps)
        dw0 = _zeropower_via_newtonschulz5(dw0, steps=muon_steps)
        dw2 = _zeropower_via_newtonschulz5(dw2, steps=muon_steps)

    w0 = w0 + dw0
    w1 = w1 + dw1
    w2 = w2 + dw2
    w0 = w0 / w0.norm(dim=2, keepdim=True).clamp_min(1e-5) * w0_norm
    w1 = w1 / w1.norm(dim=2, keepdim=True).clamp_min(1e-5) * w1_norm
    w2 = w2 / w2.norm(dim=2, keepdim=True).clamp_min(1e-5) * w2_norm

    h = torch.bmm(w2, q_t)
    gate = F.silu(torch.bmm(w0, q_t), inplace=False)
    return torch.bmm(w1, gate * h).transpose(1, 2)


class LocalLaCTWindowBlock(nn.Module):
    def __init__(
        self,
        dim,
        head_dim=8,
        inter_multi=1.0,
        base_lr=1e-2,
        use_muon=False,
        muon_steps=5,
    ):
        super().__init__()
        if dim % head_dim != 0:
            raise ValueError(f"ttt_hidden={dim} must be divisible by ttt_head_dim={head_dim}.")
        self.dim = dim
        self.head_dim = head_dim
        self.num_heads = dim // head_dim
        self.use_muon = use_muon
        self.muon_steps = muon_steps

        hidden = int(head_dim * inter_multi)
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.lr_proj = nn.Linear(dim, 3 * self.num_heads, bias=False)
        self.base_lr_inv = _inv_softplus(base_lr)

        self.w0 = nn.Parameter(torch.randn(self.num_heads, hidden, head_dim) / math.sqrt(head_dim))
        self.w1 = nn.Parameter(torch.randn(self.num_heads, head_dim, hidden) / math.sqrt(hidden))
        self.w2 = nn.Parameter(torch.randn(self.num_heads, hidden, head_dim) / math.sqrt(head_dim))
        self.lact_norm = nn.LayerNorm(head_dim)
        self.attn_norm = nn.LayerNorm(head_dim)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        residual = x
        x = self.norm(x)
        qkv = self.to_qkv(x)

        q, k, v = qkv.view(x.shape[0], x.shape[1], 3, self.num_heads, self.head_dim).unbind(dim=2)
        q_attn = self.attn_norm(q)
        k_attn = self.attn_norm(k)
        attn = F.scaled_dot_product_attention(
            q_attn.transpose(1, 2),
            k_attn.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)
        attn = attn.reshape(x.shape[0], x.shape[1], self.dim)

        q_fw = _l2_normalize(F.silu(q, inplace=False)).permute(0, 2, 1, 3).reshape(-1, x.shape[1], self.head_dim)
        k_fw = _l2_normalize(F.silu(k, inplace=False)).permute(0, 2, 1, 3).reshape(-1, x.shape[1], self.head_dim)
        v_fw = F.silu(v, inplace=False).permute(0, 2, 1, 3).reshape(-1, x.shape[1], self.head_dim)

        lr = F.softplus(self.lr_proj(x).float() + self.base_lr_inv)
        lr0, lr1, lr2 = lr.view(x.shape[0], x.shape[1], self.num_heads, 3).permute(3, 0, 2, 1).unsqueeze(-1)
        lr0 = lr0.reshape(-1, x.shape[1], 1)
        lr1 = lr1.reshape(-1, x.shape[1], 1)
        lr2 = lr2.reshape(-1, x.shape[1], 1)

        w0 = self.w0.repeat(x.shape[0], 1, 1)
        w1 = self.w1.repeat(x.shape[0], 1, 1)
        w2 = self.w2.repeat(x.shape[0], 1, 1)
        lact = _bidirectional_lact_swiglu(
            w0,
            w1,
            w2,
            q_fw,
            k_fw,
            v_fw,
            lr0,
            lr1,
            lr2,
            use_muon=self.use_muon,
            muon_steps=self.muon_steps,
        )
        lact = self.lact_norm(lact)
        lact = lact.reshape(x.shape[0], self.num_heads, x.shape[1], self.head_dim).permute(0, 2, 1, 3)
        lact = lact.reshape(x.shape[0], x.shape[1], self.dim)
        return residual + self.out_proj(attn + lact)


class LaCTWindowTTTAdapter(nn.Module):
    def __init__(
        self,
        bands,
        hidden=32,
        head_dim=8,
        window_size=8,
        depth=2,
        inter_multi=1.0,
        scale=0.05,
        shift_windows=True,
        use_muon=False,
        muon_steps=5,
    ):
        super().__init__()
        if window_size <= 0:
            raise ValueError("ttt_lact_window_size must be > 0.")
        self.scale = scale
        self.window_size = int(window_size)
        self.shift_windows = bool(shift_windows)
        self.in_proj = nn.Conv2d(bands, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [
                LocalLaCTWindowBlock(
                    dim=hidden,
                    head_dim=head_dim,
                    inter_multi=inter_multi,
                    use_muon=use_muon,
                    muon_steps=muon_steps,
                )
                for _ in range(depth)
            ]
        )
        self.out_proj = nn.Conv2d(hidden, bands, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _partition(self, x):
        B, C, H, W = x.shape
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        H_pad, W_pad = x.shape[-2:]
        windows = x.view(B, C, H_pad // ws, ws, W_pad // ws, ws)
        windows = windows.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, ws * ws, C)
        return windows, (B, C, H, W, H_pad, W_pad)

    def _unpartition(self, windows, shape):
        B, C, H, W, H_pad, W_pad = shape
        ws = self.window_size
        x = windows.view(B, H_pad // ws, W_pad // ws, ws, ws, C)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, C, H_pad, W_pad)
        return x[:, :, :H, :W]

    def _run_block(self, feat, block, shift, chunk_pixels):
        ws = self.window_size
        shift_size = ws // 2 if shift and ws > 1 else 0
        if shift_size:
            feat = torch.roll(feat, shifts=(-shift_size, -shift_size), dims=(-2, -1))
        windows, shape = self._partition(feat)
        if chunk_pixels is not None and chunk_pixels > 0:
            windows_per_chunk = max(1, int(chunk_pixels) // (ws * ws))
            if windows.shape[0] > windows_per_chunk:
                chunks = []
                for start in range(0, windows.shape[0], windows_per_chunk):
                    chunks.append(block(windows[start:start + windows_per_chunk]))
                windows = torch.cat(chunks, dim=0)
            else:
                windows = block(windows)
        else:
            windows = block(windows)
        feat = self._unpartition(windows, shape)
        if shift_size:
            feat = torch.roll(feat, shifts=(shift_size, shift_size), dims=(-2, -1))
        return feat

    def forward(self, x0, chunk_pixels=None):
        feat = self.in_proj(x0)
        for idx, block in enumerate(self.blocks):
            shift = self.shift_windows and idx % 2 == 1
            feat = self._run_block(feat, block, shift=shift, chunk_pixels=chunk_pixels)
        delta = self.out_proj(feat)
        return x0 + self.scale * delta


class ViT3InnerTTT(nn.Module):
    def __init__(self, dim, num_heads, inner_lr=1.0, qkv_bias=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.inner_lr = float(inner_lr)
        self.qkv = nn.Linear(dim, dim * 3 + self.head_dim * 3, bias=qkv_bias)
        self.w1 = nn.Parameter(torch.empty(1, num_heads, self.head_dim, self.head_dim))
        self.w2 = nn.Parameter(torch.empty(1, num_heads, self.head_dim, self.head_dim))
        self.w3 = nn.Parameter(torch.empty(self.head_dim, 1, 3, 3))
        nn.init.trunc_normal_(self.w1, std=0.02)
        nn.init.trunc_normal_(self.w2, std=0.02)
        nn.init.trunc_normal_(self.w3, std=0.02)
        self.proj = nn.Linear(dim + self.head_dim, dim)
        self.scale = 9 ** -0.5

    def _inner_train_swiglu(self, k, v):
        z1 = k @ self.w1
        z2 = k @ self.w2
        sig = torch.sigmoid(z2)
        act = z2 * sig
        err = -v / float(v.shape[2]) * self.scale
        g1 = k.transpose(-2, -1) @ (err * act)
        g2 = k.transpose(-2, -1) @ (err * z1 * (sig * (1.0 + z2 * (1.0 - sig))))
        g1 = g1 / (g1.norm(dim=-2, keepdim=True) + 1.0)
        g2 = g2 / (g2.norm(dim=-2, keepdim=True) + 1.0)
        return self.w1 - self.inner_lr * g1, self.w2 - self.inner_lr * g2

    def _inner_train_dwc(self, k, v):
        B, C, H, W = k.shape
        err = -v / float(H * W) * self.scale
        k_pad = F.pad(k, (1, 1, 1, 1))
        grads = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ys = 1 + dy
                xs = 1 + dx
                grads.append((k_pad[:, :, ys:ys + H, xs:xs + W] * err).sum(dim=(-2, -1)))
        grad = torch.stack(grads, dim=-1).reshape(B * C, 1, 3, 3)
        grad = grad / (grad.norm(dim=(-2, -1), keepdim=True) + 1.0)
        return self.w3.repeat(B, 1, 1, 1) - self.inner_lr * grad

    def forward(self, x, height, width):
        B, N, C = x.shape
        D = self.head_dim
        q1, k1, v1, q2, k2, v2 = torch.split(self.qkv(x), [C, C, C, D, D, D], dim=-1)
        q1 = q1.reshape(B, N, self.num_heads, D).transpose(1, 2)
        k1 = k1.reshape(B, N, self.num_heads, D).transpose(1, 2)
        v1 = v1.reshape(B, N, self.num_heads, D).transpose(1, 2)
        q2 = q2.reshape(B, height, width, D).permute(0, 3, 1, 2).contiguous()
        k2 = k2.reshape(B, height, width, D).permute(0, 3, 1, 2).contiguous()
        v2 = v2.reshape(B, height, width, D).permute(0, 3, 1, 2).contiguous()

        w1, w2 = self._inner_train_swiglu(k1, v1)
        w3 = self._inner_train_dwc(k2, v2)

        x1 = (q1 @ w1) * F.silu(q1 @ w2, inplace=False)
        x1 = x1.transpose(1, 2).reshape(B, N, C)
        x2 = F.conv2d(q2.reshape(1, B * D, height, width), w3, padding=1, groups=B * D)
        x2 = x2.reshape(B, D, N).transpose(1, 2)
        return self.proj(torch.cat([x1, x2], dim=-1))


class ViT3AdapterBlock(nn.Module):
    def __init__(self, dim, num_heads, inner_lr=1.0, mlp_ratio=2.0):
        super().__init__()
        self.cpe = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        self.ttt = ViT3InnerTTT(dim=dim, num_heads=num_heads, inner_lr=inner_lr)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, height, width):
        B, N, C = x.shape
        feat = x.reshape(B, height, width, C).permute(0, 3, 1, 2).contiguous()
        cpe = self.cpe(feat).flatten(2).transpose(1, 2)
        x = x + cpe
        x = x + self.ttt(self.norm1(x), height, width)
        x = x + self.mlp(self.norm2(x))
        return x


class ViT3TTTAdapter(nn.Module):
    def __init__(self, bands, hidden=64, head_dim=16, depth=1, inner_lr=1.0, scale=0.05):
        super().__init__()
        if hidden % head_dim != 0:
            raise ValueError(f"ttt_hidden={hidden} must be divisible by ttt_head_dim={head_dim}.")
        self.scale = scale
        self.hidden = hidden
        self.num_heads = hidden // head_dim
        self.in_proj = nn.Conv2d(bands, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [ViT3AdapterBlock(hidden, self.num_heads, inner_lr=inner_lr) for _ in range(depth)]
        )
        self.out_proj = nn.Conv2d(hidden, bands, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x0, chunk_pixels=None):
        B, _, H, W = x0.shape
        feat = self.in_proj(x0)
        tokens = feat.flatten(2).transpose(1, 2).contiguous()
        for block in self.blocks:
            tokens = block(tokens, H, W)
        feat = tokens.transpose(1, 2).reshape(B, self.hidden, H, W).contiguous()
        delta = self.out_proj(feat)
        return x0 + self.scale * delta


class ViT3LaCTTTTAdapter(nn.Module):
    def __init__(
        self,
        bands,
        hidden=64,
        head_dim=16,
        vit_depth=1,
        lact_depth=1,
        window_size=8,
        inner_lr=1.0,
        inter_multi=1.0,
        scale=0.05,
        shift_windows=True,
        use_muon=False,
        muon_steps=5,
    ):
        super().__init__()
        if hidden % head_dim != 0:
            raise ValueError(f"ttt_hidden={hidden} must be divisible by ttt_head_dim={head_dim}.")
        if window_size <= 0:
            raise ValueError("ttt_lact_window_size must be > 0.")
        self.scale = scale
        self.hidden = hidden
        self.window_size = int(window_size)
        self.shift_windows = bool(shift_windows)
        self.num_heads = hidden // head_dim
        self.in_proj = nn.Conv2d(bands, hidden, kernel_size=1)
        self.vit_blocks = nn.ModuleList(
            [ViT3AdapterBlock(hidden, self.num_heads, inner_lr=inner_lr) for _ in range(vit_depth)]
        )
        self.lact_blocks = nn.ModuleList(
            [
                LocalLaCTWindowBlock(
                    dim=hidden,
                    head_dim=head_dim,
                    inter_multi=inter_multi,
                    use_muon=use_muon,
                    muon_steps=muon_steps,
                )
                for _ in range(lact_depth)
            ]
        )
        self.out_proj = nn.Conv2d(hidden, bands, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _partition(self, x):
        B, C, H, W = x.shape
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        H_pad, W_pad = x.shape[-2:]
        windows = x.view(B, C, H_pad // ws, ws, W_pad // ws, ws)
        windows = windows.permute(0, 2, 4, 3, 5, 1).contiguous().view(-1, ws * ws, C)
        return windows, (B, C, H, W, H_pad, W_pad)

    def _unpartition(self, windows, shape):
        B, C, H, W, H_pad, W_pad = shape
        ws = self.window_size
        x = windows.view(B, H_pad // ws, W_pad // ws, ws, ws, C)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous().view(B, C, H_pad, W_pad)
        return x[:, :, :H, :W]

    def _run_lact_block(self, feat, block, shift, chunk_pixels):
        ws = self.window_size
        shift_size = ws // 2 if shift and ws > 1 else 0
        if shift_size:
            feat = torch.roll(feat, shifts=(-shift_size, -shift_size), dims=(-2, -1))
        windows, shape = self._partition(feat)
        if chunk_pixels is not None and chunk_pixels > 0:
            windows_per_chunk = max(1, int(chunk_pixels) // (ws * ws))
            if windows.shape[0] > windows_per_chunk:
                chunks = []
                for start in range(0, windows.shape[0], windows_per_chunk):
                    chunks.append(block(windows[start:start + windows_per_chunk]))
                windows = torch.cat(chunks, dim=0)
            else:
                windows = block(windows)
        else:
            windows = block(windows)
        feat = self._unpartition(windows, shape)
        if shift_size:
            feat = torch.roll(feat, shifts=(shift_size, shift_size), dims=(-2, -1))
        return feat

    def forward(self, x0, chunk_pixels=None):
        B, _, H, W = x0.shape
        feat = self.in_proj(x0)
        if self.vit_blocks:
            tokens = feat.flatten(2).transpose(1, 2).contiguous()
            for block in self.vit_blocks:
                tokens = block(tokens, H, W)
            feat = tokens.transpose(1, 2).reshape(B, self.hidden, H, W).contiguous()
        for idx, block in enumerate(self.lact_blocks):
            shift = self.shift_windows and idx % 2 == 1
            feat = self._run_lact_block(feat, block, shift=shift, chunk_pixels=chunk_pixels)
        delta = self.out_proj(feat)
        return x0 + self.scale * delta


def make_default_spectral_response(hsi_bands, msi_bands):
    bands = torch.arange(hsi_bands, dtype=torch.float32)
    if msi_bands == 3:
        centers = torch.tensor([hsi_bands - 1, (hsi_bands - 1) / 2, 0], dtype=torch.float32)
    else:
        centers = torch.linspace(hsi_bands - 1, 0, msi_bands, dtype=torch.float32)
    sigma = max(float(hsi_bands) / (2.5 * max(msi_bands, 1)), 1.0)
    response = torch.exp(-0.5 * ((bands[:, None] - centers[None, :]) / sigma) ** 2)
    return response / response.sum(dim=0, keepdim=True).clamp_min(1e-12)


################################################################
# Patchify and Neural Spectral Block
################################################################
class NeuralSpectralBlock2d(nn.Module):
    def __init__(self, width, num_basis, patch_size=[3, 3], num_token=4):
        super(NeuralSpectralBlock2d, self).__init__()
        self.patch_size = patch_size
        self.width = width
        self.num_basis = num_basis

        # # basis - 注册为 buffer，自动移动到正确设备
        # self.register_buffer('modes_list', 
        #                     (1.0 / float(num_basis)) * torch.tensor([i for i in range(num_basis)],
        #                                                             dtype=torch.float))
        self.register_buffer('modes_list', torch.arange(1, num_basis+1, dtype=torch.float))
        self.weights = nn.Parameter(
            (1 / (width)) * torch.rand(width, self.num_basis * 2, dtype=torch.float))
        # latent
        self.head = 8
        self.num_token = num_token
        self.latent = nn.Parameter(
            (1 / (width)) * torch.rand(self.head, self.num_token, width // self.head, dtype=torch.float))
        self.encoder_attn = nn.Conv2d(self.width, self.width * 2, kernel_size=1, stride=1)
        self.decoder_attn = nn.Conv2d(self.width, self.width, kernel_size=1, stride=1)
        self.softmax = nn.Softmax(dim=-1)

    def self_attn(self, q, k, v):
        d = q.shape[-1]
        attn = self.softmax(torch.einsum("bhlc,bhsc->bhls", q, k) / math.sqrt(d))
        return torch.einsum("bhls,bhsc->bhlc", attn, v)

    def latent_encoder_attn(self, x):
        # x: B C H W
        B, C, H, W = x.shape
        L = H * W
        latent_token = self.latent[None, :, :, :].repeat(B, 1, 1, 1)
        x_tmp = self.encoder_attn(x).view(B, C * 2, -1).permute(0, 2, 1).contiguous() \
            .view(B, L, self.head, C // self.head, 2).permute(4, 0, 2, 1, 3).contiguous()
        latent_token = self.self_attn(latent_token, x_tmp[0], x_tmp[1]) + latent_token
        latent_token = latent_token.permute(0, 1, 3, 2).contiguous().view(B, C, self.num_token)
        return latent_token

    def latent_decoder_attn(self, x, latent_token):
        # x: B C L
        x_init = x
        B, C, H, W = x.shape
        L = H * W
        latent_token = latent_token.view(B, self.head, C // self.head, self.num_token).permute(0, 1, 3, 2).contiguous()
        x_tmp = self.decoder_attn(x).view(B, C, -1).permute(0, 2, 1).contiguous() \
            .view(B, L, self.head, C // self.head).permute(0, 2, 1, 3).contiguous()
        x = self.self_attn(x_tmp, latent_token, latent_token)
        x = x.permute(0, 1, 3, 2).contiguous().view(B, C, H, W) + x_init  # B H L C/H
        return x

    def get_basis(self, x):
        # x: B C N
        x_sin = torch.sin(self.modes_list[None, None, None, :] * x[:, :, :, None] * math.pi)
        x_cos = torch.cos(self.modes_list[None, None, None, :] * x[:, :, :, None] * math.pi)
        return torch.cat([x_sin, x_cos], dim=-1)

    def compl_mul2d(self, input, weights):
        return torch.einsum("bilm,im->bil", input, weights)

    def forward(self, x):
        res = x
        B, C, H, W = x.shape
        # 检查 patch_size 是否能整除 H 和 W
        if H % self.patch_size[0] != 0 or W % self.patch_size[1] != 0:
            # 如果不能整除，进行 padding
            pad_h = (self.patch_size[0] - H % self.patch_size[0]) % self.patch_size[0]
            pad_w = (self.patch_size[1] - W % self.patch_size[1]) % self.patch_size[1]
            x = F.pad(x, [0, pad_w, 0, pad_h])
            H_padded = H + pad_h
            W_padded = W + pad_w
        else:
            H_padded, W_padded = H, W
        
        # patchify
        x = x.view(B, C,
                   H_padded // self.patch_size[0], self.patch_size[0], 
                   W_padded // self.patch_size[1], self.patch_size[1]).contiguous() \
            .permute(0, 2, 4, 1, 3, 5).contiguous() \
            .view(B * (H_padded // self.patch_size[0]) * (W_padded // self.patch_size[1]), C,
                  self.patch_size[0], self.patch_size[1])
        # Neural Spectral
        # (1) encoder
        latent_token = self.latent_encoder_attn(x)
        # (2) transition
        latent_token = torch.sigmoid(latent_token) * math.pi
        latent_token_modes = self.get_basis(latent_token)
        latent_token = self.compl_mul2d(latent_token_modes, self.weights) + latent_token
        # (3) decoder
        x = self.latent_decoder_attn(x, latent_token)
        # de-patchify
        x = x.view(B, (H_padded // self.patch_size[0]), (W_padded // self.patch_size[1]), C, 
                   self.patch_size[0], self.patch_size[1]).permute(0, 3, 1, 4, 2, 5).contiguous() \
            .view(B, C, H_padded, W_padded).contiguous()
        
        # 如果进行了 padding，需要裁剪回原始尺寸
        if H_padded != H or W_padded != W:
            x = x[:, :, :H, :W]
        
        return x



class ESA(nn.Module):
    def __init__(self, n_feats):
        super().__init__()
        f = max(n_feats // 4, 4)
        self.conv1 = nn.Conv2d(n_feats, f, 1)
        self.conv_f = nn.Conv2d(f, f, 1)
        self.conv2 = nn.Conv2d(f, f, 3, stride=2, padding=0)
        self.conv3 = nn.Conv2d(f, f, 3, padding=1)
        self.conv4 = nn.Conv2d(f, n_feats, 1)
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v_max = F.max_pool2d(c1, kernel_size=7, stride=3)
        c3 = self.relu(self.conv3(self.relu(v_max)))
        c3 = F.interpolate(c3, (x.size(2), x.size(3)), mode="bilinear", align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        return x * self.sigmoid(c4)


class RFDB(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        dc = in_channels // 2
        self.c1_d = nn.Conv2d(in_channels, dc, 1)
        self.c1_r = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.c2_d = nn.Conv2d(in_channels, dc, 1)
        self.c2_r = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.c3_d = nn.Conv2d(in_channels, dc, 1)
        self.c3_r = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.c4 = nn.Conv2d(in_channels, dc, 3, padding=1)
        self.act = nn.LeakyReLU(0.05, inplace=True)
        self.c5 = nn.Conv2d(dc * 4, in_channels, 1)
        self.esa = ESA(in_channels)

    def forward(self, x):
        d1 = self.act(self.c1_d(x))
        r1 = self.act(self.c1_r(x) + x)
        d2 = self.act(self.c2_d(r1))
        r2 = self.act(self.c2_r(r1) + r1)
        d3 = self.act(self.c3_d(r2))
        r3 = self.act(self.c3_r(r2) + r2)
        r4 = self.act(self.c4(r3))
        out = self.c5(torch.cat([d1, d2, d3, r4], dim=1))
        return self.esa(out) + x


class RFDNEncoder(nn.Module):
    def __init__(self, in_channels, nf, num_blocks):
        super().__init__()
        nb = max(int(num_blocks), 1)
        self.fea = nn.Conv2d(in_channels, nf, 3, padding=1)
        self.blocks = nn.ModuleList([RFDB(nf) for _ in range(nb)])
        self.cat = nn.Conv2d(nf * nb, nf, 1)
        self.act = nn.LeakyReLU(0.05, inplace=True)
        self.lr = nn.Conv2d(nf, nf, 3, padding=1)

    def forward(self, x):
        f = self.fea(x)
        outs = []
        o = f
        for b in self.blocks:
            o = b(o)
            outs.append(o)
        o = self.act(self.cat(torch.cat(outs, dim=1)))
        return self.lr(o) + f



class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        sigma = x.var(1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight.view(1, -1, 1, 1)


class MDTA(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class GDFN(nn.Module):
    def __init__(self, dim, factor=2.0):
        super().__init__()
        hidden = int(dim * factor)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=False)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x):
        x = self.dw(self.project_in(x))
        x1, x2 = x.chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class RestormerBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class RestormerEncoder(nn.Module):
    def __init__(self, in_channels, nf, num_blocks, heads=4):
        super().__init__()
        while nf % heads != 0:
            heads -= 1
        self.fea = nn.Conv2d(in_channels, nf, 3, padding=1)
        self.blocks = nn.Sequential(*[RestormerBlock(nf, heads) for _ in range(max(int(num_blocks), 1))])
        self.out = nn.Conv2d(nf, nf, 3, padding=1)

    def forward(self, x):
        f = self.fea(x)
        return self.out(self.blocks(f)) + f



################################################################
# Two-branch spatial-spectral fusion backbone (BACKBONE=twobranch)
# Additive: reuses MDTA (transposed channel=spectral attention) + GDFN above.
# - Spectral branch: HSI (31-band, bicubic-up) -> MDTA blocks (spectral attn).
# - Spatial branch : MSI (3-band HR-RGB)      -> coordinate-attention blocks
#                                                (the spatial piece flat MDTA lacks).
# - Cross fusion   : >=2 stages of bidirectional transposed (channel-wise)
#                    cross-attention so each branch queries the other, + fusion conv.
# Output: `guide_dim` features that plug straight into the existing flat_out head.
################################################################
class CoordAttention(nn.Module):
    """Lightweight coordinate attention (Hou et al., CVPR'21): factorized H/W
    pooling -> shared 1x1 -> per-axis gates. Resolution-independent and cheap,
    so it works on 512x512 test tiles. This is spatial attention for the MSI branch."""

    def __init__(self, dim, reduction=16):
        super().__init__()
        mid = max(dim // reduction, 8)
        self.conv1 = nn.Conv2d(dim, mid, 1, bias=False)
        self.norm = LayerNorm2d(mid)
        self.act = nn.GELU()
        self.conv_h = nn.Conv2d(mid, dim, 1, bias=False)
        self.conv_w = nn.Conv2d(mid, dim, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        x_h = x.mean(dim=3, keepdim=True)                  # [b,c,h,1]
        x_w = x.mean(dim=2, keepdim=True).permute(0, 1, 3, 2)  # [b,c,w,1]
        y = torch.cat([x_h, x_w], dim=2)                   # [b,c,h+w,1]
        y = self.act(self.norm(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)                      # [b,mid,1,w]
        a_h = torch.sigmoid(self.conv_h(y_h))             # [b,c,h,1]
        a_w = torch.sigmoid(self.conv_w(y_w))             # [b,c,1,w]
        return x * a_h * a_w


class SpatialAttnBlock(nn.Module):
    """Spatial-attention residual block for the MSI branch: coordinate attention
    + GDFN (reused). Pre-norm residual, mirroring RestormerBlock structure."""

    def __init__(self, dim, reduction=16):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = CoordAttention(dim, reduction=reduction)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class ChannelCrossAttention(nn.Module):
    """Transposed (channel-wise) cross-attention, same family as MDTA.
    Query comes from `x`, key/value from the other branch `y`. Cost is
    O(heads * (C/heads)^2 * HW) -- independent of (HW)^2, so it stays cheap
    on full test tiles. Both branches share `dim` and spatial size."""

    def __init__(self, dim, heads=4):
        super().__init__()
        while dim % heads != 0 and heads > 1:
            heads -= 1
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.q = nn.Conv2d(dim, dim, 1, bias=False)
        self.kv = nn.Conv2d(dim, dim * 2, 1, bias=False)
        self.q_dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=False)
        self.kv_dw = nn.Conv2d(dim * 2, dim * 2, 3, padding=1, groups=dim * 2, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x, y):
        b, c, h, w = x.shape
        q = self.q_dw(self.q(x))
        kv = self.kv_dw(self.kv(y))
        k, v = kv.chunk(2, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class CrossFusionStage(nn.Module):
    """One bidirectional cross-modal fusion stage.
    spatial <- cross-attend(spatial query, spectral kv)
    spectral <- cross-attend(spectral query, spatial kv)
    then a per-branch fusion conv (GDFN). Pre-norm residual updates keep both
    streams alive so we can stack >=2 stages at different depths."""

    def __init__(self, dim, heads=4):
        super().__init__()
        self.norm_sp_q = LayerNorm2d(dim)
        self.norm_sp_kv = LayerNorm2d(dim)
        self.norm_se_q = LayerNorm2d(dim)
        self.norm_se_kv = LayerNorm2d(dim)
        self.sp_from_se = ChannelCrossAttention(dim, heads)   # spatial queries spectral
        self.se_from_sp = ChannelCrossAttention(dim, heads)   # spectral queries spatial
        self.norm_sp_ffn = LayerNorm2d(dim)
        self.norm_se_ffn = LayerNorm2d(dim)
        self.ffn_sp = GDFN(dim)
        self.ffn_se = GDFN(dim)

    def forward(self, spatial, spectral):
        sp = spatial + self.sp_from_se(self.norm_sp_q(spatial), self.norm_se_kv(spectral))
        se = spectral + self.se_from_sp(self.norm_se_q(spectral), self.norm_sp_kv(spatial))
        sp = sp + self.ffn_sp(self.norm_sp_ffn(sp))
        se = se + self.ffn_se(self.norm_se_ffn(se))
        return sp, se


class TwoBranchEncoder(nn.Module):
    """Two-branch spatial-spectral fusion encoder for HSI-SR.

    Drop-in for `self.spatial_encoder`: receives the SAME concat tensor the flat
    path builds, i.e. [HR_MSI (n_select_bands) | bicubic-up HSI (n_bands)], splits
    it back into the MSI (RGB) and HSI streams, runs two attention branches with
    repeated cross-modal fusion, and returns `out_dim` (= guide_dim) features for
    the existing flat_out residual head. Fully backward-compatible.

    dim/depth/fusion knobs are read from env (TWOBRANCH_*) so eval can rebuild
    the exact architecture from BACKBONE=twobranch + the saved guide_dim/n_resblocks.
    """

    def __init__(self, n_select_bands, n_bands, out_dim, num_blocks, heads=4):
        super().__init__()
        self.n_select_bands = int(n_select_bands)
        self.n_bands = int(n_bands)
        dim = int(os.environ.get("TWOBRANCH_DIM", str(out_dim)))
        n_branch = max(int(os.environ.get("TWOBRANCH_BLOCKS", str(max(int(num_blocks), 1)))), 1)
        n_fusion = max(int(os.environ.get("TWOBRANCH_FUSION", "2")), 1)
        cr = max(int(os.environ.get("TWOBRANCH_CA_REDUCTION", "16")), 1)
        while dim % heads != 0 and heads > 1:
            heads -= 1
        self.dim = dim

        # stems
        self.spectral_stem = nn.Conv2d(self.n_bands, dim, 3, padding=1)
        self.spatial_stem = nn.Conv2d(self.n_select_bands, dim, 3, padding=1)

        # per-branch encoders (spectral=MDTA, spatial=coordinate attention)
        self.spectral_blocks = nn.ModuleList(
            [RestormerBlock(dim, heads) for _ in range(n_branch)]
        )
        self.spatial_blocks = nn.ModuleList(
            [SpatialAttnBlock(dim, reduction=cr) for _ in range(n_branch)]
        )

        # interleaved cross-modal fusion stages (>=2 depths)
        self.fusion_stages = nn.ModuleList(
            [CrossFusionStage(dim, heads) for _ in range(n_fusion)]
        )
        # how many branch blocks to run before each fusion stage
        self._blocks_per_stage = max(n_branch // n_fusion, 1)
        self._n_branch = n_branch

        # final fuse of the two streams -> out_dim
        self.fuse = nn.Sequential(
            nn.Conv2d(dim * 2, out_dim, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_dim, out_dim, 3, padding=1),
        )

    def forward(self, feat):
        # feat = cat([HR_MSI (n_select_bands), lms (n_bands)], dim=1)
        msi = feat[:, : self.n_select_bands]
        hsi = feat[:, self.n_select_bands : self.n_select_bands + self.n_bands]
        spatial = self.spatial_stem(msi)
        spectral = self.spectral_stem(hsi)

        # interleave: a few branch blocks, then a cross-fusion stage, repeat.
        b_idx = 0
        for s, stage in enumerate(self.fusion_stages):
            stop = self._n_branch if s == len(self.fusion_stages) - 1 else min(
                b_idx + self._blocks_per_stage, self._n_branch
            )
            while b_idx < stop:
                spatial = self.spatial_blocks[b_idx](spatial)
                spectral = self.spectral_blocks[b_idx](spectral)
                b_idx += 1
            spatial, spectral = stage(spatial, spectral)
        # flush any remaining branch blocks
        while b_idx < self._n_branch:
            spatial = self.spatial_blocks[b_idx](spatial)
            spectral = self.spectral_blocks[b_idx](spectral)
            b_idx += 1

        return self.fuse(torch.cat([spatial, spectral], dim=1))



def _build_proc_ttt(bands, args):
    """Replace NeuralSpectralBlock2d in U-Net process slots with a TTT layer (PROC_AS_TTT=1)."""
    t=str(getattr(args,"ttt_adapter_type","vittt_lact"))
    if t=="vittt":
        return ViT3TTTAdapter(bands=bands,hidden=int(getattr(args,"ttt_hidden",64)),head_dim=int(getattr(args,"ttt_head_dim",16)),depth=int(getattr(args,"ttt_vit_depth",1)),inner_lr=float(getattr(args,"ttt_inner_lr",1.0)),scale=float(getattr(args,"ttt_scale",0.05)))
    if t=="lact_window":
        return LaCTWindowTTTAdapter(bands=bands,hidden=int(getattr(args,"ttt_hidden",32)),head_dim=int(getattr(args,"ttt_head_dim",8)),window_size=int(getattr(args,"ttt_lact_window_size",8)),depth=int(getattr(args,"ttt_lact_depth",2)),inter_multi=float(getattr(args,"ttt_lact_inter_multi",1.0)),scale=float(getattr(args,"ttt_scale",0.05)))
    if t=="spectral":
        return SpectralTTTAdapter(bands=bands,hidden=int(getattr(args,"ttt_hidden",32)),kernel_size=int(getattr(args,"ttt_kernel_size",7)),scale=float(getattr(args,"ttt_scale",0.05)))
    return ViT3LaCTTTTAdapter(bands=bands,hidden=int(getattr(args,"ttt_hidden",64)),head_dim=int(getattr(args,"ttt_head_dim",16)),vit_depth=int(getattr(args,"ttt_vit_depth",1)),lact_depth=int(getattr(args,"ttt_lact_depth",1)),window_size=int(getattr(args,"ttt_lact_window_size",8)),inner_lr=float(getattr(args,"ttt_inner_lr",1.0)),inter_multi=float(getattr(args,"ttt_lact_inter_multi",1.0)),scale=float(getattr(args,"ttt_scale",0.05)))


class LSOModel(nn.Module):
    def __init__(self, args=None, bilinear=True, n_select_bands=3, n_bands=31, sf= 4):
        super(LSOModel, self).__init__()
        
        patch_size = [args.patch_size, args.patch_size]
        width = args.width 
        num_token = args.num_token
        num_basis = args.num_basis
        # 添加缺失的参数
        self.n_select_bands = n_select_bands
        self.n_bands = n_bands
        
        self.guide_dim = args.guide_dim # 128
        self.n_resblocks = args.n_resblocks # 4

        self.sf = sf # 4
        self.use_flat_ttt_head = bool(getattr(args, "use_flat_ttt_head", False))
        self.residual_gamma = nn.Parameter(torch.ones(1))
        
        if self.use_flat_ttt_head:
            self.flat_out = OutConv(self.guide_dim, self.n_bands)
        else:
            # multiscale modules - 只保留2层下采样
            self.inc = DoubleConv(self.guide_dim+2, width) # lift 

            self.down1 = Down(width, width)
            self.down2 = Down(width, width)
            # self.down3 = Down(width, width)

            # Up 的 in_channels 应该是 concat 后的通道数：x1_channels + x2_channels
            # up1: process4(x4) [512] + process3(x3) [256] = 768 -> 256
            self.up1 = Up(width + width, width)  # 从 x4 开始上采样
            # up2: up1输出 [256] + process2(x2) [128] = 384 -> 128
            self.up2 = Up(width + width, width)
            # up3: up2输出 [128] + process1(x1) [64] = 192 -> 64
            # self.up3 = Up(width + width, width)

            self.outc = OutConv(width, self.n_bands)

            # Patchified Neural Spectral Blocks - 删除 process5
            self.process1 = NeuralSpectralBlock2d(width, num_basis, patch_size, num_token)
            self.process2 = NeuralSpectralBlock2d(width, num_basis, patch_size, num_token)
            self.process3 = NeuralSpectralBlock2d(width, num_basis, patch_size, num_token)
            if os.environ.get("PROC_AS_TTT") == "1":
                self.process1 = _build_proc_ttt(width, args)
                self.process2 = _build_proc_ttt(width, args)
                self.process3 = _build_proc_ttt(width, args)
            self._unet_ttt = os.environ.get("UNET_LAYERS_AS_TTT") == "1"
            if self._unet_ttt:
                self.process1 = nn.Identity()
                self.process2 = nn.Identity()
                self.process3 = nn.Identity()
                self.ttt_l1 = _build_proc_ttt(width, args)
                self.ttt_l2 = _build_proc_ttt(width, args)
                self.ttt_l3 = _build_proc_ttt(width, args)
                self.ttt_l4 = _build_proc_ttt(width, args)
                self.ttt_l5 = _build_proc_ttt(width, args)
            # self.process4 = NeuralSpectralBlock2d(width, num_basis, patch_size, num_token)

        # spatial encoder - 修复参数 # 默认就是 n_resblocks = 4, n_feats = 128
        if os.environ.get("BACKBONE", "edsr") == "rfdn":
            self.spatial_encoder = RFDNEncoder(self.n_select_bands + self.n_bands, self.guide_dim, self.n_resblocks)
        elif os.environ.get("BACKBONE", "edsr") == "restormer":
            self.spatial_encoder = RestormerEncoder(self.n_select_bands + self.n_bands, self.guide_dim, self.n_resblocks)
        elif os.environ.get("BACKBONE", "edsr") == "twobranch":
            self.spatial_encoder = TwoBranchEncoder(self.n_select_bands, self.n_bands, self.guide_dim, self.n_resblocks)
        else:
            self.spatial_encoder = make_edsr_baseline(n_resblocks=self.n_resblocks, n_feats=self.guide_dim, n_colors=self.n_select_bands + self.n_bands)

        self.use_ttt_adapter = bool(getattr(args, "use_ttt_adapter", False))
        self.ttt_adapter_type = str(getattr(args, "ttt_adapter_type", "spectral"))
        ttt_bands = self.guide_dim if self.use_flat_ttt_head else self.n_bands
        if self.use_ttt_adapter:
            if self.ttt_adapter_type == "spectral":
                self.ttt_adapter = SpectralTTTAdapter(
                    bands=ttt_bands,
                    hidden=int(getattr(args, "ttt_hidden", 32)),
                    kernel_size=int(getattr(args, "ttt_kernel_size", 7)),
                    scale=float(getattr(args, "ttt_scale", 0.05)),
                )
            elif self.ttt_adapter_type == "lact_window":
                self.ttt_adapter = LaCTWindowTTTAdapter(
                    bands=ttt_bands,
                    hidden=int(getattr(args, "ttt_hidden", 32)),
                    head_dim=int(getattr(args, "ttt_head_dim", 8)),
                    window_size=int(getattr(args, "ttt_lact_window_size", 8)),
                    depth=int(getattr(args, "ttt_lact_depth", 2)),
                    inter_multi=float(getattr(args, "ttt_lact_inter_multi", 1.0)),
                    scale=float(getattr(args, "ttt_scale", 0.05)),
                    shift_windows=bool(getattr(args, "ttt_lact_shift_windows", False)),
                    use_muon=bool(getattr(args, "ttt_lact_use_muon", False)),
                    muon_steps=int(getattr(args, "ttt_lact_muon_steps", 5)),
                )
            elif self.ttt_adapter_type == "vittt":
                self.ttt_adapter = ViT3TTTAdapter(
                    bands=ttt_bands,
                    hidden=int(getattr(args, "ttt_hidden", 64)),
                    head_dim=int(getattr(args, "ttt_head_dim", 16)),
                    depth=int(getattr(args, "ttt_vit_depth", 1)),
                    inner_lr=float(getattr(args, "ttt_inner_lr", 1.0)),
                    scale=float(getattr(args, "ttt_scale", 0.05)),
                )
            elif self.ttt_adapter_type == "vittt_lact":
                self.ttt_adapter = ViT3LaCTTTTAdapter(
                    bands=ttt_bands,
                    hidden=int(getattr(args, "ttt_hidden", 64)),
                    head_dim=int(getattr(args, "ttt_head_dim", 16)),
                    vit_depth=int(getattr(args, "ttt_vit_depth", 1)),
                    lact_depth=int(getattr(args, "ttt_lact_depth", 1)),
                    window_size=int(getattr(args, "ttt_lact_window_size", 8)),
                    inner_lr=float(getattr(args, "ttt_inner_lr", 1.0)),
                    inter_multi=float(getattr(args, "ttt_lact_inter_multi", 1.0)),
                    scale=float(getattr(args, "ttt_scale", 0.05)),
                    shift_windows=bool(getattr(args, "ttt_lact_shift_windows", False)),
                    use_muon=bool(getattr(args, "ttt_lact_use_muon", False)),
                    muon_steps=int(getattr(args, "ttt_lact_muon_steps", 5)),
                )
            else:
                raise ValueError(f"Unknown ttt_adapter_type: {self.ttt_adapter_type}")
        self.learn_spectral_response = bool(getattr(args, "learn_spectral_response", False))
        if self.learn_spectral_response:
            init_response = make_default_spectral_response(self.n_bands, self.n_select_bands)
            self.spectral_response_logits = nn.Parameter(init_response.clamp_min(1e-8).log())

    def encode_spatial_features(self, HR_MSI, LR_HSI):
        lms = F.interpolate(LR_HSI, scale_factor=self.sf, mode='bicubic', align_corners=False)
        feat = torch.cat([HR_MSI, lms], dim=1)
        x = self.spatial_encoder(feat)  # [B, guide_dim, H, W]
        return lms, x

    def flat_reconstruct_from_features(self, lms, x, adapter_chunk_pixels=None, apply_adapter=True):
        if apply_adapter and self.use_ttt_adapter:
            x = self.ttt_adapter(x, chunk_pixels=adapter_chunk_pixels)
        residual = self.flat_out(x)
        return lms + self.residual_gamma * residual

    def reconstruct_initial(self, HR_MSI, LR_HSI, adapter_chunk_pixels=None):
        # print(HR_MSI.shape)
        # print(lms.shape)
        # print(LR_HSI.shape)
        lms, x = self.encode_spatial_features(HR_MSI, LR_HSI)
        if self.use_flat_ttt_head:
            return self.flat_reconstruct_from_features(lms, x, adapter_chunk_pixels=adapter_chunk_pixels)

        B, C, H, W = x.shape
        # 生成坐标网格
        grid = self.get_grid((B, H, W), x.device)  # [B, H, W, 2]
        grid = grid.permute(0, 3, 1, 2)
        x = torch.cat((x, grid), dim=1)
        
        _unet_ttt = getattr(self, "_unet_ttt", False)

        x1 = self.inc(x) # width
        if _unet_ttt: x1 = self.ttt_l1(x1)

        x2 = self.down1(x1)
        if _unet_ttt: x2 = self.ttt_l2(x2)
        x3 = self.down2(x2)
        if _unet_ttt: x3 = self.ttt_l3(x3)

        HR_MSI2 = F.interpolate(HR_MSI, scale_factor=0.5, mode='bicubic', align_corners=False)

        if _unet_ttt:
            NS_x1, NS_x2, NS_x3 = x1, x2, x3
        else:
            NS_x1 = x1 if os.environ.get("SKIP_PROC1") == "1" else self.process1(x1)
            NS_x2 = x2 if os.environ.get("SKIP_PROC2") == "1" else self.process2(x2)
            NS_x3 = x3 if os.environ.get("SKIP_PROC3") == "1" else self.process3(x3)

        y = self.up1(NS_x3, NS_x2, HR_MSI2)+x2
        if _unet_ttt: y = self.ttt_l4(y)
        y = self.up2(y, NS_x1, HR_MSI)+x1
        if _unet_ttt: y = self.ttt_l5(y)
        
        resnet = self.outc(y)

        return lms + self.residual_gamma * resnet

    def forward(self, HR_MSI, LR_HSI, return_initial=False, adapter_chunk_pixels=None):
        x0 = self.reconstruct_initial(HR_MSI, LR_HSI, adapter_chunk_pixels=adapter_chunk_pixels)
        if self.use_ttt_adapter and not self.use_flat_ttt_head:
            x_hat = self.ttt_adapter(x0, chunk_pixels=adapter_chunk_pixels)
        else:
            x_hat = x0
        if return_initial:
            return x_hat, x0
        return x_hat

    def get_spectral_response(self):
        if not self.learn_spectral_response:
            raise RuntimeError("Spectral response is not learnable in this model.")
        return torch.softmax(self.spectral_response_logits, dim=0)

    def get_grid(self, shape, device):
        """生成坐标网格 [B, H, W, 2] - 优化版本，直接在 GPU 上创建"""
        batchsize, size_x, size_y = shape[0], shape[1], shape[2]
        # 直接在 GPU 上创建，避免 CPU-GPU 传输
        gridx = torch.linspace(0, 1, size_x, dtype=torch.float, device=device)
        gridx = gridx.view(1, size_x, 1, 1).expand(batchsize, -1, size_y, 1)
        gridy = torch.linspace(0, 1, size_y, dtype=torch.float, device=device)
        gridy = gridy.view(1, 1, size_y, 1).expand(batchsize, size_x, -1, 1)
        return torch.cat((gridx, gridy), dim=-1)

# Compatibility alias for code that imports Model from this module.
Model = LSOModel
