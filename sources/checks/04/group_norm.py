"""Group normalization that fits in 16-bit floats. Same answer as torch.nn.GroupNorm; needs only PyTorch, on a computer."""
import torch


def safe_group_norm(x, gn):
    n, c, h, w = x.shape
    y = x.reshape(n, gn.num_groups, -1)
    y = y - y.mean(2, keepdim=True)
    top = y.abs().amax(2, keepdim=True) + gn.eps ** 0.5      # divide first: no square can pass 1
    y, e = y / top, gn.eps ** 0.5 / top
    y = y / torch.sqrt((y * y).mean(2, keepdim=True) + e * e)
    return y.reshape(n, c, h, w) * gn.weight.view(1, -1, 1, 1) + gn.bias.view(1, -1, 1, 1)


if __name__ == "__main__":
    torch.manual_seed(0); gn = torch.nn.GroupNorm(32, 128); torch.nn.init.normal_(gn.weight); torch.nn.init.normal_(gn.bias)
    for size in (1e-4, 1, 400):
        x = torch.randn(2, 128, 56, 56) * size
        print(f"values up to {x.abs().max():.4g}: largest difference from torch.nn.GroupNorm {(safe_group_norm(x, gn) - gn(x)).abs().max():.2g}")
    h = x.half(); print(f"the same values in 16 bits: largest {h.abs().max():.0f}, squares that become infinite {torch.isinf(h * h).float().mean():.0%}")
