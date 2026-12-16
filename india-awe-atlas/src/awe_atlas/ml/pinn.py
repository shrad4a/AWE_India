"""Physics-informed neural network (PINN) for vertical wind-profile reconstruction — EXPERIMENTAL.

Status in v0.1: specification + implementation scaffold. It requires PyTorch, was not trained or
tested in the build environment, and must pass the ablation protocol (ml/ablation.py) against the
raw reanalysis and conventional baselines before any result is reported.

SPECIFICATION
  Inputs      : z (height AGL, scaled by boundary-layer height h), time features (sin/cos hour and day of
                year), reanalysis column features at the site (u, v at the 37/137 levels, BLH, 10-m wind).
  Outputs     : u(z), v(z) [m s-1] at arbitrary z in [z_min, z_max] of the training data (no extrapolation).
  Physics     : steady, horizontally homogeneous boundary-layer momentum balance with first-order closure
                   f (v - v_g) + d/dz (K du/dz) = 0
                  -f (u - u_g) + d/dz (K dv/dz) = 0
                K(z) = kappa u* z (1 - z/h)^2 for z < h (O'Brien-type profile), K = K_min above h.
                u_g, v_g are taken from the reanalysis geostrophic estimate supplied as an input (or the
                reanalysis wind at the top of the column as a proxy — a stated assumption).
  Boundary    : u = v = 0 at z = z0 (roughness length, from ERA5 'forecast_surface_roughness');
                (u, v) -> (u_g, v_g) at the column top.
  Data loss   : MSE between predicted and observed (radiosonde) or reanalysis winds at sampled heights.
  Physics loss: mean squared residual of the two equations at collocation points.
  Weighting   : L = L_data + lambda_phys L_phys + lambda_bc L_bc; lambda chosen on a validation block;
                ablation compares lambda_phys = 0 with lambda_phys > 0 using identical splits and seeds.
  Splits      : blocked by calendar month (and station for multi-station training); test block never
                used for early stopping or lambda selection.
  Optimiser   : Adam (lr 1e-3) then optional L-BFGS; seed fixed; torch deterministic algorithms enabled.
  Architecture: MLP 4 x 64, tanh activations (smooth second derivatives needed for the K term).
LIMITATIONS: the steady Ekman balance neglects baroclinicity, advection, stability effects on K, and
the diurnal cycle of the convective boundary layer common over India; it is a soft prior, not truth.
"""
from __future__ import annotations

from dataclasses import dataclass

KAPPA = 0.4


@dataclass
class PINNConfig:
    hidden: int = 64
    layers: int = 4
    lr: float = 1e-3
    epochs: int = 2000
    lambda_phys: float = 1.0
    lambda_bc: float = 1.0
    seed: int = 0


def require_torch():
    try:
        import torch  # noqa: F401
        return torch
    except ImportError as e:
        raise ImportError("PINN experiments require PyTorch: pip install torch") from e


def build_model(cfg: PINNConfig, n_inputs: int):
    torch = require_torch()
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    layers, d = [], n_inputs
    for _ in range(cfg.layers):
        layers += [torch.nn.Linear(d, cfg.hidden), torch.nn.Tanh()]
        d = cfg.hidden
    layers.append(torch.nn.Linear(d, 2))
    return torch.nn.Sequential(*layers)


def physics_residual(model, z, ctx, f_coriolis, ug, vg, u_star, h, k_min: float = 0.1):
    """Residuals of the steady Ekman momentum balance at collocation heights z (requires_grad)."""
    torch = require_torch()
    inp = torch.cat([z, ctx], dim=1)
    uv = model(inp)
    u, v = uv[:, :1], uv[:, 1:]
    K = torch.where(z < h, KAPPA * u_star * z * (1 - z / h) ** 2, torch.full_like(z, k_min)).clamp(min=k_min)
    du = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
    dv = torch.autograd.grad(v.sum(), z, create_graph=True)[0]
    dKdu = torch.autograd.grad((K * du).sum(), z, create_graph=True)[0]
    dKdv = torch.autograd.grad((K * dv).sum(), z, create_graph=True)[0]
    return f_coriolis * (v - vg) + dKdu, -f_coriolis * (u - ug) + dKdv
