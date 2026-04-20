"""
train.py
========
Defines and trains a feedforward neural network f_theta that maps
local element geometry to cut parameters (ti, tj).

Network
-------
  Input  : 9-dimensional feature vector x (see dataset_generator.py)
  Output : (ti, tj) in (0,1)^2  -- the two edge crossing parameters
  Hidden : 3 layers, 64 neurons each, ReLU activations
  Output activation: sigmoid (enforces output in (0,1))

Loss
----
  L = L_area + lambda * L_normal

  L_area   = (1/N) * sum_k ( cut_area(ti_k, tj_k) - true_area_k )^2

  L_normal = (1/N) * sum_k ( d_hat_k . n_radial_k )^2
             where d_hat    = (Pj - Pi) / |Pj - Pi|   (cut line direction)
                   n_radial = (M - x_c) / |M - x_c|   (radial at midpoint)
                   M        = (Pi + Pj) / 2

  lambda is a tunable weight. The two terms have different scales:
    L_area   ~ 1e-4  (from previous run)
    L_normal ~ 0.28  (from validate.py on area-only model)
  so lambda should be small (e.g. 1e-4) to keep them comparable.

Training details
----------------
  Optimizer : Adam
  Scheduler : ReduceLROnPlateau (patience=10, factor=0.5)
  Split     : 80% train, 20% validation
  The training loop monitors total validation loss and saves best model.
  Both L_area and L_normal are printed separately for monitoring.

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
import torch
import torch.nn as nn
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from cut_area import cut_area, cut_area_batch, cut_area_from_offset


# ---------------------------------------------------------------------------
# Network definition
# ---------------------------------------------------------------------------

class CutParamNet(nn.Module):
    """
    Feedforward network mapping local geometry to cut parameters (ti, tj).

    Architecture
    ------------
    Input(9) -> Linear(64) -> ReLU -> Linear(64) -> ReLU
             -> Linear(64) -> ReLU -> Linear(2)  -> Sigmoid

    The sigmoid output ensures ti, tj in (0,1).
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),   # output in (0,1), interpreted as s/sigma
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : tensor of shape (batch_size, 9)

        Returns
        -------
        tensor of shape (batch_size, 1) with values in (0,1)
        Interpreted as s/sigma: physical offset = output * sigma
        """
        return self.net(x)


# ---------------------------------------------------------------------------
# Edge point (batched, differentiable)
# ---------------------------------------------------------------------------

def edge_point_batch(t: torch.Tensor, edge_idx: int,
                     h: float) -> torch.Tensor:
    """
    Batched edge point computation.

    Parameters
    ----------
    t        : (batch_size,) tensor of crossing parameters in (0,1)
    edge_idx : int, same for all samples in the batch
    h        : element size

    Returns
    -------
    tensor of shape (batch_size, 2)
    """
    zero = torch.zeros_like(t)
    H    = torch.full_like(t, h)
    if edge_idx == 0:
        return torch.stack([t * h,           zero         ], dim=1)
    elif edge_idx == 1:
        return torch.stack([H,               t * h        ], dim=1)
    elif edge_idx == 2:
        return torch.stack([(1.0 - t) * h,  H            ], dim=1)
    else:
        return torch.stack([zero,            (1.0-t) * h  ], dim=1)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def compute_losses(pred_params: torch.Tensor,
                   edge_pairs: np.ndarray,
                   inside_flags: np.ndarray,
                   true_areas: torch.Tensor,
                   cross_params: torch.Tensor,
                   sigmas: torch.Tensor,
                   h: float = 1.0):
    """
    Compute L_area for the offset parametrization.

    The network outputs s_norm in (0,1) = s/sigma.
    Physical offset: s = s_norm * sigma.
    The cut line is parallel to the chord, shifted by s along the normal.

    L_area = mean( (cut_area_from_offset(s) - true_area)^2 )

    Parameters
    ----------
    pred_params  : (batch_size, 1) tensor, network output s/sigma in (0,1)
    edge_pairs   : (batch_size, 2) int array, crossed edge indices
    inside_flags : (batch_size, 4) bool array, node inside/outside mask
    true_areas   : (batch_size,) tensor, ground truth areas
    cross_params : (batch_size, 2) tensor, exact chord crossings (ti*, tj*)
    sigmas       : (batch_size,) tensor, sagitta values
    h            : element size (1.0 for normalized coords)

    Returns
    -------
    l_area : scalar tensor, mean squared area error
    """
    batch_size = pred_params.shape[0]

    # Group samples by topology (ei, ej, inside pattern)
    batch_size = pred_params.shape[0]
    keys = [
        (int(edge_pairs[k, 0]), int(edge_pairs[k, 1]),
         bool(inside_flags[k, 0]), bool(inside_flags[k, 1]),
         bool(inside_flags[k, 2]), bool(inside_flags[k, 3]))
        for k in range(batch_size)
    ]
    groups = {}
    for k, key in enumerate(keys):
        groups.setdefault(key, []).append(k)

    total_area = torch.zeros(1, dtype=pred_params.dtype,
                             device=pred_params.device)

    for key, indices in groups.items():
        ei, ej = key[0], key[1]
        inside = np.array(key[2:6], dtype=bool)
        idx    = torch.tensor(indices, dtype=torch.long)

        # s_norm in (0,1), s = s_norm * sigma
        s_norm   = pred_params[idx, 0]              # (group_size,)
        sigma_g  = sigmas[idx]                       # (group_size,)
        s_g      = s_norm * sigma_g                  # physical offset

        ti_star_g = cross_params[idx, 0]             # (group_size,)
        tj_star_g = cross_params[idx, 1]
        ta_g      = true_areas[idx]

        areas = cut_area_from_offset(
            s_g, ti_star_g, tj_star_g, ei, ej, inside, h)
        diff  = areas - ta_g
        total_area = total_area + torch.sum(diff * diff)

    return total_area / batch_size


# ---------------------------------------------------------------------------
# Dataset loading and splitting
# ---------------------------------------------------------------------------

def load_and_split(path: str,
                   train_fraction: float = 0.8,
                   seed: int = 0):
    """
    Load dataset from .npz and split into train/validation sets.
    """
    data = np.load(path if path.endswith('.npz') else path + '.npz')

    features     = data['features']       # (N, 9)
    areas        = data['area']           # (N,)
    edge_pairs   = data['edge_pair']      # (N, 2)
    cross_params = data['cross_params']   # (N, 2)

    # Reconstruct inside bool array from node signs (features 5..8)
    node_signs = features[:, 5:9]
    inside     = node_signs > 0           # (N, 4) bool

    N = len(features)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    n_train = int(N * train_fraction)
    tr, va = idx[:n_train], idx[n_train:]

    sigma = data['sigma']                     # (N,)

    return {
        'feat_train':   features[tr],
        'feat_val':     features[va],
        'area_train':   areas[tr],
        'area_val':     areas[va],
        'edge_train':   edge_pairs[tr],
        'edge_val':     edge_pairs[va],
        'cross_train':  cross_params[tr],
        'cross_val':    cross_params[va],
        'inside_train': inside[tr],
        'inside_val':   inside[va],
        'sigma_train':  sigma[tr],
        'sigma_val':    sigma[va],
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(dataset_path: str    = 'dataset_cut_elements.npz',
          n_epochs: int        = 200,
          batch_size: int      = 256,
          lr: float            = 1e-3,
          hidden_dim: int      = 64,
          lam: float           = 1e-4,
          h: float             = 1.0,
          save_path: str       = 'best_model.pt',
          seed: int            = 0):
    """
    Full training loop with combined L_area + lambda * L_normal loss.

    Parameters
    ----------
    dataset_path : path to the .npz dataset
    n_epochs     : number of training epochs
    batch_size   : mini-batch size
    lr           : initial learning rate for Adam
    hidden_dim   : hidden layer width
    lam          : weight for L_normal  (lambda)
    h            : element size (must match dataset)
    save_path    : path to save the best model weights
    seed         : random seed
    """
    torch.manual_seed(seed)

    # --- Load data ---
    print(f"Loading dataset from {dataset_path} ...")
    splits = load_and_split(dataset_path, train_fraction=0.8, seed=seed)

    feat_train   = torch.tensor(splits['feat_train'],   dtype=torch.float64)
    feat_val     = torch.tensor(splits['feat_val'],     dtype=torch.float64)
    area_train   = torch.tensor(splits['area_train'],   dtype=torch.float64)
    area_val     = torch.tensor(splits['area_val'],     dtype=torch.float64)
    edge_train   = splits['edge_train']
    edge_val     = splits['edge_val']
    inside_train = splits['inside_train']
    inside_val   = splits['inside_val']
    cross_train = torch.tensor(splits['cross_train'], dtype=torch.float64)
    cross_val   = torch.tensor(splits['cross_val'],   dtype=torch.float64)
    sigma_train = torch.tensor(splits['sigma_train'], dtype=torch.float64)
    sigma_val   = torch.tensor(splits['sigma_val'],   dtype=torch.float64)

    N_train = len(feat_train)
    N_val   = len(feat_val)
    print(f"  Train samples : {N_train}")
    print(f"  Val   samples : {N_val}")

    # --- Model, optimizer, scheduler ---
    model = CutParamNet(input_dim=9, hidden_dim=hidden_dim).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5, min_lr=1e-6
    )

    print(f"\nModel parameters: "
          f"{sum(p.numel() for p in model.parameters())}")
    print(f"Training for {n_epochs} epochs, batch_size={batch_size}, "
          f"lr={lr}, lambda={lam}\n")

    best_val_loss = float('inf')
    best_epoch    = 0

    print(f"  {'epoch':>6}  {'L_area_train':>14}  {'L_area_val':>14}  "
          f"{'lr':>10}")
    print("  " + "-" * 48)

    for epoch in range(1, n_epochs + 1):

        # --- Training ---
        model.train()
        train_area_sum = 0.0
        n_batches = 0

        perm = torch.randperm(N_train)

        for start in range(0, N_train, batch_size):
            idx    = perm[start : start + batch_size]
            idx_np = idx.numpy()

            x_batch      = feat_train[idx]
            area_batch   = area_train[idx]
            edge_batch   = edge_train[idx_np]
            inside_batch = inside_train[idx_np]
            cross_batch  = cross_train[idx]
            sigma_batch  = sigma_train[idx]

            optimizer.zero_grad()
            pred = model(x_batch)

            l_area = compute_losses(
                pred, edge_batch, inside_batch,
                area_batch, cross_batch, sigma_batch, h
            )
            loss = l_area
            loss.backward()
            optimizer.step()

            train_area_sum += l_area.item()
            n_batches += 1

        train_area = train_area_sum / n_batches

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            val_area_sum  = 0.0
            n_val_batches = 0

            for start in range(0, N_val, batch_size):
                end          = min(start + batch_size, N_val)
                x_val_b      = feat_val[start:end]
                area_val_b   = area_val[start:end]
                edge_val_b   = edge_val[start:end]
                inside_val_b = inside_val[start:end]
                cross_val_b  = cross_val[start:end]
                sigma_val_b  = sigma_val[start:end]

                pred_val = model(x_val_b)
                l_a = compute_losses(
                    pred_val, edge_val_b, inside_val_b,
                    area_val_b, cross_val_b, sigma_val_b, h
                )
                val_area_sum  += l_a.item()
                n_val_batches += 1

            val_area  = val_area_sum / n_val_batches
            val_total = val_area

        scheduler.step(val_total)

        if val_total < best_val_loss:
            best_val_loss = val_total
            best_epoch    = epoch
            torch.save(model.state_dict(), save_path)

        if epoch % 10 == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  {epoch:>6}  {train_area:>14.4e}  "
                  f"{val_total:>14.4e}  {current_lr:>10.2e}")

    print()
    print(f"Training complete.")
    print(f"  Best val loss : {best_val_loss:.6e}  (epoch {best_epoch})")
    print(f"  Model saved to: {save_path}")

    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train(
        dataset_path = 'dataset_multiscale.npz',
        n_epochs     = 200,
        batch_size   = 256,
        lr           = 1e-3,
        hidden_dim   = 64,
        lam          = 1e-2,
        h            = 1.0,
        save_path    = 'best_model_offset.pt',
        seed         = 0,
    )
