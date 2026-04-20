"""
train_tri.py
============
Defines and trains a feedforward neural network f_theta that maps
local TRI3 element geometry to the cut offset parameter s_norm.

Network
-------
  Input  : 11-dimensional rotation-invariant feature vector
  Output : s_norm in (0,1) via sigmoid
           Physical offset: s = s_norm * sigma
           The cut line is parallel to the chord, shifted by s.

Loss
----
  L = (1/N) * sum_k ( cut_area_from_offset_tri(s_k) - true_area_k )^2

Training details
----------------
  Optimizer : Adam
  Scheduler : ReduceLROnPlateau (patience=10, factor=0.5)
  Split     : 80% train, 20% validation

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
import torch
import torch.nn as nn
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from cut_area_tri import cut_area_from_offset_tri


# ---------------------------------------------------------------------------
# Network definition
# ---------------------------------------------------------------------------

class CutParamNetTri(nn.Module):
    """
    Feedforward network for TRI3 cut parameter prediction.

    Architecture
    ------------
    Input(11) -> Linear(64) -> ReLU -> Linear(64) -> ReLU
              -> Linear(64) -> ReLU -> Linear(1)  -> Sigmoid

    Output: s_norm in (0,1), physical offset = s_norm * sigma.
    """

    def __init__(self, input_dim: int = 11, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch_size, 11)

        Returns
        -------
        (batch_size, 1) in (0,1)
        """
        return self.net(x)


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def compute_loss_tri(pred_params: torch.Tensor,
                     edge_pairs: np.ndarray,
                     inside_flags: np.ndarray,
                     true_areas: torch.Tensor,
                     cross_params: torch.Tensor,
                     sigmas: torch.Tensor,
                     nodes_batch: np.ndarray,
                     centers: torch.Tensor) -> torch.Tensor:
    """
    Compute mean squared area loss for TRI3 batch.

    Samples are grouped by topology (ei, ej, inside pattern).
    Within each group, nodes vary per sample, so we loop over
    individual samples within the group.

    Note: unlike QUAD4, TRI3 has varying node positions per sample,
    so we cannot fully vectorize within a topology group. We loop
    over samples within each group (group sizes are small: ~N/3).

    Parameters
    ----------
    pred_params  : (batch_size, 1) tensor, s_norm in (0,1)
    edge_pairs   : (batch_size, 2) int array
    inside_flags : (batch_size, 3) bool array
    true_areas   : (batch_size,) tensor
    cross_params : (batch_size, 2) tensor, (ti*, tj*)
    sigmas       : (batch_size,) tensor
    nodes_batch  : (batch_size, 3, 2) numpy array
    centers      : (batch_size, 2) tensor, ball center (cx, cy)

    Returns
    -------
    scalar tensor: mean squared area loss
    """
    batch_size = pred_params.shape[0]

    # Group by topology
    keys = [
        (int(edge_pairs[k, 0]), int(edge_pairs[k, 1]),
         bool(inside_flags[k, 0]), bool(inside_flags[k, 1]),
         bool(inside_flags[k, 2]))
        for k in range(batch_size)
    ]
    groups = {}
    for k, key in enumerate(keys):
        groups.setdefault(key, []).append(k)

    total_loss = torch.zeros(1, dtype=pred_params.dtype,
                             device=pred_params.device)

    for key, indices in groups.items():
        ei, ej = key[0], key[1]
        inside = np.array(key[2:5], dtype=bool)
        idx    = torch.tensor(indices, dtype=torch.long)
        idx_np = np.array(indices)

        s_norm_g  = pred_params[idx, 0]           # (group_size,)
        sigma_g   = sigmas[idx]
        s_g       = s_norm_g * sigma_g             # physical offset
        ti_star_g = cross_params[idx, 0]
        tj_star_g = cross_params[idx, 1]
        ta_g      = true_areas[idx]
        xc_g      = centers[idx]                   # (group_size, 2)

        # Batched nodes: (group_size, 3, 2) tensor
        nodes_g = torch.tensor(
            nodes_batch[idx_np], dtype=pred_params.dtype)

        areas = cut_area_from_offset_tri(
            s_g, ti_star_g, tj_star_g, ei, ej, inside, nodes_g, xc_g
        )  # (group_size,)

        diff = areas - ta_g
        total_loss = total_loss + torch.sum(diff * diff)

    return total_loss / batch_size


# ---------------------------------------------------------------------------
# Dataset loading and splitting
# ---------------------------------------------------------------------------

def load_and_split_tri(path: str,
                        train_fraction: float = 0.8,
                        seed: int = 0) -> dict:
    """Load TRI3 dataset and split into train/val."""
    data = np.load(path if path.endswith('.npz') else path + '.npz')

    features     = data['features']        # (N, 11)
    areas        = data['area']            # (N,)
    edge_pairs   = data['edge_pair']       # (N, 2)
    cross_params = data['cross_params']    # (N, 2)
    sigmas       = data['sigma']           # (N,)
    nodes        = data['nodes']           # (N, 3, 2)
    centers      = data['center']          # (N, 2)

    # Inside flags from node signs (features 8,9,10)
    inside = data['features'][:, 8:11] > 0   # (N, 3) bool

    N   = len(features)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)
    n_train = int(N * train_fraction)
    tr, va  = idx[:n_train], idx[n_train:]

    return {
        'feat_train':   features[tr],
        'feat_val':     features[va],
        'area_train':   areas[tr],
        'area_val':     areas[va],
        'edge_train':   edge_pairs[tr],
        'edge_val':     edge_pairs[va],
        'cross_train':  cross_params[tr],
        'cross_val':    cross_params[va],
        'sigma_train':  sigmas[tr],
        'sigma_val':    sigmas[va],
        'nodes_train':  nodes[tr],
        'nodes_val':    nodes[va],
        'center_train': centers[tr],
        'center_val':   centers[va],
        'inside_train': inside[tr],
        'inside_val':   inside[va],
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_tri(dataset_path: str  = 'dataset_tri.npz',
              n_epochs: int      = 200,
              batch_size: int    = 256,
              lr: float          = 1e-3,
              hidden_dim: int    = 64,
              save_path: str     = 'best_model_tri.pt',
              seed: int          = 0):
    """
    Full training loop for TRI3 cut-parameter network.

    Parameters
    ----------
    dataset_path : path to the .npz TRI3 dataset
    n_epochs     : number of training epochs
    batch_size   : mini-batch size
    lr           : initial learning rate
    hidden_dim   : hidden layer width
    save_path    : path to save best model weights
    seed         : random seed
    """
    torch.manual_seed(seed)

    # --- Load data ---
    print(f"Loading dataset from {dataset_path} ...")
    splits = load_and_split_tri(dataset_path, train_fraction=0.8, seed=seed)

    feat_train   = torch.tensor(splits['feat_train'],   dtype=torch.float64)
    feat_val     = torch.tensor(splits['feat_val'],     dtype=torch.float64)
    area_train   = torch.tensor(splits['area_train'],   dtype=torch.float64)
    area_val     = torch.tensor(splits['area_val'],     dtype=torch.float64)
    cross_train  = torch.tensor(splits['cross_train'],  dtype=torch.float64)
    cross_val    = torch.tensor(splits['cross_val'],    dtype=torch.float64)
    sigma_train  = torch.tensor(splits['sigma_train'],  dtype=torch.float64)
    sigma_val    = torch.tensor(splits['sigma_val'],    dtype=torch.float64)
    center_train = torch.tensor(splits['center_train'], dtype=torch.float64)
    center_val   = torch.tensor(splits['center_val'],   dtype=torch.float64)

    edge_train   = splits['edge_train']     # numpy, kept as-is
    edge_val     = splits['edge_val']
    inside_train = splits['inside_train']
    inside_val   = splits['inside_val']
    nodes_train  = splits['nodes_train']    # numpy (N, 3, 2)
    nodes_val    = splits['nodes_val']

    N_train = len(feat_train)
    N_val   = len(feat_val)
    print(f"  Train samples : {N_train}")
    print(f"  Val   samples : {N_val}")

    # --- Model, optimizer, scheduler ---
    model = CutParamNetTri(input_dim=11, hidden_dim=hidden_dim).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=10, factor=0.5, min_lr=1e-6)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel parameters: {n_params}")
    print(f"Training for {n_epochs} epochs, batch_size={batch_size}, "
          f"lr={lr}\n")

    best_val_loss = float('inf')
    best_epoch    = 0

    print(f"  {'epoch':>6}  {'L_area_train':>14}  {'L_area_val':>14}  "
          f"{'lr':>10}")
    print("  " + "-" * 50)

    for epoch in range(1, n_epochs + 1):

        # --- Training ---
        model.train()
        train_loss_sum = 0.0
        n_batches      = 0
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
            nodes_batch  = nodes_train[idx_np]
            center_batch = center_train[idx]

            optimizer.zero_grad()
            pred = model(x_batch)

            loss = compute_loss_tri(
                pred, edge_batch, inside_batch,
                area_batch, cross_batch, sigma_batch,
                nodes_batch, center_batch
            )
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            n_batches      += 1

        train_loss = train_loss_sum / n_batches

        # --- Validation ---
        model.eval()
        with torch.no_grad():
            val_loss_sum  = 0.0
            n_val_batches = 0

            for start in range(0, N_val, batch_size):
                end          = min(start + batch_size, N_val)
                x_val_b      = feat_val[start:end]
                area_val_b   = area_val[start:end]
                edge_val_b   = edge_val[start:end]
                inside_val_b = inside_val[start:end]
                cross_val_b  = cross_val[start:end]
                sigma_val_b  = sigma_val[start:end]
                nodes_val_b  = nodes_val[start:end]
                center_val_b = center_val[start:end]

                pred_val = model(x_val_b)
                loss_val = compute_loss_tri(
                    pred_val, edge_val_b, inside_val_b,
                    area_val_b, cross_val_b, sigma_val_b,
                    nodes_val_b, center_val_b
                )
                val_loss_sum  += loss_val.item()
                n_val_batches += 1

            val_loss = val_loss_sum / n_val_batches

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch    = epoch
            torch.save(model.state_dict(), save_path)

        if epoch % 10 == 0 or epoch == 1:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"  {epoch:>6}  {train_loss:>14.4e}  "
                  f"{val_loss:>14.4e}  {current_lr:>10.2e}")

    print()
    print(f"Training complete.")
    print(f"  Best val loss : {best_val_loss:.6e}  (epoch {best_epoch})")
    print(f"  Model saved to: {save_path}")

    return model


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_tri(
        dataset_path = 'dataset_tri.npz',
        n_epochs     = 200,
        batch_size   = 256,
        lr           = 1e-3,
        hidden_dim   = 64,
        save_path    = 'best_model_tri.pt',
        seed         = 0,
    )
