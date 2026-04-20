"""
validate.py
===========
Evaluates the trained network on a held-out test set.

Metrics computed
----------------
1. Area error (primary):
     A_err = |cut_area(ti_pred, tj_pred) - true_area|

2. Normal alignment error:
     L_normal = (d_hat . n_radial)^2
   where d_hat = (Pj - Pi) / |Pj - Pi| is the cut line direction and
   n_radial = (M - x_c) / |M - x_c| is the radial direction at the
   chord midpoint M = (Pi + Pj) / 2.
   A perfectly tangent cut line gives L_normal = 0.

3. Baseline comparison:
   The same A_err computed using the exact crossing parameters (ti*, tj*)
   from the dataset (chord baseline), for a head-to-head comparison.

Results are broken down by:
  - topological case (1, 2, or 3 nodes inside)
  - delta/h ratio bin

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from cut_area import cut_area_batch, edge_point
from train import CutParamNet, load_and_split


# ---------------------------------------------------------------------------
# Geometry helpers (numpy, no grad needed)
# ---------------------------------------------------------------------------

def edge_point_np(t: float, edge_idx: int, h: float) -> np.ndarray:
    """Returns the 2D crossing point on edge edge_idx at parameter t."""
    if edge_idx == 0:
        return np.array([t * h, 0.0])
    elif edge_idx == 1:
        return np.array([h, t * h])
    elif edge_idx == 2:
        return np.array([(1.0 - t) * h, h])
    else:
        return np.array([0.0, (1.0 - t) * h])


def normal_alignment_error(ti: float, tj: float,
                            ei: int, ej: int,
                            cx: float, cy: float,
                            h: float) -> float:
    """
    Compute L_normal = (d_hat . n_radial)^2 for one sample.

    Parameters
    ----------
    ti, tj  : crossing parameters
    ei, ej  : edge indices
    cx, cy  : ball center in physical coordinates
    h       : element size

    Returns
    -------
    float in [0, 1]: 0 = perfectly tangent, 1 = perfectly radial (worst)
    """
    Pi = edge_point_np(ti, ei, h)
    Pj = edge_point_np(tj, ej, h)

    # Cut line direction
    d = Pj - Pi
    d_norm = np.linalg.norm(d)
    if d_norm < 1e-12:
        return 0.0
    d_hat = d / d_norm

    # Radial direction at chord midpoint
    M = 0.5 * (Pi + Pj)
    xc = np.array([cx, cy])
    r = M - xc
    r_norm = np.linalg.norm(r)
    if r_norm < 1e-12:
        return 0.0
    n_radial = r / r_norm

    return float((np.dot(d_hat, n_radial)) ** 2)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def evaluate(model_path: str  = 'best_model_lam1e-2.pt',
             dataset_path: str = 'dataset_cut_elements.npz',
             h: float          = 1.0,
             hidden_dim: int   = 64,
             seed: int         = 0):
    """
    Load the trained model and evaluate on the validation split.

    Uses the same train/val split as train.py (seed=0, 80/20).
    """

    # --- Load data (val split only) ---
    print("Loading dataset ...")
    splits = load_and_split(dataset_path, train_fraction=0.8, seed=seed)

    feat_val    = torch.tensor(splits['feat_val'],   dtype=torch.float64)
    area_val    = splits['area_val']                 # numpy float32
    edge_val    = splits['edge_val']                 # numpy int32
    cross_val   = splits['cross_val']                # numpy float32 (ti*, tj*)
    inside_val  = splits['inside_val']               # numpy bool

    N = len(feat_val)
    print(f"Validation samples: {N}\n")

    # --- Load model ---
    model = CutParamNet(input_dim=9, hidden_dim=hidden_dim).double()
    model.load_state_dict(torch.load(model_path,
                                     map_location='cpu',
                                     weights_only=True))
    model.eval()
    print(f"Model loaded from {model_path}\n")

    # --- Run inference ---
    with torch.no_grad():
        pred_params = model(feat_val)   # (N, 2)
    pred_np = pred_params.numpy()       # (N, 2)

    # --- Compute per-sample metrics ---
    aerr_net      = np.zeros(N, dtype=np.float64)
    aerr_baseline = np.zeros(N, dtype=np.float64)
    lnormal_net   = np.zeros(N, dtype=np.float64)
    lnormal_base  = np.zeros(N, dtype=np.float64)

    # Group by topology for batched cut_area
    keys = [
        (int(edge_val[k, 0]), int(edge_val[k, 1]),
         bool(inside_val[k, 0]), bool(inside_val[k, 1]),
         bool(inside_val[k, 2]), bool(inside_val[k, 3]))
        for k in range(N)
    ]
    groups = {}
    for k, key in enumerate(keys):
        groups.setdefault(key, []).append(k)

    print("Computing area errors ...")
    for key, indices in groups.items():
        ei, ej = key[0], key[1]
        inside = np.array(key[2:6], dtype=bool)
        idx    = np.array(indices)

        # Network predictions
        ti_net = torch.tensor(pred_np[idx, 0], dtype=torch.float64)
        tj_net = torch.tensor(pred_np[idx, 1], dtype=torch.float64)
        areas_net = cut_area_batch(ti_net, tj_net, ei, ej, inside, h).numpy()
        aerr_net[idx] = np.abs(areas_net - area_val[idx])

        # Chord baseline (exact crossing parameters)
        ti_base = torch.tensor(cross_val[idx, 0].astype(np.float64),
                               dtype=torch.float64)
        tj_base = torch.tensor(cross_val[idx, 1].astype(np.float64),
                               dtype=torch.float64)
        areas_base = cut_area_batch(ti_base, tj_base, ei, ej, inside, h).numpy()
        aerr_baseline[idx] = np.abs(areas_base - area_val[idx])

    # Normal alignment (per sample, numpy loop -- not on critical path)
    print("Computing normal alignment errors ...")
    for k in range(N):
        # Ball center in physical coords: feat[0]*h, feat[1]*h
        cx = float(feat_val[k, 0].item()) * h
        cy = float(feat_val[k, 1].item()) * h
        ei = int(edge_val[k, 0])
        ej = int(edge_val[k, 1])

        lnormal_net[k] = normal_alignment_error(
            pred_np[k, 0], pred_np[k, 1], ei, ej, cx, cy, h)
        lnormal_base[k] = normal_alignment_error(
            float(cross_val[k, 0]), float(cross_val[k, 1]),
            ei, ej, cx, cy, h)

    # --- Report: overall summary ---
    print()
    print("=" * 68)
    print("Overall summary")
    print("=" * 68)
    print(f"  {'Metric':<30}  {'Network':>14}  {'Baseline':>14}")
    print("  " + "-" * 62)
    print(f"  {'mean A_err':<30}  "
          f"{aerr_net.mean():>14.4e}  {aerr_baseline.mean():>14.4e}")
    print(f"  {'median A_err':<30}  "
          f"{np.median(aerr_net):>14.4e}  {np.median(aerr_baseline):>14.4e}")
    print(f"  {'max A_err':<30}  "
          f"{aerr_net.max():>14.4e}  {aerr_baseline.max():>14.4e}")
    print(f"  {'mean L_normal':<30}  "
          f"{lnormal_net.mean():>14.4e}  {lnormal_base.mean():>14.4e}")
    print(f"  {'median L_normal':<30}  "
          f"{np.median(lnormal_net):>14.4e}  {np.median(lnormal_base):>14.4e}")

    # --- Report: breakdown by nodes inside ---
    print()
    print("=" * 68)
    print("Breakdown by number of nodes inside")
    print("=" * 68)
    print(f"  {'nodes_in':<10}  {'N':>6}  "
          f"{'mean_Aerr_net':>14}  {'mean_Aerr_base':>14}  "
          f"{'mean_Lnorm_net':>15}")
    print("  " + "-" * 65)
    inside_counts = inside_val.sum(axis=1)
    for n_in in [1, 2, 3]:
        mask = inside_counts == n_in
        if mask.sum() == 0:
            continue
        print(f"  {n_in:<10}  {mask.sum():>6}  "
              f"{aerr_net[mask].mean():>14.4e}  "
              f"{aerr_baseline[mask].mean():>14.4e}  "
              f"{lnormal_net[mask].mean():>15.4e}")

    # --- Report: breakdown by delta/h ratio ---
    print()
    print("=" * 68)
    print("Breakdown by delta/h ratio")
    print("=" * 68)
    print(f"  {'delta/h bin':<14}  {'N':>6}  "
          f"{'mean_Aerr_net':>14}  {'mean_Aerr_base':>14}  "
          f"{'mean_Lnorm_net':>15}")
    print("  " + "-" * 68)

    # delta/h is stored in feature index 2 (already normalized)
    delta_over_h = feat_val[:, 2].numpy()
    bins = [(1.5, 2.5), (2.5, 4.0), (4.0, 6.0), (6.0, 10.1)]
    for lo, hi in bins:
        mask = (delta_over_h >= lo) & (delta_over_h < hi)
        if mask.sum() == 0:
            continue
        label = f"[{lo:.1f}, {hi:.1f})"
        print(f"  {label:<14}  {mask.sum():>6}  "
              f"{aerr_net[mask].mean():>14.4e}  "
              f"{aerr_baseline[mask].mean():>14.4e}  "
              f"{lnormal_net[mask].mean():>15.4e}")

    print()
    print("Note: L_normal = (d_hat . n_radial)^2,  range [0,1].")
    print("      0 = cut line perfectly tangent to circle (ideal).")
    print("      1 = cut line perfectly radial (worst).")
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    evaluate(
        model_path   = 'best_model_lam1e-2.pt',
        dataset_path = 'dataset_cut_elements.npz',
        h            = 1.0,
        hidden_dim   = 64,
        seed         = 0,
    )
