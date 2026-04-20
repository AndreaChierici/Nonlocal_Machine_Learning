"""
convergence_study_network.py
============================
Convergence study for the trained network vs the chord baseline.

Setup (matching physical FEM usage):
  - delta is FIXED (physical nonlocal horizon)
  - h is varied by halving (mesh refinement)
  - delta/h therefore doubles at each level

At each refinement level we:
  1. Generate fresh cut configurations at that h
  2. Run the trained network (features are normalized by h,
     so the network sees scale-invariant inputs)
  3. Compute A_err for both network and chord baseline
  4. Estimate empirical convergence rate from consecutive levels

Important: the network was trained with delta/h in [1.5, 10].
At fine levels delta/h may exceed 10 (out of distribution).
This is flagged in the output.

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dataset_generator import generate_dataset
from cut_area import cut_area_batch, cut_area_from_offset
from train import CutParamNet


# ---------------------------------------------------------------------------
# Helper: evaluate network and baseline on a dataset
# ---------------------------------------------------------------------------

def evaluate_level(data: dict,
                   model: torch.nn.Module,
                   h: float) -> dict:
    """
    Compute A_err for both network and chord baseline on one refinement level.

    Parameters
    ----------
    data  : dict from generate_dataset
    model : trained CutParamNet
    h     : element size for this level

    Returns
    -------
    dict with keys:
      'aerr_net'      : (N,) array, network area errors
      'aerr_baseline' : (N,) array, chord baseline area errors
    """
    N            = len(data['features'])
    features     = torch.tensor(data['features'],     dtype=torch.float64)
    true_areas   = data['area']                        # numpy float32
    edge_pairs   = data['edge_pair']                   # numpy int32
    cross_params = data['cross_params']                # numpy float32
    inside_flags = data['inside_count']                # not used directly
    node_signs   = data['features'][:, 5:9]
    inside       = node_signs > 0                      # (N, 4) bool

    # --- Network predictions ---
    sigma     = data['sigma'].astype(np.float64)   # (N,)

    model.eval()
    with torch.no_grad():
        pred = model(features).numpy()   # (N, 1), s_norm in (0,1)

    aerr_net      = np.zeros(N, dtype=np.float64)
    aerr_baseline = np.zeros(N, dtype=np.float64)

    # Group by topology for batched computation
    keys = [
        (int(edge_pairs[k, 0]), int(edge_pairs[k, 1]),
         bool(inside[k, 0]), bool(inside[k, 1]),
         bool(inside[k, 2]), bool(inside[k, 3]))
        for k in range(N)
    ]
    groups = {}
    for k, key in enumerate(keys):
        groups.setdefault(key, []).append(k)

    for key, indices in groups.items():
        ei, ej      = key[0], key[1]
        inside_mask = np.array(key[2:6], dtype=bool)
        idx         = np.array(indices)

        # Network: s = s_norm * sigma (physical offset)
        s_norm_g  = torch.tensor(pred[idx, 0],        dtype=torch.float64)
        sigma_g   = torch.tensor(sigma[idx],           dtype=torch.float64)
        s_g       = s_norm_g * sigma_g
        ti_star_g = torch.tensor(
            cross_params[idx, 0].astype(np.float64), dtype=torch.float64)
        tj_star_g = torch.tensor(
            cross_params[idx, 1].astype(np.float64), dtype=torch.float64)
        areas_net = cut_area_from_offset(
            s_g, ti_star_g, tj_star_g, ei, ej, inside_mask, h).numpy()
        aerr_net[idx] = np.abs(areas_net - true_areas[idx])

        # Chord baseline (exact crossing parameters, s=0)
        s_zero    = torch.zeros(len(idx), dtype=torch.float64)
        areas_base = cut_area_from_offset(
            s_zero, ti_star_g, tj_star_g, ei, ej, inside_mask, h).numpy()
        aerr_baseline[idx] = np.abs(areas_base - true_areas[idx])

    return {
        'aerr_net':      aerr_net,
        'aerr_baseline': aerr_baseline,
    }


# ---------------------------------------------------------------------------
# Main convergence study
# ---------------------------------------------------------------------------

def convergence_study(model_path: str  = 'best_model_multiscale.pt',
                      delta: float     = 1.0,
                      h_values: list   = None,
                      n_samples: int   = 5000,
                      hidden_dim: int  = 64,
                      train_range: tuple = (2.0, 32.0),
                      seed: int        = 42):
    """
    Run convergence study: fix delta, vary h.

    Parameters
    ----------
    model_path  : path to trained model weights
    delta       : fixed horizon radius
    h_values    : list of element sizes (decreasing)
    n_samples   : samples per level
    hidden_dim  : network hidden layer width
    train_range : (min, max) delta/h used during training, for OOD warning
    seed        : random seed
    """
    if h_values is None:
        h_values = [1/2, 1/4, 1/8, 1/16, 1/32]

    # --- Load model ---
    model = CutParamNet(input_dim=9, hidden_dim=hidden_dim).double()
    model.load_state_dict(torch.load(model_path,
                                     map_location='cpu',
                                     weights_only=True))
    print(f"Model loaded from {model_path}")
    print(f"delta = {delta},  n_samples = {n_samples} per level")
    print(f"Training delta/h range: [{train_range[0]}, {train_range[1]}]")
    print()

    print(f"  {'h':>8}  {'delta/h':>8}  {'OOD':>4}  "
          f"{'mean_Aerr_net':>14}  {'mean_Aerr_base':>14}  "
          f"{'rate_net':>10}  {'rate_base':>10}")
    print("  " + "-" * 78)

    mean_net_list  = []
    mean_base_list = []

    for h in h_values:
        ratio = delta / h
        ood   = ratio > train_range[1] or ratio < train_range[0]
        ood_str = "***" if ood else "   "

        # Generate fresh data at this h with fixed delta
        data = generate_dataset(
            n_samples        = n_samples,
            h                = h,
            delta_min_ratio  = ratio,
            delta_max_ratio  = ratio,
            seed             = seed,
            verbose          = False,
        )

        results = evaluate_level(data, model, h)

        mean_net  = results['aerr_net'].mean()
        mean_base = results['aerr_baseline'].mean()
        mean_net_list.append(mean_net)
        mean_base_list.append(mean_base)

        # Empirical rate from previous level
        if len(mean_net_list) >= 2:
            rate_net  = (np.log(mean_net_list[-1]  / mean_net_list[-2])  /
                         np.log(h_values[len(mean_net_list)-1] /
                                h_values[len(mean_net_list)-2]))
            rate_base = (np.log(mean_base_list[-1] / mean_base_list[-2]) /
                         np.log(h_values[len(mean_base_list)-1] /
                                h_values[len(mean_base_list)-2]))
            rate_net_str  = f"{rate_net:>10.2f}"
            rate_base_str = f"{rate_base:>10.2f}"
        else:
            rate_net_str  = f"{'--':>10}"
            rate_base_str = f"{'--':>10}"

        print(f"  {h:>8.5f}  {ratio:>8.1f}  {ood_str}  "
              f"{mean_net:>14.4e}  {mean_base:>14.4e}  "
              f"{rate_net_str}  {rate_base_str}")

    # Overall rates
    if len(mean_net_list) >= 2:
        overall_net  = (np.log(mean_net_list[-1]  / mean_net_list[0])  /
                        np.log(h_values[-1] / h_values[0]))
        overall_base = (np.log(mean_base_list[-1] / mean_base_list[0]) /
                        np.log(h_values[-1] / h_values[0]))
        print()
        print(f"  Overall rate  network  : h^{overall_net:.2f}")
        print(f"  Overall rate  baseline : h^{overall_base:.2f}")
        print()
        print(f"  *** = delta/h outside training range {train_range}")
        print(f"        network predictions may be unreliable there.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    convergence_study(
        model_path  = 'best_model_offset.pt',
        delta       = 1.0,
        h_values    = [1/2, 1/4, 1/8, 1/16, 1/32],
        n_samples   = 5000,
        hidden_dim  = 64,
        train_range = (2.0, 32.0),
        seed        = 42,
    )
