"""
convergence_study_tri.py
========================
Convergence study for the TRI3 cut-parameter network vs chord baseline.

Setup:
  - delta is FIXED
  - delta/h_ref varies: {2, 4, 8, 16, 32}
    where h_ref = sqrt(triangle area) is the characteristic element size
  - At each level, fresh TRI3 configurations are generated with
    delta/h_ref fixed to that level's ratio
  - Network and chord baseline are evaluated and compared

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
import torch
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dataset_generator_tri import generate_dataset_tri
from cut_area_tri import cut_area_from_offset_tri
from train_tri import CutParamNetTri


# ---------------------------------------------------------------------------
# Evaluate one refinement level
# ---------------------------------------------------------------------------

def evaluate_level_tri(data: dict,
                        model: torch.nn.Module,
                        delta: float) -> dict:
    """
    Compute A_err for network and chord baseline on one level.

    Parameters
    ----------
    data  : dict from generate_dataset_tri
    model : trained CutParamNetTri
    delta : ball radius

    Returns
    -------
    dict with 'aerr_net' and 'aerr_baseline', both (N,) arrays
    """
    N            = len(data['features'])
    features     = torch.tensor(data['features'],     dtype=torch.float64)
    true_areas   = data['area']
    edge_pairs   = data['edge_pair']
    cross_params = data['cross_params']
    sigmas       = data['sigma']
    nodes_all    = data['nodes']
    centers_all  = data['center']
    inside_all   = data['features'][:, 8:11] > 0

    # Network predictions
    model.eval()
    with torch.no_grad():
        pred = model(features).numpy()   # (N, 1)

    aerr_net      = np.zeros(N, dtype=np.float64)
    aerr_baseline = np.zeros(N, dtype=np.float64)

    # Group by topology for batched computation
    keys = [
        (int(edge_pairs[k, 0]), int(edge_pairs[k, 1]),
         bool(inside_all[k, 0]), bool(inside_all[k, 1]),
         bool(inside_all[k, 2]))
        for k in range(N)
    ]
    groups = {}
    for k, key in enumerate(keys):
        groups.setdefault(key, []).append(k)

    for key, indices in groups.items():
        ei, ej = key[0], key[1]
        inside = np.array(key[2:5], dtype=bool)
        idx_np = np.array(indices)

        # Network: s = s_norm * sigma
        s_norm_g  = torch.tensor(pred[idx_np, 0],        dtype=torch.float64)
        sigma_g   = torch.tensor(sigmas[idx_np],          dtype=torch.float64)
        s_g       = s_norm_g * sigma_g
        ti_star_g = torch.tensor(
            cross_params[idx_np, 0].astype(np.float64), dtype=torch.float64)
        tj_star_g = torch.tensor(
            cross_params[idx_np, 1].astype(np.float64), dtype=torch.float64)
        xc_g      = torch.tensor(
            centers_all[idx_np].astype(np.float64),     dtype=torch.float64)
        nodes_g   = torch.tensor(
            nodes_all[idx_np].astype(np.float64),        dtype=torch.float64)

        areas_net = cut_area_from_offset_tri(
            s_g, ti_star_g, tj_star_g, ei, ej, inside, nodes_g, xc_g
        ).numpy()
        aerr_net[idx_np] = np.abs(areas_net - true_areas[idx_np])

        # Baseline: s = 0 (chord)
        s_zero = torch.zeros(len(idx_np), dtype=torch.float64)
        areas_base = cut_area_from_offset_tri(
            s_zero, ti_star_g, tj_star_g, ei, ej, inside, nodes_g, xc_g
        ).numpy()
        aerr_baseline[idx_np] = np.abs(areas_base - true_areas[idx_np])

    return {
        'aerr_net':      aerr_net,
        'aerr_baseline': aerr_baseline,
    }


# ---------------------------------------------------------------------------
# Main convergence study
# ---------------------------------------------------------------------------

def convergence_study_tri(model_path: str   = 'best_model_tri.pt',
                           delta: float      = 1.0,
                           ratios: list      = None,
                           n_samples: int    = 3000,
                           hidden_dim: int   = 64,
                           train_range: tuple = (2.0, 32.0),
                           seed: int         = 99):
    """
    Run convergence study for TRI3: fix delta, vary delta/h_ref.

    Parameters
    ----------
    model_path  : path to trained model weights
    delta       : fixed horizon radius
    ratios      : list of delta/h_ref ratios to test
    n_samples   : samples per level
    hidden_dim  : network hidden layer width
    train_range : (min, max) delta/h_ref used during training
    seed        : random seed (different from training seed)
    """
    if ratios is None:
        ratios = [2, 4, 8, 16, 32]

    # Load model
    model = CutParamNetTri(input_dim=11, hidden_dim=hidden_dim).double()
    model.load_state_dict(torch.load(model_path,
                                     map_location='cpu',
                                     weights_only=True))
    print(f"Model loaded from {model_path}")
    print(f"delta = {delta},  n_samples = {n_samples} per level")
    print(f"Training delta/h_ref range: [{train_range[0]}, {train_range[1]}]")
    print()

    print(f"  {'ratio':>8}  {'h_ref':>8}  {'OOD':>4}  "
          f"{'mean_Aerr_net':>14}  {'mean_Aerr_base':>14}  "
          f"{'rate_net':>10}  {'rate_base':>10}")
    print("  " + "-" * 80)

    mean_net_list  = []
    mean_base_list = []
    h_ref_list     = []

    for ratio in ratios:
        h_ref = delta / ratio
        ood   = ratio > train_range[1] or ratio < train_range[0]
        ood_str = "***" if ood else "   "

        # Generate fresh data at this ratio
        data = generate_dataset_tri(
            n_samples       = n_samples,
            delta           = delta,
            h_ref_min_ratio = float(ratio),
            h_ref_max_ratio = float(ratio),
            seed            = seed,
            verbose         = False,
        )

        results = evaluate_level_tri(data, model, delta)

        mean_net  = results['aerr_net'].mean()
        mean_base = results['aerr_baseline'].mean()
        mean_net_list.append(mean_net)
        mean_base_list.append(mean_base)
        h_ref_list.append(h_ref)

        # Empirical rate from previous level
        if len(mean_net_list) >= 2:
            rate_net  = (np.log(mean_net_list[-1]  / mean_net_list[-2])  /
                         np.log(h_ref_list[-1] / h_ref_list[-2]))
            rate_base = (np.log(mean_base_list[-1] / mean_base_list[-2]) /
                         np.log(h_ref_list[-1] / h_ref_list[-2]))
            rate_net_str  = f"{rate_net:>10.2f}"
            rate_base_str = f"{rate_base:>10.2f}"
        else:
            rate_net_str  = f"{'--':>10}"
            rate_base_str = f"{'--':>10}"

        print(f"  {ratio:>8.1f}  {h_ref:>8.5f}  {ood_str}  "
              f"{mean_net:>14.4e}  {mean_base:>14.4e}  "
              f"{rate_net_str}  {rate_base_str}")

    # Overall rates
    if len(mean_net_list) >= 2:
        overall_net  = (np.log(mean_net_list[-1]  / mean_net_list[0])  /
                        np.log(h_ref_list[-1] / h_ref_list[0]))
        overall_base = (np.log(mean_base_list[-1] / mean_base_list[0]) /
                        np.log(h_ref_list[-1] / h_ref_list[0]))
        print()
        print(f"  Overall rate  network  : h^{overall_net:.2f}")
        print(f"  Overall rate  baseline : h^{overall_base:.2f}")
        print()
        print(f"  *** = delta/h_ref outside training range {train_range}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    convergence_study_tri(
        model_path   = 'best_model_tri.pt',
        delta        = 1.0,
        ratios       = [2, 4, 8, 16, 32],
        n_samples    = 3000,
        hidden_dim   = 64,
        train_range  = (2.0, 32.0),
        seed         = 99,
    )
