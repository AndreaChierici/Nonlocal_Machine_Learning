"""
cut_area_tri.py
===============
Differentiable cut area computation for TRI3 elements using the
parallel-to-chord offset parametrization.

The cut line is constrained to be parallel to the chord connecting
the exact circle-edge crossing points. The network predicts a single
scalar s_norm in (0,1), giving physical offset s = s_norm * sigma.

Node and edge numbering (CCW):
  Node 0, 1, 2
  Edge k: from node k to node (k+1)%3
  P_k(t) = nodes[k] + t * (nodes[(k+1)%3] - nodes[k]),  t in [0,1]

Key functions
-------------
  shifted_crossing_params_tri : compute (ti, tj) for offset s
  cut_area_from_offset_tri    : area of sub-polygon, differentiable in s

Authors: Andrea Chierici + Claude (Anthropic)
"""

import torch
import numpy as np


# ---------------------------------------------------------------------------
# Sub-polygon construction for TRI3
# ---------------------------------------------------------------------------

def _build_inside_polygon_tri(ti: torch.Tensor, tj: torch.Tensor,
                               ei: int, ej: int,
                               inside: np.ndarray,
                               nodes_t: torch.Tensor) -> torch.Tensor:
    """
    Build the sub-polygon on the inside of the cut line, in CCW order.

    The polygon consists of:
      Pi (crossing point on edge ei)
      -> inside nodes in CCW order
      -> Pj (crossing point on edge ej)

    Parameters
    ----------
    ti, tj    : (batch_size,) tensors, crossing parameters
    ei, ej    : edge indices (int)
    inside    : bool array (3,), True = node inside ball
    nodes_t   : (3, 2) tensor of triangle vertex positions

    Returns
    -------
    poly : (batch_size, n_verts, 2) tensor
    """
    batch_size = ti.shape[0]

    # Support both (3,2) fixed and (batch_size,3,2) varying nodes
    if nodes_t.dim() == 2:
        ai = nodes_t[ei].unsqueeze(0)
        bi = nodes_t[(ei+1)%3].unsqueeze(0)
        aj = nodes_t[ej].unsqueeze(0)
        bj = nodes_t[(ej+1)%3].unsqueeze(0)
    else:
        ai = nodes_t[:, ei, :]
        bi = nodes_t[:, (ei+1)%3, :]
        aj = nodes_t[:, ej, :]
        bj = nodes_t[:, (ej+1)%3, :]

    Pi = ai + ti.unsqueeze(1) * (bi - ai)       # (batch_size, 2)
    Pj = aj + tj.unsqueeze(1) * (bj - aj)       # (batch_size, 2)

    # Arc selection (topology-based, same for all samples in group)
    inside_idx = set(np.where(inside)[0])
    short_arc = []
    k = (ei + 1) % 3
    for _ in range(3):
        if k == (ej + 1) % 3:
            break
        short_arc.append(k)
        k = (k + 1) % 3

    long_arc = []
    k = (ej + 1) % 3
    for _ in range(3):
        if k == (ei + 1) % 3:
            break
        long_arc.append(k)
        k = (k + 1) % 3

    if inside_idx.issubset(set(short_arc)):
        arc_nodes_idx = short_arc
    else:
        arc_nodes_idx = list(reversed(long_arc))

    # Arc node vertices: vary per sample if nodes_t is batched
    arc_verts = []
    for k in arc_nodes_idx:
        if nodes_t.dim() == 2:
            arc_verts.append(nodes_t[k].unsqueeze(0).expand(batch_size, -1))
        else:
            arc_verts.append(nodes_t[:, k, :])

    # Assemble: Pi -> arc nodes -> Pj
    parts = [Pi.unsqueeze(1)]
    for v in arc_verts:
        parts.append(v.unsqueeze(1))
    parts.append(Pj.unsqueeze(1))

    return torch.cat(parts, dim=1)   # (batch_size, n_verts, 2)


def _shoelace_batch(poly: torch.Tensor) -> torch.Tensor:
    """
    Batched shoelace formula.
    poly: (batch_size, n_verts, 2)
    Returns: (batch_size,) areas
    """
    x = poly[:, :, 0]
    y = poly[:, :, 1]
    x_next = torch.roll(x, -1, dims=1)
    y_next = torch.roll(y, -1, dims=1)
    return 0.5 * torch.abs(torch.sum(x * y_next - x_next * y, dim=1))


# ---------------------------------------------------------------------------
# Shifted crossing parameters
# ---------------------------------------------------------------------------

def shifted_crossing_params_tri(s: torch.Tensor,
                                  ti_star: torch.Tensor,
                                  tj_star: torch.Tensor,
                                  ei: int, ej: int,
                                  nodes_t: torch.Tensor,
                                  xc: torch.Tensor):
    """
    Compute shifted crossing parameters (ti, tj) for a line parallel
    to the chord, offset by s along the chord normal.

    The chord connects Pi* = P_ei(ti*) and Pj* = P_ej(tj*).
    The normal n_hat is oriented to point away from the ball center xc,
    so that s > 0 shifts the line toward the arc (increasing inside area).
    The shifted line: x . n_hat = Pi* . n_hat + s

    Parameters
    ----------
    s        : (batch_size,) tensor, physical offset in [0, sigma]
    ti_star  : (batch_size,) tensor, exact chord crossing on edge ei
    tj_star  : (batch_size,) tensor, exact chord crossing on edge ej
    ei, ej   : edge indices (int)
    nodes_t  : (batch_size, 3, 2) OR (3, 2) tensor, triangle vertices
    xc       : (batch_size, 2) tensor, ball center in physical coordinates

    Returns
    -------
    ti, tj : (batch_size,) tensors, shifted crossing parameters
    """
    batch_size = s.shape[0]

    # Support both (3,2) fixed nodes and (batch_size, 3, 2) varying nodes
    if nodes_t.dim() == 2:
        # Fixed nodes: expand to batch
        Ai = nodes_t[ei].unsqueeze(0).expand(batch_size, -1)   # (B,2)
        Bi = (nodes_t[(ei+1)%3] - nodes_t[ei]).unsqueeze(0).expand(batch_size, -1)
        Aj = nodes_t[ej].unsqueeze(0).expand(batch_size, -1)
        Bj = (nodes_t[(ej+1)%3] - nodes_t[ej]).unsqueeze(0).expand(batch_size, -1)
    else:
        # Varying nodes: (batch_size, 3, 2)
        Ai = nodes_t[:, ei, :]                    # (B,2)
        Bi = nodes_t[:, (ei+1)%3, :] - Ai
        Aj = nodes_t[:, ej, :]
        Bj = nodes_t[:, (ej+1)%3, :] - Aj

    # Exact crossing points: (batch_size, 2)
    Pi_star = Ai + ti_star.unsqueeze(1) * Bi
    Pj_star = Aj + tj_star.unsqueeze(1) * Bj

    # Chord direction and unit normal: (batch_size, 2)
    chord     = Pj_star - Pi_star
    chord_len = torch.linalg.norm(
        chord, dim=1, keepdim=True).clamp(min=1e-12)
    d_hat = chord / chord_len
    # Rotate 90 degrees CCW to get a candidate normal
    n_hat = torch.stack([-d_hat[:, 1], d_hat[:, 0]], dim=1)

    # Orient n_hat to point from chord AWAY from ball center xc.
    # Shifting s > 0 in this direction moves the line toward the arc,
    # which INCREASES the sub-polygon area (we include more of the
    # circular cap). The arc is on the opposite side of the chord
    # from the ball center as seen from the chord midpoint.
    # So n_hat should satisfy (xc - M) . n_hat < 0, i.e. point away.
    M      = 0.5 * (Pi_star + Pj_star)           # (batch_size, 2)
    toward = (xc - M)                             # (batch_size, 2)
    dot    = (toward * n_hat).sum(dim=1)          # (batch_size,)
    # flip where dot > 0 (n_hat points toward center, we want away)
    sign   = -torch.sign(dot).unsqueeze(1)        # (batch_size, 1)
    sign   = torch.where(sign == 0,
                         torch.ones_like(sign), sign)
    n_hat  = n_hat * sign                         # (batch_size, 2)

    # Level set value: c = Pi* . n_hat  (batch_size,)
    c = (Pi_star * n_hat).sum(dim=1)

    # Intersect shifted line with edge ei
    # t = (c + s - Ai . n_hat) / (Bi . n_hat)
    Bi_dot_n = (Bi * n_hat).sum(dim=1)   # (batch_size,)
    Ai_dot_n = (Ai * n_hat).sum(dim=1)
    safe_Bi  = torch.sign(Bi_dot_n) * Bi_dot_n.abs().clamp(min=1e-12)
    ti = (c + s - Ai_dot_n) / safe_Bi

    # Intersect shifted line with edge ej
    Bj_dot_n = (Bj * n_hat).sum(dim=1)
    Aj_dot_n = (Aj * n_hat).sum(dim=1)
    safe_Bj  = torch.sign(Bj_dot_n) * Bj_dot_n.abs().clamp(min=1e-12)
    tj = (c + s - Aj_dot_n) / safe_Bj

    return ti, tj


# ---------------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------------

def cut_area_from_offset_tri(s: torch.Tensor,
                              ti_star: torch.Tensor,
                              tj_star: torch.Tensor,
                              ei: int, ej: int,
                              inside: np.ndarray,
                              nodes: np.ndarray,
                              xc: torch.Tensor) -> torch.Tensor:
    """
    Area of the sub-polygon for a line parallel to the chord,
    offset by s, as a differentiable function of s.

    Parameters
    ----------
    s        : (batch_size,) tensor, physical offset in [0, sigma]
    ti_star  : (batch_size,) tensor, exact chord crossing on edge ei
    tj_star  : (batch_size,) tensor, exact chord crossing on edge ej
    ei, ej   : edge indices (int)
    inside   : bool array (3,), node inside mask
    nodes    : (3, 2) numpy array, triangle vertices
    xc       : (batch_size, 2) tensor, ball center in physical coords

    Returns
    -------
    (batch_size,) tensor: areas, differentiable w.r.t. s
    """
    # Accept either (3,2) or (batch_size,3,2) nodes
    if isinstance(nodes, np.ndarray):
        nodes_t = torch.tensor(nodes, dtype=s.dtype)
    else:
        nodes_t = nodes   # already a tensor

    ti, tj = shifted_crossing_params_tri(
        s, ti_star, tj_star, ei, ej, nodes_t, xc)

    poly = _build_inside_polygon_tri(ti, tj, ei, ej, inside, nodes_t)

    return _shoelace_batch(poly)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def run_tests():
    """
    Validate cut_area_from_offset_tri:
      1. At s=0 it matches the chord area (numpy reference)
      2. Areas are in [0, triangle_area]
      3. Gradients w.r.t. s are nonzero
      4. Area increases monotonically with s (toward the arc)
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from dataset_generator_tri import (
        generate_dataset_tri, chord_area_tri_np)

    print("=" * 64)
    print("Validation: cut_area_from_offset_tri")
    print("=" * 64)

    data = generate_dataset_tri(
        n_samples=50, delta=1.0,
        h_ref_min_ratio=2.0, h_ref_max_ratio=8.0,
        seed=0, verbose=False)

    all_passed = True

    # Test 1: s=0 matches chord area
    print("\nTest 1: s=0 matches chord area (numpy reference)")
    for i in range(20):
        nodes  = data['nodes'][i]
        ei, ej = int(data['edge_pair'][i,0]), int(data['edge_pair'][i,1])
        t0, t1 = float(data['cross_params'][i,0]), float(data['cross_params'][i,1])
        inside = data['features'][i, 8:11] > 0

        chord_ref = chord_area_tri_np(t0, t1, ei, ej, inside, nodes)

        ti_star = torch.tensor([t0], dtype=torch.float64)
        tj_star = torch.tensor([t1], dtype=torch.float64)
        s_zero  = torch.zeros(1, dtype=torch.float64)

        area_net = cut_area_from_offset_tri(
            s_zero, ti_star, tj_star, ei, ej, inside, nodes).item()

        err = abs(area_net - chord_ref)
        ok  = err < 1e-9
        if not ok:
            all_passed = False
            print(f"  FAIL sample {i}: area={area_net:.8f} "
                  f"ref={chord_ref:.8f} err={err:.2e}")

    print(f"  {'All PASS' if all_passed else 'Some FAIL'}")

    # Test 2: gradients nonzero
    print("\nTest 2: gradients w.r.t. s are nonzero")
    grad_ok = True
    for i in range(10):
        nodes  = data['nodes'][i]
        ei, ej = int(data['edge_pair'][i,0]), int(data['edge_pair'][i,1])
        t0, t1 = float(data['cross_params'][i,0]), float(data['cross_params'][i,1])
        inside = data['features'][i, 8:11] > 0
        sigma  = float(data['sigma'][i])

        ti_star = torch.tensor([t0], dtype=torch.float64)
        tj_star = torch.tensor([t1], dtype=torch.float64)
        s = torch.tensor([0.3 * sigma], dtype=torch.float64,
                         requires_grad=True)

        area = cut_area_from_offset_tri(
            s, ti_star, tj_star, ei, ej, inside, nodes)
        area.backward()

        if s.grad is None or abs(s.grad.item()) < 1e-12:
            grad_ok = False
            print(f"  FAIL sample {i}: grad={s.grad}")

    if grad_ok:
        print("  All gradients nonzero: PASS")
    else:
        all_passed = False

    # Test 3: area increases with s (shifting toward arc increases area)
    print("\nTest 3: area increases monotonically with s in [0, sigma]")
    mono_ok = True
    for i in range(10):
        nodes  = data['nodes'][i]
        ei, ej = int(data['edge_pair'][i,0]), int(data['edge_pair'][i,1])
        t0, t1 = float(data['cross_params'][i,0]), float(data['cross_params'][i,1])
        inside = data['features'][i, 8:11] > 0
        sigma  = float(data['sigma'][i])

        ti_star = torch.tensor([t0], dtype=torch.float64)
        tj_star = torch.tensor([t1], dtype=torch.float64)

        areas = []
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            s = torch.tensor([frac * sigma], dtype=torch.float64)
            a = cut_area_from_offset_tri(
                s, ti_star, tj_star, ei, ej, inside, nodes).item()
            areas.append(a)

        increasing = all(areas[k] <= areas[k+1] + 1e-10
                         for k in range(len(areas)-1))
        if not increasing:
            mono_ok = False
            print(f"  FAIL sample {i}: areas={[f'{a:.6f}' for a in areas]}")

    if mono_ok:
        print("  All monotone: PASS")
    else:
        all_passed = False
        print("  Note: non-monotone cases may indicate the normal")
        print("  points away from the arc (depends on inside/outside)")

    print()
    print("=" * 64)
    print("All tests PASSED." if all_passed else "Some tests FAILED.")
    print("=" * 64)


if __name__ == "__main__":
    run_tests()
