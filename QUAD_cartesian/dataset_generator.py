"""
dataset_generator.py
====================
Generates training data for the cut-parameter learning problem on
Cartesian QUAD4 meshes.

Each sample corresponds to one cut element configuration:
  - A QUAD4 element [x0,x1] x [y0,y1] on a Cartesian mesh
  - A ball B_delta(cx, cy) that crosses exactly 2 different edges

For each valid configuration we record:
  - Network inputs: local geometry (element size, ball center in local
    coords, delta)
  - Labels: true intersection area, crossed edge indices, crossing
    parameters t_i, t_j in [0,1]

Sign convention for edges (local numbering, CCW):
  Edge 0: bottom  (y=y0), from (x0,y0) to (x1,y0)  -> parameter t in x
  Edge 1: right   (x=x1), from (x1,y0) to (x1,y1)  -> parameter t in y
  Edge 2: top     (y=y1), from (x1,y1) to (x0,y1)  -> parameter t in x (reversed)
  Edge 3: left    (x=x0), from (x0,y1) to (x0,y0)  -> parameter t in y (reversed)

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
import os
import sys

# Make sure rect_disk_area is importable (same folder)
sys.path.insert(0, os.path.dirname(__file__))
from rect_disk_area import rect_disk_area


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def node_positions(x0: float, x1: float, y0: float, y1: float):
    """
    Returns the 4 nodes of the QUAD4 element in CCW order.
    Node indexing:
      0: (x0, y0)  bottom-left
      1: (x1, y0)  bottom-right
      2: (x1, y1)  top-right
      3: (x0, y1)  top-left
    """
    return np.array([
        [x0, y0],
        [x1, y0],
        [x1, y1],
        [x0, y1],
    ])


def classify_nodes(nodes: np.ndarray, cx: float, cy: float, delta: float) -> np.ndarray:
    """
    Returns boolean array of shape (4,): True if node is inside B_delta(cx,cy).
    """
    dx = nodes[:, 0] - cx
    dy = nodes[:, 1] - cy
    return dx * dx + dy * dy <= delta * delta


def is_diagonal_pair(inside: np.ndarray) -> bool:
    """
    Returns True if exactly 2 nodes are inside and they are diagonally
    opposite (nodes 0&2 or nodes 1&3). This is the only case we exclude.
    """
    n_inside = inside.sum()
    if n_inside != 2:
        return False
    idx = np.where(inside)[0]
    return set(idx) in ({0, 2}, {1, 3})


def edge_crossing_parameter(x0, x1, y0, y1, edge_idx, cx, cy, delta):
    """
    Find the parameter t in [0,1] where B_delta(cx,cy) crosses edge edge_idx.

    Edge parametrization:
      Edge 0: P(t) = (x0 + t*(x1-x0), y0),       t in [0,1]
      Edge 1: P(t) = (x1, y0 + t*(y1-y0)),        t in [0,1]
      Edge 2: P(t) = (x1 + t*(x0-x1), y1),        t in [0,1]  (x1->x0)
      Edge 3: P(t) = (x0, y1 + t*(y0-y1)),        t in [0,1]  (y1->y0)

    Solves |P(t) - center|^2 = delta^2 for t, returns the root in (0,1).
    If two roots exist in (0,1) (double intersection on one edge), returns None.
    If no root exists, returns None.
    """
    if edge_idx == 0:
        # y fixed at y0, x varies x0->x1
        px0, py0 = x0, y0
        dpx, dpy = x1 - x0, 0.0
    elif edge_idx == 1:
        # x fixed at x1, y varies y0->y1
        px0, py0 = x1, y0
        dpx, dpy = 0.0, y1 - y0
    elif edge_idx == 2:
        # y fixed at y1, x varies x1->x0
        px0, py0 = x1, y1
        dpx, dpy = x0 - x1, 0.0
    else:  # edge_idx == 3
        # x fixed at x0, y varies y1->y0
        px0, py0 = x0, y1
        dpx, dpy = 0.0, y0 - y1

    # |P0 + t*dP - center|^2 = delta^2
    ax = px0 - cx
    ay = py0 - cy
    qa = dpx * dpx + dpy * dpy
    qb = 2.0 * (ax * dpx + ay * dpy)
    qc = ax * ax + ay * ay - delta * delta

    if qa < 1e-30:
        return None

    disc = qb * qb - 4.0 * qa * qc
    if disc < 0.0:
        return None

    sqrt_disc = np.sqrt(max(disc, 0.0))
    roots = []
    for sign in (-1.0, 1.0):
        t = (-qb + sign * sqrt_disc) / (2.0 * qa)
        if 1e-9 < t < 1.0 - 1e-9:
            roots.append(t)

    if len(roots) == 1:
        return roots[0]
    else:
        # 0 or 2 roots in (0,1): not a simple crossing
        return None


def find_crossings(x0, x1, y0, y1, cx, cy, delta):
    """
    Returns list of (edge_idx, t) for all edges crossed by the circle.
    Only edges with exactly one crossing in (0,1) are included.
    """
    crossings = []
    for e in range(4):
        t = edge_crossing_parameter(x0, x1, y0, y1, e, cx, cy, delta)
        if t is not None:
            crossings.append((e, t))
    return crossings


# ---------------------------------------------------------------------------
# Chord area (numpy, no torch needed)
# ---------------------------------------------------------------------------

def chord_area_np(t0: float, t1: float,
                  e0: int, e1: int,
                  inside: np.ndarray,
                  h: float) -> float:
    """
    Compute the sub-polygon area for the chord defined by exact crossing
    parameters (t0, t1) on edges (e0, e1), using pure numpy.

    This is the same geometry as cut_area but without torch, for use
    during dataset generation.
    """
    nodes = np.array([[0,0],[h,0],[h,h],[0,h]], dtype=np.float64)

    def ep(t, e):
        if e == 0: return np.array([t*h, 0.0])
        elif e == 1: return np.array([h, t*h])
        elif e == 2: return np.array([(1-t)*h, h])
        else: return np.array([0.0, (1-t)*h])

    Pi = ep(t0, e0)
    Pj = ep(t1, e1)

    len_A = (e1 - e0) % 4
    len_B = (e0 - e1) % 4
    arc_A = [(e0+1+s)%4 for s in range(len_A)]
    arc_B = [(e1+1+s)%4 for s in range(len_B)]
    inside_idx = set(np.where(inside)[0])

    if inside_idx.issubset(set(arc_A)) and not inside_idx.issubset(set(arc_B)):
        arc_nodes = [nodes[k] for k in arc_A]
    else:
        arc_nodes = list(reversed([nodes[k] for k in arc_B]))

    verts = np.array([Pi] + arc_nodes + [Pj])
    x, y = verts[:,0], verts[:,1]
    return 0.5 * abs(np.sum(x * np.roll(y,-1) - np.roll(x,-1) * y))


# ---------------------------------------------------------------------------
# Feature vector construction
# ---------------------------------------------------------------------------

def make_feature_vector(x0, x1, y0, y1, cx, cy, delta,
                        inside, crossings):
    """
    Build the input feature vector for the network.

    We use LOCAL coordinates relative to the element corner (x0, y0),
    normalized by the element size h = x1-x0 (assuming hx=hy=h for now).

    Features (8 values):
      0: (cx - x0) / h      ball center x, in local coords, normalized
      1: (cy - y0) / h      ball center y, in local coords, normalized
      2: delta / h          normalized horizon
      3: hx / h             = 1.0 for uniform mesh (kept for generality)
      4: hy / h             = hy/hx
      5,6,7,8: node signs   (float: +1 inside, -1 outside)

    Total: 9 features.

    Note: translation invariance is achieved by expressing cx,cy relative
    to the element corner. Scale invariance is achieved by normalizing by h.
    """
    h = x1 - x0   # reference length (= hx for Cartesian)
    hx = x1 - x0
    hy = y1 - y0

    cx_loc = (cx - x0) / h
    cy_loc = (cy - y0) / h
    delta_norm = delta / h
    hx_norm = hx / h   # = 1.0 for uniform mesh
    hy_norm = hy / h

    node_signs = np.where(inside, 1.0, -1.0).astype(np.float32)

    features = np.array([
        cx_loc, cy_loc, delta_norm, hx_norm, hy_norm,
        node_signs[0], node_signs[1], node_signs[2], node_signs[3]
    ], dtype=np.float32)

    return features


# ---------------------------------------------------------------------------
# Main dataset generator
# ---------------------------------------------------------------------------

def generate_dataset(n_samples: int,
                     h: float = 1.0,
                     delta_min_ratio: float = 1.5,
                     delta_max_ratio: float = 10.0,
                     seed: int = 0,
                     verbose: bool = True) -> dict:
    """
    Generate n_samples valid cut-element configurations on a Cartesian
    QUAD4 mesh with element size h.

    Sampling strategy
    -----------------
    - Fix element as [0, h] x [0, h] (WLOG by translation invariance)
    - Sample delta ~ Uniform(delta_min_ratio * h, delta_max_ratio * h)
    - Sample ball center cx, cy in a window around the element such that
      the ball actually intersects the element boundary
    - Reject if:
        * fewer than 2 edges are crossed
        * more than 2 edges are crossed
        * the diagonal-2 node pattern occurs
        * double intersection on a single edge

    Parameters
    ----------
    n_samples       : number of valid samples to generate
    h               : element size
    delta_min_ratio : min delta/h ratio
    delta_max_ratio : max delta/h ratio
    seed            : random seed

    Returns
    -------
    dict with keys:
      'features'      : float32 array (n_samples, 9)
      'area'          : float32 array (n_samples,)   true intersection area
      'edge_pair'     : int array    (n_samples, 2)  crossed edge indices
      'cross_params'  : float32 array (n_samples, 2) crossing parameters t_i, t_j
      'delta'         : float32 array (n_samples,)   delta values
      'inside_count'  : int array    (n_samples,)    number of nodes inside
    """
    rng = np.random.default_rng(seed)

    # Pre-allocate output arrays
    features_list    = np.zeros((n_samples, 9),  dtype=np.float32)
    area_list        = np.zeros(n_samples,        dtype=np.float32)
    edge_pair_list   = np.zeros((n_samples, 2),   dtype=np.int32)
    cross_param_list = np.zeros((n_samples, 2),   dtype=np.float32)
    delta_list       = np.zeros(n_samples,        dtype=np.float32)
    inside_count_list= np.zeros(n_samples,        dtype=np.int32)
    chord_aerr_list  = np.zeros(n_samples,        dtype=np.float32)
    sigma_list       = np.zeros(n_samples,        dtype=np.float32)

    # Fix element at [0,h] x [0,h] (translation invariance)
    x0, x1 = 0.0, h
    y0, y1 = 0.0, h

    collected = 0
    attempts  = 0

    if verbose:
        print(f"Generating {n_samples} samples (h={h}, delta/h in [{delta_min_ratio}, {delta_max_ratio}])...")

    while collected < n_samples:
        attempts += 1

        # Sample delta
        delta = rng.uniform(delta_min_ratio * h, delta_max_ratio * h)

        # Sample ball center: allow center anywhere within [-delta, h+delta]^2
        # but we want the ball to actually cut the element boundary.
        # We sample in a generous window and rely on rejection.
        cx = rng.uniform(x0 - delta, x1 + delta)
        cy = rng.uniform(y0 - delta, y1 + delta)

        # Classify nodes
        nodes = node_positions(x0, x1, y0, y1)
        inside = classify_nodes(nodes, cx, cy, delta)
        n_inside = inside.sum()

        # Skip: all inside or all outside (not a cut element)
        if n_inside == 0 or n_inside == 4:
            continue

        # Skip: diagonal-2 case
        if is_diagonal_pair(inside):
            continue

        # Find edge crossings
        crossings = find_crossings(x0, x1, y0, y1, cx, cy, delta)

        # We require exactly 2 crossings on 2 different edges
        if len(crossings) != 2:
            continue

        e0, t0 = crossings[0]
        e1, t1 = crossings[1]

        # Compute true intersection area
        area = rect_disk_area(x0, x1, y0, y1, cx, cy, delta)

        # Compute chord area error
        chord_area = chord_area_np(t0, t1, e0, e1, inside, h)
        chord_aerr = abs(chord_area - area)

        # Compute sagitta sigma: max meaningful offset for parallel shift
        # sigma = delta - sqrt(delta^2 - ell^2/4)
        # where ell is the chord length
        def ep(t, e):
            if e == 0: return np.array([t*h, 0.0])
            elif e == 1: return np.array([h, t*h])
            elif e == 2: return np.array([(1-t)*h, h])
            else: return np.array([0.0, (1-t)*h])
        Pi_star = ep(t0, e0)
        Pj_star = ep(t1, e1)
        ell = np.linalg.norm(Pj_star - Pi_star)
        disc = delta**2 - ell**2 / 4.0
        if disc < 0.0:
            disc = 0.0
        sigma = delta - np.sqrt(disc)

        # Filter near-degenerate configurations (chord nearly zero length)
        if sigma < 1e-6:
            continue

        # Build feature vector
        feat = make_feature_vector(x0, x1, y0, y1, cx, cy, delta,
                                   inside, crossings)

        # Store
        features_list[collected]     = feat
        area_list[collected]         = area
        edge_pair_list[collected]    = [e0, e1]
        cross_param_list[collected]  = [t0, t1]
        delta_list[collected]        = delta
        inside_count_list[collected] = n_inside
        chord_aerr_list[collected]   = chord_aerr
        sigma_list[collected]        = sigma

        collected += 1

        if verbose and collected % 10000 == 0:
            efficiency = 100.0 * collected / attempts
            print(f"  {collected}/{n_samples}  (acceptance rate: {efficiency:.1f}%)")

    efficiency = 100.0 * collected / attempts
    if verbose:
        print(f"Done. {n_samples} samples in {attempts} attempts "
              f"(acceptance rate: {efficiency:.1f}%)")
        _print_stats(area_list, edge_pair_list, inside_count_list, delta_list, h)

    return {
        'features':     features_list,
        'area':         area_list,
        'edge_pair':    edge_pair_list,
        'cross_params': cross_param_list,
        'delta':        delta_list,
        'inside_count': inside_count_list,
        'chord_aerr':   chord_aerr_list,
        'sigma':        sigma_list,
    }


def _print_stats(area, edge_pair, inside_count, delta, h):
    print()
    print("Dataset statistics:")
    print(f"  Area   : min={area.min():.4f}  max={area.max():.4f}  "
          f"mean={area.mean():.4f}")
    print(f"  Delta/h: min={delta.min()/h:.2f}  max={delta.max()/h:.2f}")
    print()
    print("  Nodes inside distribution:")
    for k in [1, 2, 3]:
        count = (inside_count == k).sum()
        print(f"    {k} node(s) inside: {count}  ({100*count/len(inside_count):.1f}%)")
    print()
    print("  Edge pair distribution:")
    pairs = {}
    for row in edge_pair:
        key = tuple(row)
        pairs[key] = pairs.get(key, 0) + 1
    for key in sorted(pairs):
        print(f"    edges {key}: {pairs[key]}  ({100*pairs[key]/len(edge_pair):.1f}%)")


# ---------------------------------------------------------------------------
# Save / load
# ---------------------------------------------------------------------------

def save_dataset(data: dict, path: str):
    """Save dataset to a compressed .npz file."""
    np.savez_compressed(path, **data)
    size_mb = os.path.getsize(path + '.npz') / 1e6
    print(f"Saved to {path}.npz  ({size_mb:.1f} MB)")


def load_dataset(path: str) -> dict:
    """Load dataset from .npz file."""
    data = np.load(path if path.endswith('.npz') else path + '.npz')
    return {k: data[k] for k in data}


# ---------------------------------------------------------------------------
# Multi-scale dataset generator
# ---------------------------------------------------------------------------

def generate_multiscale_dataset(n_samples: int,
                                 h_values: list = None,
                                 delta_min_ratio: float = 1.5,
                                 delta_max_ratio: float = 32.0,
                                 seed: int = 0,
                                 verbose: bool = True) -> dict:
    """
    Generate a dataset spanning multiple element sizes h.

    For each h in h_values, n_samples // len(h_values) samples are
    generated. Areas are stored NORMALIZED by h^2 so the loss is
    scale-invariant:

        stored area = true_area / h^2   (dimensionless, in [0, 1])

    The feature vector is already normalized by h (see make_feature_vector),
    so the network always sees scale-invariant inputs. During training,
    cut_area_batch is called with h=1 (normalized coordinates).

    Parameters
    ----------
    n_samples       : total number of samples across all h levels
    h_values        : list of element sizes
                      default: [1/2, 1/4, 1/8, 1/16]
    delta_min_ratio : min delta/h ratio (same at all levels)
    delta_max_ratio : max delta/h ratio (same at all levels)
    seed            : base random seed (each level uses seed + i)

    Returns
    -------
    Same dict structure as generate_dataset, but:
      'area' field contains normalized area = true_area / h^2
    """
    if h_values is None:
        h_values = [1/2, 1/4, 1/8, 1/16]

    n_per_level = n_samples // len(h_values)
    remainder   = n_samples - n_per_level * len(h_values)

    all_data = []
    for i, h in enumerate(h_values):
        n = n_per_level + (remainder if i == 0 else 0)
        if verbose:
            print(f"  h={h:.5f} (delta/h in [{delta_min_ratio:.1f}, "
                  f"{delta_max_ratio:.1f}]): generating {n} samples ...")

        data = generate_dataset(
            n_samples       = n,
            h               = h,
            delta_min_ratio = delta_min_ratio,
            delta_max_ratio = delta_max_ratio,
            seed            = seed + i,
            verbose         = False,
        )

        # Normalize area by h^2 for scale-invariant loss
        data['area'] = data['area'] / (h * h)
        all_data.append(data)

    # Concatenate across levels
    combined = {
        key: np.concatenate([d[key] for d in all_data], axis=0)
        for key in all_data[0].keys()
    }

    if verbose:
        total       = len(combined['features'])
        d_over_h    = combined['features'][:, 2]
        print()
        print(f"  Total samples : {total}")
        print(f"  delta/h range : [{d_over_h.min():.2f}, {d_over_h.max():.2f}]")
        print(f"  Norm. area    : min={combined['area'].min():.4f}  "
              f"max={combined['area'].max():.4f}  "
              f"mean={combined['area'].mean():.4f}")

    return combined

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Generate samples at h=1 with delta/h sampled continuously in [2, 32].
    # This gives smooth interpolation across all refinement levels and
    # covers up to delta/h=32 (5 halvings from delta/h=2).
    # Since all features and areas are normalized by h (and h^2),
    # these samples are valid for any physical (delta, h) with the
    # same ratio.
    print("Generating dataset: h=1, delta/h uniform in [2, 32] ...")
    data = generate_dataset(
        n_samples       = 100_000,
        h               = 1.0,
        delta_min_ratio = 2.0,
        delta_max_ratio = 32.0,
        seed            = 0,
        verbose         = True,
    )
    save_dataset(data, "dataset_multiscale")
