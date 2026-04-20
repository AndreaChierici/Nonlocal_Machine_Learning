"""
cut_area.py
===========
Differentiable computation of the sub-element area defined by a cut line.

Given:
  - A QUAD4 element [0,h] x [0,h] in local coordinates
  - Two edge indices (ei, ej) and crossing parameters (ti, tj) in (0,1)
  - The node sign pattern (which nodes are inside the ball)

The cut line connects point Pi on edge ei to point Pj on edge ej,
dividing the element into two polygons. We compute the area of the
sub-polygon on the "inside" side (the side containing the nodes
that are inside the ball).

Key insight
-----------
The inside[] mask selects WHICH arc of the element boundary is on the
inside side. ALL nodes on that arc are included in the polygon, regardless
of their individual ball membership — the sub-element polygon is a geometric
region defined by the cut LINE, not by the ball boundary.

The area is computed via the shoelace formula, which is linear in the
vertex coordinates and therefore differentiable w.r.t. (ti, tj).
PyTorch autograd handles the gradient automatically.

Edge parametrization (CCW, consistent with dataset_generator.py):
  Edge 0: bottom  (y=0),  P(t) = (t*h,     0  )   t: 0->1  (left  to right)
  Edge 1: right   (x=h),  P(t) = (h,     t*h  )   t: 0->1  (bottom to top)
  Edge 2: top     (y=h),  P(t) = ((1-t)*h,  h )   t: 0->1  (right to left)
  Edge 3: left    (x=0),  P(t) = (0,  (1-t)*h )   t: 0->1  (top  to bottom)

Node numbering (CCW):
  Node 0: (0, 0)  bottom-left
  Node 1: (h, 0)  bottom-right
  Node 2: (h, h)  top-right
  Node 3: (0, h)  top-left

Authors: Andrea Chierici + Claude (Anthropic)
"""

import torch
import numpy as np


# ---------------------------------------------------------------------------
# Edge point computation (differentiable)
# ---------------------------------------------------------------------------

def edge_point(t: torch.Tensor, edge_idx: int, h: float) -> torch.Tensor:
    """
    Returns the 2D point on edge edge_idx at parameter t.

    Parameters
    ----------
    t        : scalar tensor in (0,1), differentiable
    edge_idx : 0,1,2,3
    h        : element size

    Returns
    -------
    tensor of shape (2,)
    """
    zero = torch.zeros_like(t)
    H    = torch.full_like(t, h)

    if edge_idx == 0:   # bottom: (t*h, 0)
        return torch.stack([t * h,       zero])
    elif edge_idx == 1: # right:  (h, t*h)
        return torch.stack([H,           t * h])
    elif edge_idx == 2: # top:    ((1-t)*h, h)
        return torch.stack([(1.0 - t) * h, H])
    else:               # left:   (0, (1-t)*h)
        return torch.stack([zero,        (1.0 - t) * h])


# ---------------------------------------------------------------------------
# Node coordinates
# ---------------------------------------------------------------------------

def node_coords(h: float) -> np.ndarray:
    """Returns (4,2) array of node positions for [0,h]x[0,h]."""
    return np.array([
        [0.0, 0.0],   # node 0: bottom-left
        [h,   0.0],   # node 1: bottom-right
        [h,   h  ],   # node 2: top-right
        [0.0, h  ],   # node 3: top-left
    ], dtype=np.float32)


# ---------------------------------------------------------------------------
# Sub-polygon construction
# ---------------------------------------------------------------------------

def build_inside_polygon(ti: torch.Tensor, tj: torch.Tensor,
                         ei: int, ej: int,
                         inside: np.ndarray,
                         h: float) -> torch.Tensor:
    """
    Build the vertices of the sub-polygon on the inside of the cut,
    in CCW order, as a differentiable torch tensor.

    The element boundary is divided into two arcs by the cut line:
      Arc A: nodes (ei+1)%4 ... ej   in CCW order
      Arc B: nodes (ej+1)%4 ... ei   in CCW order (the complementary arc)

    The inside[] mask identifies which arc contains the inside nodes.
    ALL nodes on that arc are included in the polygon (not filtered by
    inside[]) because the polygon is defined by the cut line geometry.

    The polygon is assembled as:
      Pi -> [arc nodes in CCW order] -> Pj

    Parameters
    ----------
    ti, tj  : crossing parameters (scalar tensors, differentiable)
    ei, ej  : edge indices (int), ei != ej
    inside  : bool array (4,), True if node is inside the ball
    h       : element size

    Returns
    -------
    tensor of shape (n_verts, 2), n_verts in {3, 4, 5}
    """
    nodes = node_coords(h)

    Pi = edge_point(ti, ei, h)   # shape (2,)
    Pj = edge_point(tj, ej, h)   # shape (2,)

    # Build index lists for both arcs
    len_A  = (ej - ei) % 4
    len_B  = (ei - ej) % 4
    arc_A  = [(ei + 1 + s) % 4 for s in range(len_A)]
    arc_B  = [(ej + 1 + s) % 4 for s in range(len_B)]

    inside_idx = set(np.where(inside)[0])

    # Select the arc whose nodes are all on the inside.
    # Since we have exactly 2 crossings, the inside nodes are entirely
    # on one arc. We pick Arc A if all inside nodes are there; else Arc B.
    if inside_idx.issubset(set(arc_A)) and not inside_idx.issubset(set(arc_B)):
        # Arc A: Pi -> arc_A nodes -> Pj  (already CCW)
        arc_nodes = [torch.tensor(nodes[k], dtype=ti.dtype) for k in arc_A]
        verts = [Pi] + arc_nodes + [Pj]
    else:
        # Arc B: walk from Pj toward Pi CCW, then reverse to get Pi->...->Pj
        arc_nodes = [torch.tensor(nodes[k], dtype=ti.dtype) for k in arc_B]
        arc_nodes.reverse()
        verts = [Pi] + arc_nodes + [Pj]

    return torch.stack(verts, dim=0)   # (n_verts, 2)


# ---------------------------------------------------------------------------
# Shoelace formula (differentiable)
# ---------------------------------------------------------------------------

def shoelace_area(poly: torch.Tensor) -> torch.Tensor:
    """
    Area of a polygon via the shoelace formula.
    poly : tensor of shape (n, 2), vertices in CCW order.
    Returns a positive scalar tensor.
    """
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = torch.roll(x, -1)
    y_next = torch.roll(y, -1)
    return 0.5 * torch.abs(torch.sum(x * y_next - x_next * y))


# ---------------------------------------------------------------------------
# Main interface
# ---------------------------------------------------------------------------

def cut_area(ti: torch.Tensor, tj: torch.Tensor,
             ei: int, ej: int,
             inside: np.ndarray,
             h: float) -> torch.Tensor:
    """
    Area of the sub-element polygon on the inside of the cut line,
    as a differentiable function of (ti, tj).

    Parameters
    ----------
    ti, tj  : crossing parameters in (0,1), scalar tensors requiring grad
    ei, ej  : crossed edge indices (int)
    inside  : bool array (4,), True = node inside the ball
    h       : element size

    Returns
    -------
    scalar tensor in [0, h^2], differentiable w.r.t. ti, tj
    """
    poly = build_inside_polygon(ti, tj, ei, ej, inside, h)
    return shoelace_area(poly)


# ---------------------------------------------------------------------------
# Batched cut_area for a fixed topology
# ---------------------------------------------------------------------------

def cut_area_batch(ti: torch.Tensor, tj: torch.Tensor,
                   ei: int, ej: int,
                   inside: np.ndarray,
                   h: float) -> torch.Tensor:
    """
    Batched version of cut_area for a FIXED topology (ei, ej, inside).

    All samples in the batch share the same edge pair and inside pattern,
    so the polygon has the same structure for all of them. We build a
    (batch_size, n_verts, 2) tensor and apply the shoelace formula
    in one vectorized operation.

    Parameters
    ----------
    ti, tj  : 1D tensors of shape (batch_size,), crossing parameters
    ei, ej  : edge indices (int), same for all samples in batch
    inside  : bool array (4,), same for all samples in batch
    h       : element size

    Returns
    -------
    tensor of shape (batch_size,): per-sample areas, differentiable
    """
    batch_size = ti.shape[0]
    nodes = node_coords(h)  # (4,2) numpy

    # Build index lists for both arcs (same logic as build_inside_polygon)
    len_A  = (ej - ei) % 4
    len_B  = (ei - ej) % 4
    arc_A  = [(ei + 1 + s) % 4 for s in range(len_A)]
    arc_B  = [(ej + 1 + s) % 4 for s in range(len_B)]
    inside_idx = set(np.where(inside)[0])

    if inside_idx.issubset(set(arc_A)) and not inside_idx.issubset(set(arc_B)):
        arc_node_idx = arc_A
    else:
        arc_node_idx = list(reversed(arc_B))

    # Fixed node vertices: shape (n_interior, 2), constant across batch
    fixed_nodes = torch.tensor(
        np.array([nodes[k] for k in arc_node_idx], dtype=np.float64),
        dtype=ti.dtype
    )  # (n_interior, 2)

    # Pi: shape (batch_size, 2) -- depends on ti
    zero_i = torch.zeros_like(ti)
    H      = torch.full_like(ti, h)
    if ei == 0:
        Pi = torch.stack([ti * h,        zero_i], dim=1)
    elif ei == 1:
        Pi = torch.stack([H,             ti * h], dim=1)
    elif ei == 2:
        Pi = torch.stack([(1.0 - ti)*h,  H     ], dim=1)
    else:
        Pi = torch.stack([zero_i,        (1.0 - ti)*h], dim=1)

    # Pj: shape (batch_size, 2) -- depends on tj
    zero_j = torch.zeros_like(tj)
    if ej == 0:
        Pj = torch.stack([tj * h,        zero_j], dim=1)
    elif ej == 1:
        Pj = torch.stack([H,             tj * h], dim=1)
    elif ej == 2:
        Pj = torch.stack([(1.0 - tj)*h,  H     ], dim=1)
    else:
        Pj = torch.stack([zero_j,        (1.0 - tj)*h], dim=1)

    # Expand fixed nodes to (batch_size, n_interior, 2)
    n_interior = fixed_nodes.shape[0]
    fixed_exp  = fixed_nodes.unsqueeze(0).expand(batch_size, -1, -1)

    # Assemble full polygon: (batch_size, n_verts, 2)
    # n_verts = 1 (Pi) + n_interior + 1 (Pj)
    poly = torch.cat([
        Pi.unsqueeze(1),    # (batch_size, 1, 2)
        fixed_exp,          # (batch_size, n_interior, 2)
        Pj.unsqueeze(1),    # (batch_size, 1, 2)
    ], dim=1)  # (batch_size, n_verts, 2)

    # Batched shoelace formula
    x = poly[:, :, 0]   # (batch_size, n_verts)
    y = poly[:, :, 1]
    x_next = torch.roll(x, -1, dims=1)
    y_next = torch.roll(y, -1, dims=1)
    areas  = 0.5 * torch.abs(torch.sum(x * y_next - x_next * y, dim=1))

    return areas   # (batch_size,)


# ---------------------------------------------------------------------------
# Offset-based cut area (parallel-to-chord parametrization)
# ---------------------------------------------------------------------------

def shifted_crossing_params(s: torch.Tensor,
                             ti_star: torch.Tensor,
                             tj_star: torch.Tensor,
                             ei: int, ej: int,
                             h: float):
    """
    Compute shifted crossing parameters (ti, tj) for a line parallel to
    the chord but offset by s along the chord normal.

    The chord connects Pi* = P_ei(ti*) and Pj* = P_ej(tj*).
    The shifted line satisfies:  x . n_hat = Pi* . n_hat + s
    where n_hat is the unit normal to the chord.

    We intersect the shifted line with edges ei and ej to get new
    crossing parameters ti, tj. Since the intersection is linear in t,
    this is differentiable w.r.t. s.

    Parameters
    ----------
    s        : (batch_size,) tensor, offset along chord normal
    ti_star  : (batch_size,) tensor, exact chord crossing on edge ei
    tj_star  : (batch_size,) tensor, exact chord crossing on edge ej
    ei, ej   : edge indices (int)
    h        : element size

    Returns
    -------
    ti, tj : (batch_size,) tensors, shifted crossing parameters
    """
    # Edge start points A and direction vectors B (physical coords, h=1 here)
    # Edge k: P(t) = A_k + t * B_k
    edge_A = torch.tensor([
        [0.0, 0.0],   # edge 0: bottom
        [h,   0.0],   # edge 1: right
        [h,   h  ],   # edge 2: top
        [0.0, h  ],   # edge 3: left
    ], dtype=s.dtype)
    edge_B = torch.tensor([
        [ h,   0.0],  # edge 0: left->right
        [ 0.0, h  ],  # edge 1: bottom->top
        [-h,   0.0],  # edge 2: right->left
        [ 0.0,-h  ],  # edge 3: top->bottom
    ], dtype=s.dtype)

    # Chord crossing points Pi*, Pj*: (batch_size, 2)
    Ai = edge_A[ei]   # (2,)
    Bi = edge_B[ei]   # (2,)
    Aj = edge_A[ej]
    Bj = edge_B[ej]

    Pi_star = Ai.unsqueeze(0) + ti_star.unsqueeze(1) * Bi.unsqueeze(0)
    Pj_star = Aj.unsqueeze(0) + tj_star.unsqueeze(1) * Bj.unsqueeze(0)

    # Chord direction and normal: (batch_size, 2)
    chord = Pj_star - Pi_star                          # (batch_size, 2)
    chord_len = torch.linalg.norm(chord, dim=1, keepdim=True).clamp(min=1e-12)
    d_hat = chord / chord_len                          # unit chord direction
    # Normal: rotate d_hat by 90 degrees CCW
    n_hat = torch.stack([-d_hat[:,1], d_hat[:,0]], dim=1)  # (batch_size, 2)

    # Level set value for the chord line: c = Pi* . n_hat
    c = (Pi_star * n_hat).sum(dim=1)                   # (batch_size,)

    # Shifted line: x . n_hat = c + s
    # Intersect with edge ei: (Ai + t*Bi) . n_hat = c + s
    # => t = (c + s - Ai . n_hat) / (Bi . n_hat)
    # Use sign-preserving safe division: clamp |denominator| away from 0
    # but keep the sign, to avoid flipping the direction for negative B.n
    Bi_dot_n = (Bi.unsqueeze(0) * n_hat).sum(dim=1)   # (batch_size,)
    Ai_dot_n = (Ai.unsqueeze(0) * n_hat).sum(dim=1)
    safe_Bi  = torch.sign(Bi_dot_n) * Bi_dot_n.abs().clamp(min=1e-12)
    ti = (c + s - Ai_dot_n) / safe_Bi

    # Intersect with edge ej similarly
    Bj_dot_n = (Bj.unsqueeze(0) * n_hat).sum(dim=1)
    Aj_dot_n = (Aj.unsqueeze(0) * n_hat).sum(dim=1)
    safe_Bj  = torch.sign(Bj_dot_n) * Bj_dot_n.abs().clamp(min=1e-12)
    tj = (c + s - Aj_dot_n) / safe_Bj

    return ti, tj


def cut_area_from_offset(s: torch.Tensor,
                          ti_star: torch.Tensor,
                          tj_star: torch.Tensor,
                          ei: int, ej: int,
                          inside: np.ndarray,
                          h: float) -> torch.Tensor:
    """
    Compute sub-polygon area for a line parallel to the chord,
    offset by s along the chord normal.

    Parameters
    ----------
    s        : (batch_size,) tensor, offset in physical units
    ti_star  : (batch_size,) tensor, exact chord crossing on edge ei
    tj_star  : (batch_size,) tensor, exact chord crossing on edge ej
    ei, ej   : edge indices (int)
    inside   : bool array (4,), node inside mask
    h        : element size

    Returns
    -------
    (batch_size,) tensor: sub-polygon areas, differentiable w.r.t. s
    """
    ti, tj = shifted_crossing_params(s, ti_star, tj_star, ei, ej, h)
    return cut_area_batch(ti, tj, ei, ej, inside, h)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _t(val: float) -> torch.Tensor:
    return torch.tensor(val, dtype=torch.float64, requires_grad=True)


def run_tests():
    print("=" * 68)
    print("Validation: cut_area geometry and gradients")
    print("=" * 68)

    h = 1.0
    all_passed = True

    # All valid topological cases (1-node, 2-node, 3-node) x all edge pairs
    cases = [
        # --- 1 node inside ---
        (np.array([False,True, False,False]), 0, 1, 0.6, 0.4, "1-node: node1, edges(0,1)", 0.08),
        (np.array([False,False,True, False]), 1, 2, 0.5, 0.4, "1-node: node2, edges(1,2)", 0.10),
        (np.array([False,False,False,True ]), 2, 3, 0.6, 0.5, "1-node: node3, edges(2,3)", 0.10),
        (np.array([True, False,False,False]), 3, 0, 0.3, 0.4, "1-node: node0, edges(3,0)", 0.14),
        # --- 2 adjacent nodes inside ---
        (np.array([False,True, True, False]), 0, 2, 0.5, 0.5, "2-node: nodes1,2, edges(0,2)", 0.50),
        (np.array([False,False,True, True ]), 1, 3, 0.5, 0.5, "2-node: nodes2,3, edges(1,3)", 0.50),
        (np.array([True, True, False,False]), 3, 1, 0.6, 0.7, "2-node: nodes0,1, edges(3,1)", 0.55),
        (np.array([True, False,False,True ]), 2, 0, 0.5, 0.5, "2-node: nodes0,3, edges(2,0)", 0.50),
        # --- 3 nodes inside ---
        (np.array([True, True, True, False]), 2, 3, 0.4, 0.3, "3-node: nodes0,1,2, edges(2,3)", 1-0.5*0.6*0.3),
        (np.array([False,False,True, True ]), 0, 3, 0.4, 0.3, "3-node: nodes2,3,  edges(0,3)", 1-0.5*0.4*0.7),
        (np.array([True, True, False,True ]), 1, 2, 0.4, 0.6, "3-node: nodes0,1,3, edges(1,2)", 1-0.5*0.6*0.6),
        (np.array([True, False,True, True ]), 0, 1, 0.3, 0.5, "3-node: nodes0,2,3, edges(0,1)", 1-0.5*0.7*0.5),
    ]

    for (inside, ei, ej, ti_v, tj_v, desc, expected) in cases:
        ti = _t(ti_v)
        tj = _t(tj_v)

        area = cut_area(ti, tj, ei, ej, inside, h)
        area.backward()

        a   = area.item()
        g_i = ti.grad.item()
        g_j = tj.grad.item()

        err       = abs(a - expected)
        has_grad  = (abs(g_i) > 0 or abs(g_j) > 0)
        ok = "PASS" if (err < 1e-9 and has_grad) else "FAIL"
        if ok == "FAIL": all_passed = False

        print(f"  [{ok}]  {desc}")
        print(f"          area={a:.8f}  expected={expected:.8f}  err={err:.2e}")
        print(f"          grad_ti={g_i:.6f}  grad_tj={g_j:.6f}")

    # --- Exact limiting cases ---
    print()
    print("  Exact checks:")

    # Symmetric rectangle split: 2 nodes inside, ti=tj=0.5 -> area = 0.5
    ti, tj = _t(0.5), _t(0.5)
    a = cut_area(ti, tj, 0, 2, np.array([False,True,True,False]), h).item()
    err = abs(a - 0.5)
    ok = "PASS" if err < 1e-10 else "FAIL"
    if ok == "FAIL": all_passed = False
    print(f"  [{ok}]  symmetric split (t=0.5): area={a:.10f}  expected=0.5  err={err:.2e}")

    # Corner triangle: 1 node inside, ti=tj=0.5 -> area = 0.125
    ti, tj = _t(0.5), _t(0.5)
    a = cut_area(ti, tj, 0, 1, np.array([False,True,False,False]), h).item()
    err = abs(a - 0.125)
    ok = "PASS" if err < 1e-10 else "FAIL"
    if ok == "FAIL": all_passed = False
    print(f"  [{ok}]  corner triangle (t=0.5): area={a:.10f}  expected=0.125  err={err:.2e}")

    print()
    print("=" * 68)
    print("All tests PASSED." if all_passed else "Some tests FAILED.")
    print("=" * 68)


if __name__ == "__main__":
    run_tests()
