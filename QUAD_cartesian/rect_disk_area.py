"""
rect_disk_area.py
=================
Analytical computation of the area of the intersection between
an axis-aligned rectangle and a disk.

  Rectangle : [x0, x1] x [y0, y1]
  Disk      : center (cx, cy), radius delta

Algorithm
---------
We use the standard "polygon-circle intersection" algorithm:
treat the rectangle as a 4-vertex polygon and compute the
intersection area using the shoelace + circular sector formula.

For each directed edge of the polygon we accumulate a signed
contribution:
  - If both endpoints are inside the disk: triangle contribution
  - If both are outside: possible circular sector
  - If one inside one outside: triangle + circular sector

This gives the exact signed area via Green's theorem, handling
ALL geometric configurations (disk inside rect, rect inside disk,
partial overlaps, no overlap, center outside rect, etc.) without
any case branching on the number of intersections.

Reference: polygon-circle intersection via Green's theorem,
           following the approach of Sutherland (1974).

Authors: Andrea Chierici + Claude (Anthropic)
"""

import numpy as np
from typing import Tuple, List


# ---------------------------------------------------------------------------
# Core: polygon-circle intersection area via Green's theorem
# ---------------------------------------------------------------------------

def _cross2d(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


def _circle_segment_area(r: float,
                          ax: float, ay: float,
                          bx: float, by: float) -> float:
    """
    Signed area of the circular sector from point A to point B
    (both on the circle of radius r centered at origin),
    going counterclockwise.

    = 0.5 * r^2 * signed_angle(A, B)
    """
    angle = np.arctan2(_cross2d(ax, ay, bx, by), ax * bx + ay * by)
    return 0.5 * r * r * angle


def _intersect_segment_circle(ax: float, ay: float,
                               bx: float, by: float,
                               r: float) -> List[Tuple[float, float]]:
    """
    Find intersection points of segment AB with circle of radius r
    centered at origin. Returns list of (x, y) points, ordered by
    parameter t in [0, 1] along the segment (A + t*(B-A)).
    """
    dx = bx - ax
    dy = by - ay
    qa = dx * dx + dy * dy
    qb = 2.0 * (ax * dx + ay * dy)
    qc = ax * ax + ay * ay - r * r

    if qa < 1e-30:
        return []

    disc = qb * qb - 4.0 * qa * qc
    if disc < 0.0:
        return []

    sqrt_disc = np.sqrt(max(disc, 0.0))
    pts = []
    for sign in (-1.0, 1.0):
        t = (-qb + sign * sqrt_disc) / (2.0 * qa)
        if 1e-10 < t < 1.0 - 1e-10:
            pts.append((ax + t * dx, ay + t * dy))

    # Sort by t (parameter along segment)
    if len(pts) == 2:
        def t_of(p):
            return (p[0] - ax) / dx if abs(dx) > 1e-15 else (p[1] - ay) / dy
        pts.sort(key=t_of)
    return pts


def polygon_circle_area(vertices: List[Tuple[float, float]],
                        cx: float, cy: float, r: float) -> float:
    """
    Area of the intersection of a convex polygon with a disk B(cx,cy,r).

    Uses Green's theorem: for each directed edge of the polygon,
    accumulate the signed contribution to the area, using either
    a triangle (if inside the circle) or a circular arc (if outside).

    Parameters
    ----------
    vertices : list of (x, y) in counterclockwise order
    cx, cy   : disk center
    r        : disk radius

    Returns
    -------
    float : intersection area (>= 0)
    """
    # Shift coordinates so disk is centered at origin
    verts = [(x - cx, y - cy) for x, y in vertices]
    n = len(verts)
    area = 0.0

    for i in range(n):
        ax, ay = verts[i]
        bx, by = verts[(i + 1) % n]

        a_in = ax * ax + ay * ay <= r * r
        b_in = bx * bx + by * by <= r * r

        if a_in and b_in:
            # Both inside: pure triangle contribution
            area += 0.5 * _cross2d(ax, ay, bx, by)

        elif a_in and not b_in:
            # A inside, B outside: triangle to first intersection, then arc
            pts = _intersect_segment_circle(ax, ay, bx, by, r)
            if pts:
                px, py = pts[0]
                area += 0.5 * _cross2d(ax, ay, px, py)
                area += _circle_segment_area(r, px, py, bx, by)
            else:
                area += _circle_segment_area(r, ax, ay, bx, by)

        elif not a_in and b_in:
            # A outside, B inside: arc to last intersection, then triangle
            pts = _intersect_segment_circle(ax, ay, bx, by, r)
            if pts:
                px, py = pts[-1]
                area += _circle_segment_area(r, ax, ay, px, py)
                area += 0.5 * _cross2d(px, py, bx, by)
            else:
                area += _circle_segment_area(r, ax, ay, bx, by)

        else:
            # Both outside: 0 or 2 intersections
            pts = _intersect_segment_circle(ax, ay, bx, by, r)
            if len(pts) == 2:
                px0, py0 = pts[0]
                px1, py1 = pts[1]
                area += _circle_segment_area(r, ax, ay, px0, py0)
                area += 0.5 * _cross2d(px0, py0, px1, py1)
                area += _circle_segment_area(r, px1, py1, bx, by)
            else:
                area += _circle_segment_area(r, ax, ay, bx, by)

    return abs(area)


# ---------------------------------------------------------------------------
# Public interface: rectangle ∩ disk
# ---------------------------------------------------------------------------

def rect_disk_area(x0: float, x1: float,
                   y0: float, y1: float,
                   cx: float, cy: float,
                   delta: float) -> float:
    """
    Exact area of  [x0,x1] x [y0,y1]  ∩  B_delta(cx,cy).

    Parameters
    ----------
    x0, x1 : left and right edges (x0 < x1)
    y0, y1 : bottom and top edges  (y0 < y1)
    cx, cy : disk center
    delta  : disk radius (> 0)

    Returns
    -------
    float in [0, min((x1-x0)*(y1-y0), pi*delta^2)]
    """
    assert x0 < x1 and y0 < y1 and delta > 0.0
    verts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # CCW
    return polygon_circle_area(verts, cx, cy, delta)


# ---------------------------------------------------------------------------
# Monte Carlo reference (validation only — not used in training)
# ---------------------------------------------------------------------------

def rect_disk_area_mc(x0: float, x1: float,
                      y0: float, y1: float,
                      cx: float, cy: float,
                      delta: float,
                      n_samples: int = 1_000_000,
                      seed: int = 42) -> float:
    """Monte Carlo estimate of Area(rect ∩ disk). For validation only."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(x0, x1, n_samples)
    ys = rng.uniform(y0, y1, n_samples)
    inside = (xs - cx) ** 2 + (ys - cy) ** 2 <= delta ** 2
    return (x1 - x0) * (y1 - y0) * inside.mean()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def run_tests():
    print("=" * 64)
    print("Validation: analytical vs Monte Carlo")
    print("=" * 64)

    cases = [
        (-2,  2, -2,  2,  0.0,  0.0, 1.0,  "full disk inside rect"),
        (-2,  2, -2,  2,  0.0,  0.0, 3.0,  "rect fully inside disk"),
        ( 0,  1,  0,  1,  0.5,  0.5, 0.3,  "small disk, centered in unit quad"),
        ( 0,  1,  0,  1,  0.0,  0.0, 0.5,  "disk centered at corner"),
        ( 0,  1,  0,  1,  0.5,  0.0, 0.4,  "disk centered on bottom edge"),
        ( 0,  1,  0,  1,  1.5,  0.5, 0.8,  "disk center outside, partial overlap"),
        ( 0,  1,  0,  1,  5.0,  5.0, 1.0,  "no intersection"),
        ( 0,  1,  0,  1,  0.5,  0.5,10.0,  "disk much larger than rect"),
        ( 0,  1,  0,  1,  0.0,  0.5, 0.6,  "center on left edge"),
        ( 0,  1,  0,  1,  0.3,  0.3, 0.2,  "small disk near corner"),
        ( 0,  2,  0,  1,  1.0,  0.5, 0.4,  "disk centered, wide rect"),
        ( 0,  1,  0,  1, -0.1, -0.1, 0.3,  "center just outside corner"),
    ]

    all_passed = True
    for (x0, x1, y0, y1, cx, cy, delta, desc) in cases:
        analytical = rect_disk_area(x0, x1, y0, y1, cx, cy, delta)
        mc = rect_disk_area_mc(x0, x1, y0, y1, cx, cy, delta)
        tol = max(mc, 1e-12)
        rel_err = abs(analytical - mc) / tol
        status = "PASS" if rel_err < 2e-3 else "FAIL"
        if status == "FAIL":
            all_passed = False
        print(f"  [{status}]  {desc}")
        print(f"           analytical  = {analytical:.8f}")
        print(f"           Monte Carlo = {mc:.8f}")
        print(f"           rel. error  = {rel_err:.2e}")

    print()
    print("Exact limiting cases:")

    checks = [
        (rect_disk_area(-10, 10, -10, 10, 0.0, 0.0, 1.0),
         np.pi * 1.0 ** 2, "full disk (r=1): pi*r^2"),
        (rect_disk_area(0, 1, 0, 1, 0.5, 0.5, 10.0),
         1.0,              "rect inside disk: area=1"),
        (rect_disk_area(0, 1, 0, 1, 5.0, 5.0, 1.0),
         0.0,              "no intersection: area=0"),
        (rect_disk_area(0, 10, 0, 10, 0.0, 0.0, 0.5),
         0.25 * np.pi * 0.25, "quarter disk at corner: pi*r^2/4"),
    ]
    for (got, expected, label) in checks:
        err = abs(got - expected)
        ok = "PASS" if err < 1e-9 else "FAIL"
        if ok == "FAIL":
            all_passed = False
        print(f"  [{ok}]  {label}")
        print(f"           got={got:.10f}  expected={expected:.10f}  err={err:.2e}")

    print()
    print("=" * 64)
    print("All tests PASSED." if all_passed else "Some tests FAILED.")
    print("=" * 64)


if __name__ == "__main__":
    run_tests()
