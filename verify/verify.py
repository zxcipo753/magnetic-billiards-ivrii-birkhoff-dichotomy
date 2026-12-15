#!/usr/bin/env python3
"""Finite checks for the planar magnetic billiards manuscript, with R_L = 1.

Test 1 uses exact arithmetic for the two reference itineraries of Section 3
at k = 2,...,6. Separate floating-point examples sample four-hit paths on
finite grids. No sampling argument certifies continuous first-hit clearance.
Test 2 brackets a zero of the annular decagon action numerically.
Test 3 checks selected symbolic identities and five arithmetic specializations.
The proofs of generic monodromy and of the formal classification are in the paper.
"""
import math

import numpy as np
import sympy as sp


if not __debug__:
    raise RuntimeError("Run without -O so that the verification assertions execute.")


# 1. Reference orbits. The positive list has x = u or x = -theta increasing.
def cos_bounds(x):
    """Rational lower and upper bounds from alternating Taylor sums on [0, 1.05]."""
    assert 0 <= x <= sp.Rational(21, 20)
    upper = sum((-1)**i * x**(2*i) / sp.factorial(2*i) for i in range(7))
    return upper - x**14 / sp.factorial(14), upper


def reference_itinerary(k, circular):
    """Check cuts, every hit-to-center distance, and the cyclic arc action exactly."""
    d = sp.Rational(3, 2)
    digits = [sp.Rational(1, 5**j) for j in range(1, k + 1)]
    if circular:
        steps = [(5 + digit) / (10*k) for digit in digits]
        assert 2 * sum(steps) < sp.Rational(21, 20)
        assert steps[0] <= sp.Rational(13, 50) and d * steps[0] < sp.Rational(1, 2)
    else:
        steps = [(8 + digit) / 10 for digit in digits]
    assert 1 > steps[0] and steps[-1] > 0
    assert all(x > y for x, y in zip(steps, steps[1:]))

    cuts = [sp.S.Zero]
    hits, incoming, outgoing, cross_terms = [], [], [], []
    for side in (1, -1):
        for j, step in enumerate(steps):
            x = cuts[-1]
            hit = x + side * step
            hits.append((j, hit))
            cuts.append(2 * hit - x)
            # Each angle is paired with an exact rational key preserving its
            # order. This selects the counterclockwise branch without roundoff.
            if circular:
                b = step
                R = d * sp.cos(b) + sp.sqrt(1 - d**2 * sp.sin(b)**2)
                # R > 0 and R - d cos b > 0 since 0 < d sin b < d b < 1/2.
                assert sp.trigsimp(sp.expand(R**2 + d**2 - 2*d*R*sp.cos(b) - 1)) == 0
                # Relative to either center argument, gamma increases with b
                # and lies in (0, pi/2). Each flight uses one common center.
                gamma = b + sp.asin(d * sp.sin(b))
                incoming.append((-side * gamma, -side * b))
                outgoing.append((side * gamma, side * b))
                cross_terms.append(-2 * side * d * R * sp.sin(b))
            else:
                a = step
                y = sp.sqrt(1 - a**2)
                assert a**2 + y**2 == 1
                beta = sp.acos(a)
                first, second = (beta, -a), (sp.pi - beta, a)
                incoming.append(first if side == 1 else second)
                outgoing.append(second if side == 1 else first)
                cross_terms.append((x - cuts[-1]) * y)

    expected = [2 * sum(steps[:j]) for j in range(k + 1)]
    expected += [2 * sum(steps[j:]) for j in range(1, k + 1)]
    assert cuts == expected and cuts[-1] == cuts[0]
    assert len(set(cuts[:-1])) == len(set(hits)) == 2*k
    nonincident = 0
    for i, (j, hit) in enumerate(hits):
        step = steps[j]
        for m, center in enumerate(cuts[:-1]):
            delta = abs(hit - center)
            incident = m in (i, (i + 1) % (2*k))
            if circular:
                # |P-C|^2 - 1 = 2dR (cos b - cos delta). All arguments
                # are in [0,1.05]. Bound the difference at every other cut.
                on_circle = delta == step
                if not on_circle:
                    lo_b, hi_b = cos_bounds(step)
                    lo_d, hi_d = cos_bounds(delta)
                    if delta > step:
                        assert hi_d < lo_b
                    else:
                        assert hi_b < lo_d
            else:
                distance_squared = delta**2 + (1 - step**2)
                on_circle = distance_squared == 1
            assert on_circle == incident, (k, circular, i, m)
            nonincident += int(not incident)
    assert nonincident == 2*k * (2*k - 2)

    turns = []
    for (start, key0), (end, key1) in zip(outgoing, incoming[1:] + incoming[:1]):
        assert key0 != key1
        turns.append(end - start + (2 * sp.pi if key1 < key0 else 0))
    total_angle = sp.expand(sum(turns))
    cross_sum = sp.expand(sum(cross_terms))
    assert total_angle == 2*k*sp.pi and cross_sum == 0
    assert (total_angle - cross_sum) / 2 == k*sp.pi
    return nonincident


def check_references():
    for k in range(2, 7):
        flat = reference_itinerary(k, False)
        concentric = reference_itinerary(k, True)
        print(f"  [PASS] k={k}: flat and circular references, {flat}+{concentric} "
              f"nonincident distances, both actions = {k}*pi (exact)")


# Auxiliary four-hit examples use other heights, radii and center grids.
# The boxes and sectors are only exclusion regions for the sampled arc points.
def sample_flat_grid():
    """Sample the four-hit itinerary at heights 0.9 and 0 on a 15 by 15 grid."""
    R_L = 1.0
    H = 0.9
    cx0, cy0 = 0.0, 0.92
    order = [(H, 'below'), (0.0, 'above'), (H, 'above'), (0.0, 'below')]

    def trace_flat(cx, cy):
        Cs = [np.array([cx, cy])]
        Ps, n_sols = [], []
        c_cur = cx
        for (yl, side) in order:
            a = math.sqrt(R_L**2 - (yl - cy)**2)
            s = +1.0 if side == 'below' else -1.0
            P = np.array([c_cur + s * a, yl])
            Ps.append(P)
            n_sols.append(np.array([0.0, s]))
            c_cur = c_cur + 2.0 * s * a
            Cs.append(np.array([c_cur, cy]))
        return Cs, Ps, n_sols

    _, Ps_ref, n_sols_ref = trace_flat(cx0, cy0)
    w_flat = 0.08
    w_box = 0.10
    h_box = 0.05

    boxes = []
    for P, ns in zip(Ps_ref, n_sols_ref):
        if ns[1] > 0:
            boxes.append((P[0] - w_box, P[0] + w_box, P[1], P[1] + h_box))
        else:
            boxes.append((P[0] - w_box, P[0] + w_box, P[1] - h_box, P[1]))

    for i in range(4):
        for j in range(i + 1, 4):
            b1, b2 = boxes[i], boxes[j]
            dx = max(0.0, max(b1[0] - b2[1], b2[0] - b1[1]))
            dy = max(0.0, max(b1[2] - b2[3], b2[2] - b1[3]))
            assert math.hypot(dx, dy) > 0.5, f"Boxes {i},{j} too close!"

    max_err = 0.0
    min_sampled_box_gap = 1e9
    max_flat_offset = 0.0
    min_transversality = 1e9
    max_action_err = 0.0

    for cx in np.linspace(-0.015, 0.015, 15):
        for cy in np.linspace(0.915, 0.925, 15):
            Cs, Ps, n_sols = trace_flat(cx, cy)
            err = np.linalg.norm(Cs[4] - Cs[0])
            max_err = max(max_err, err)
            for m in [1, 2, 3]:
                assert np.linalg.norm(Cs[m] - Cs[0]) > 0.4
            for i in range(4):
                max_flat_offset = max(max_flat_offset, abs(Ps[i][0] - Ps_ref[i][0]))
            total_len = 0.0
            total_area = 0.0
            for j in range(4):
                C = Cs[(j + 1) % 4]
                P = Ps[j]
                Q = Ps[(j + 1) % 4]
                u_out = np.array([-(P[1] - C[1]), P[0] - C[0]]) / R_L
                u_in = np.array([-(Q[1] - C[1]), Q[0] - C[0]]) / R_L
                min_transversality = min(
                    min_transversality,
                    -np.dot(u_out, n_sols[j]),
                    np.dot(u_in, n_sols[(j + 1) % 4]),
                )
                aP = math.atan2(P[1] - C[1], P[0] - C[0])
                aQ = math.atan2(Q[1] - C[1], Q[0] - C[0])
                da = (aQ - aP) % (2 * math.pi)
                total_len += R_L * da
                total_area += 0.5 * (R_L**2 * da + C[0] * (Q[1] - P[1]) - C[1] * (Q[0] - P[0]))
                ts = np.linspace(1e-5, da - 1e-5, 200)
                xs = C[0] + R_L * np.cos(aP + ts)
                ys = C[1] + R_L * np.sin(aP + ts)
                assert np.max(np.hypot(xs, ys)) < 8.0
                for bi, (x0, x1, y0, y1) in enumerate(boxes):
                    dx = np.maximum(0.0, np.maximum(x0 - xs, xs - x1))
                    dy = np.maximum(0.0, np.maximum(y0 - ys, ys - y1))
                    d_box = np.hypot(dx, dy)
                    if bi not in {j, (j + 1) % 4}:
                        min_sampled_box_gap = min(min_sampled_box_gap, float(np.min(d_box)))
                    else:
                        inside = (
                            (xs >= x0 - 1e-9)
                            & (xs <= x1 + 1e-9)
                            & (ys >= y0 - 1e-9)
                            & (ys <= y1 + 1e-9)
                        )
                        assert not np.any(inside), f"Sample of arc {j} in incident box {bi}"
            A_mag = total_len - (1.0 / R_L) * total_area
            max_action_err = max(max_action_err, abs(A_mag - 2.0 * math.pi * R_L))

    assert max_err < 1e-14
    assert max_flat_offset < w_flat - 0.01
    assert min_sampled_box_gap > 0.30
    assert min_transversality > 0.25
    assert max_action_err < 1e-12
    print(f"  [PASS] Auxiliary flat grid: 225 centers, 200 samples/arc, max center error={max_err:.2e},")
    print(f"         max_flat_offset={max_flat_offset:.4f} < {w_flat}, min_sampled_box_gap={min_sampled_box_gap:.4f},")
    print(f"         min_transversality={min_transversality:.4f}, max |A_mag - 2*pi|={max_action_err:.2e}")


def sample_concentric_grid():
    """Sample four hits at radii 2 and 1.3 on a 15 by 15 grid of center data."""
    R_L = 1.0
    R1, R2 = 1.3, 2.0
    d0, th0 = 1.28, 0.0
    order = [(R2, 'in'), (R1, 'in'), (R2, 'out'), (R1, 'out')]

    def trace_conc(d, th_init):
        th = th_init
        Cs = [d * np.array([math.cos(th), math.sin(th)])]
        Ps, n_sols, p_angs = [], [], []
        for (R, side) in order:
            al = math.acos((d**2 + R**2 - R_L**2) / (2.0 * R * d))
            s = -1.0 if side == 'in' else +1.0
            ang = th + s * al
            P = R * np.array([math.cos(ang), math.sin(ang)])
            Ps.append(P)
            p_angs.append(ang)
            n_sols.append((+1.0 if side == 'in' else -1.0) * P / R)
            th = th + 2.0 * s * al
            Cs.append(d * np.array([math.cos(th), math.sin(th)]))
        return Cs, Ps, n_sols, p_angs

    _, _, _, p_angs_ref = trace_conc(d0, th0)
    d_ang_mirror = 0.12
    d_ang_box = 0.15
    dr_box = 0.05
    sectors = []
    for (R, side), ang in zip(order, p_angs_ref):
        if side == 'in':
            sectors.append((R, R + dr_box, ang, d_ang_box))
        else:
            sectors.append((R - dr_box, R, ang, d_ang_box))

    max_err = 0.0
    max_ang_offset = 0.0
    min_sampled_sector_gap = 1e9
    min_trans = 1e9

    def ang_dist(a, b):
        return abs((a - b + math.pi) % (2 * math.pi) - math.pi)

    for d in np.linspace(1.27, 1.29, 15):
        for th_init in np.linspace(-0.015, 0.015, 15):
            Cs, Ps, n_sols, p_angs = trace_conc(d, th_init)
            max_err = max(max_err, np.linalg.norm(Cs[4] - Cs[0]))
            for m in [1, 2, 3]:
                assert np.linalg.norm(Cs[m] - Cs[0]) > 0.3
            for i in range(4):
                max_ang_offset = max(max_ang_offset, ang_dist(p_angs[i], p_angs_ref[i]))
            for j in range(4):
                C = Cs[(j + 1) % 4]
                P = Ps[j]
                Q = Ps[(j + 1) % 4]
                u_out = np.array([-(P[1] - C[1]), P[0] - C[0]]) / R_L
                u_in = np.array([-(Q[1] - C[1]), Q[0] - C[0]]) / R_L
                min_trans = min(
                    min_trans,
                    -np.dot(u_out, n_sols[j]),
                    np.dot(u_in, n_sols[(j + 1) % 4]),
                )
                aP = math.atan2(P[1] - C[1], P[0] - C[0])
                aQ = math.atan2(Q[1] - C[1], Q[0] - C[0])
                da = (aQ - aP) % (2 * math.pi)
                ts = np.linspace(1e-5, da - 1e-5, 200)
                xs = C[0] + R_L * np.cos(aP + ts)
                ys = C[1] + R_L * np.sin(aP + ts)
                rs = np.hypot(xs, ys)
                angs = np.arctan2(ys, xs)
                for si, (r0, r1, ac, ah) in enumerate(sectors):
                    da_s = np.abs((angs - ac + math.pi) % (2 * math.pi) - math.pi)
                    inside = (rs >= r0 - 1e-9) & (rs <= r1 + 1e-9) & (da_s <= ah + 1e-9)
                    assert not np.any(inside), f"Sample of arc {j} in sector {si}"
                    if si not in {j, (j + 1) % 4}:
                        # Nearest sector point: clamp the angle, then project
                        # onto the resulting radial segment and clamp its radius.
                        gap = np.maximum(0.0, da_s - ah)
                        proj = rs * np.cos(gap)
                        nearest_r = np.clip(proj, r0, r1)
                        distances = np.hypot(proj - nearest_r, rs * np.sin(gap))
                        min_sampled_sector_gap = min(min_sampled_sector_gap, float(distances.min()))

    assert max_err < 1e-13
    assert max_ang_offset < d_ang_mirror - 0.005
    assert min_sampled_sector_gap > 0.30
    assert min_trans > 0.25
    print("  [PASS] Auxiliary concentric grid: 225 centers, 200 samples/arc")
    print(f"         max center error={max_err:.2e}, max_ang_offset={max_ang_offset:.4f} < {d_ang_mirror},")
    print(f"         min_sampled_sector_gap={min_sampled_sector_gap:.4f}, min_transversality={min_trans:.4f}")


def sample_displaced_centers():
    """Check cancellation at one nearby center per printed itinerary and k."""
    for k in range(2, 7):
        digits = [5.0**(-j) for j in range(1, k+1)]
        heights = [math.sqrt(1 - (0.8 + v / 10)**2) for v in digits]
        angles = [(0.5 + v / 10) / k for v in digits]
        radii = [1.5 * math.cos(b) + math.sqrt(1 - (1.5 * math.sin(b))**2)
                 for b in angles]
        y, d = 0.0003, 1.5003
        u0, th0 = 0.0005, 0.0007
        us, ths = [u0], [th0]
        for side in (1, -1):
            for height, R in zip(heights, radii):
                a = math.sqrt(1 - (height - y)**2)
                alpha = math.acos((d*d + R*R - 1) / (2*d*R))
                us.append(us[-1] + 2*side*a)
                ths.append(ths[-1] - 2*side*alpha)
        assert abs(us[-1] - u0) < 1e-14 and abs(ths[-1] - th0) < 1e-14
        assert min(abs(u - u0) for u in us[1:-1]) > 1e-5
        assert min(2*d*abs(math.sin((th - th0)/2)) for th in ths[1:-1]) > 1e-6
    print("  [PASS] Numerical cancellation at one displaced center per reference itinerary")


# 2. Decagon in the annulus r < |X| < 6.
def decagon_action(r):
    """Evaluate the scaled action, allowing the grazing endpoint by continuity."""
    assert 1.0 <= r <= 2.0
    beta = math.pi / 10
    b = r * math.sin(beta)
    d = r * math.cos(beta) - math.sqrt(1 - b*b)
    if r > 1:
        assert d > 0 and b < 1 and 1 + d < 6
    return 10 * (math.asin(b) - d*b)


def check_decagon():
    limit = decagon_action(1.0)
    assert abs(limit - math.pi) < 1e-14
    lo, hi = 1.1, 2.0
    positive, negative = decagon_action(lo), decagon_action(hi)
    assert positive > 0 > negative
    # Stop before cancellation makes the floating-point endpoint signs unreliable.
    for _ in range(32):
        mid = (lo + hi) / 2
        if decagon_action(mid) > 0:
            lo = mid
        else:
            hi = mid
    assert decagon_action(lo) > 0 > decagon_action(hi) and hi - lo < 3e-10
    print(f"  [PASS] Physical decagons: A_mag(1.1)={positive:.9f} > 0, "
          f"A_mag(2.0)={negative:.9f} < 0")
    print(f"         r=1.0 is the grazing limit, A_mag -> pi ({limit:.9f})")
    print(f"         Bisection brackets a sign-change root by continuity "
          f"(numerical endpoints {lo:.12f}, {hi:.12f})")


# 3. Selected algebraic identities and finite examples.
def check_shift_and_mobius():
    w, wb, z, c, U = sp.symbols("w wb z c U")
    V = c / ((z+U)*(z+U-c)) - c / (z*(z-c))
    left = (w + z + U, wb + V + 1/(z+U))
    right = (w + c + z + U - c, wb - c/(z*(z-c)) + 1/(z+U-c))
    assert all(sp.cancel(x-y) == 0 for x, y in zip(left, right))
    assert V.subs(U, 0) == 0
    assert sp.cancel(V.diff(c).subs(c, 0) + U*(U + 2*z)/(z**2*(z+U)**2)) == 0
    print("  [PASS] 3.1 Both invariant coordinates of the shift and the linear term of V")
    s = sp.Symbol("s")
    assert sp.cancel(2 - 1/(1 + 1/s) - (1 + 1/(s+1))) == 0
    print("  [PASS] 3.2 Equal-pole projective map conjugate to s -> s+1")


def check_specialized_quartics():
    """Five arithmetic groups over Q at one center, independent of the geometric proof."""
    x, y = sp.symbols("x y")
    circle = (x - sp.Rational(3, 5))**2 + (y - sp.Rational(7, 11))**2 - 1
    curves = {
        "parabola": y - x**2,
        "ellipse": x**2 + 4*y**2 - 4,
        "hyperbola": x*y - 1,
        "circular cubic": (x**2 + y**2)*y - x,
        "bicircular quartic": (x**2 + y**2)**2 - 2*(x**2 - y**2),
    }
    for name, curve in curves.items():
        resultant = sp.resultant(circle, curve, y)
        poly = sp.Poly(resultant, x, domain=sp.QQ).clear_denoms(convert=True)[1].primitive()[1]
        assert poly.degree() == 4 and poly.is_irreducible, name
        group, _ = poly.galois_group()
        assert group.order() == math.factorial(4), name
    print("  [PASS] 3.3 Five specialized quartics at (3/5, 7/11) have S_4 over Q")
    print("         These finite examples do not prove geometric S_4.")


def check_local_discriminants():
    """Extract both contact models and the square-free residual sign products."""
    x, eps, a, b, t, p, q, b0, b1 = sp.symbols("x eps a b t p q b0 b1")

    def leading(expr, order):
        poly = sp.Poly(expr, eps)
        assert all(poly.nth(i) == 0 for i in range(order))
        return poly.nth(order)

    for k in (3, 4):
        # The Taylor polynomial of 1-sqrt(1-x^2) through degree five suffices.
        graph = x**2/2 + x**4/8 + b0*x**k + b1*x**(k+1)
        y = graph.subs(x, eps*t)
        slope = graph.diff(x).subs(x, eps*t)
        cx, cy = b0*eps**(k-1)*a, 1 + b0*eps**k*b
        dot = cx - eps*t + (cy-y)*slope
        local = t**k + a*t - b
        assert sp.expand(leading((cx-eps*t)**2 + (cy-y)**2 - 1, k) + 2*b0*local) == 0
        assert sp.expand(leading(dot, k-1) - b0*local.diff(t)) == 0
        # The denominator 1+slope^2 of the reflection has constant term one.
        den = 1 + slope**2
        ap = sp.cancel(leading(cx*den - 2*dot, k-1) / b0)
        bp = sp.cancel(leading((cy-1)*den - 2*dot*slope, k) / b0).subs(b, t**k + a*t)
        assert sp.expand(ap + a + 2*k*t**(k-1)) == 0
        assert sp.expand(bp + t*(a + (2*k-1)*t**(k-1))) == 0

        disc = sp.discriminant(local, t)
        reflected = disc.subs({a: ap, b: bp}, simultaneous=True)
        a0 = -sum(p**(k-1-i)*q**i for i in range(k))
        b_value = p**k + a0*p
        assert sp.expand(q**k + a0*q - b_value) == 0
        initial = disc.subs({a: a0, b: b_value})
        if k == 3:
            assert sp.expand(initial - ((p-q)*(p+2*q)*(2*p+q))**2) == 0
            factor = 4*a + 21*t**2
            assert sp.expand(reflected - (a + 3*t**2)**2 * factor) == 0
            product = -factor.subs({a: a0, t: p}) * factor.subs({a: a0, t: q})
            expected = (4*p**2 + 4*p*q - 17*q**2) * (17*p**2 - 4*p*q - 4*q**2)
            assert sp.expand(product - expected) == 0
        else:
            residual = t**2 + (p+q)*t + p**2 + p*q + q**2
            assert sp.expand(local.subs({a: a0, b: b_value}) - (t-p)*(t-q)*residual) == 0
            odd = 3*p**2 + 2*p*q + 3*q**2
            assert sp.expand(sp.discriminant(residual, t) + odd) == 0
            square_root = (p-q)*residual.subs(t, p)*residual.subs(t, q)
            assert sp.expand(initial + odd*square_root**2) == 0
            factor = 27*a**2 + 392*a*t**3 + 1424*t**6
            assert sp.expand(reflected + (a + 4*t**3)**2 * factor) == 0
            product = odd * factor.subs({a: a0, t: p}) * factor.subs({a: a0, t: q})
        poly = sp.Poly(product.subs(q, 1), p, domain=sp.QQ)
        assert poly.degree() == (4 if k == 3 else 14)
        assert poly.gcd(poly.diff()).degree() == 0
        if k == 4:
            h = sp.Poly(poly.as_expr(), p, modulus=5)
            assert h.all_coeffs() == [-1, 1, -1, 2, 2, 2, -1, -1, -1, 2, 2, 2, -1, 1, -1]
            pairs = []
            prev, cur = h, h.diff()
            while not prev.is_zero:
                pairs.append((prev.degree(), prev.LC()))
                if cur.is_zero:
                    break
                prev, cur = cur, prev.rem(cur)
            assert pairs == [(14,-1), (13,1), (11,2), (10,-2), (9,1), (8,2),
                             (4,2), (3,-2), (2,1), (0,-1)]
    print("  [PASS] 3.4 Triple and quadruple contact coefficients, discriminants, "
          "square-free products and mod-5 remainders")


def check_center_differential():
    """Check the differential and nonidentity in the variable incidence angle."""
    kappa, phi, h = sp.symbols("kappa phi h")
    co, sn = sp.cos(phi), sp.sin(phi)
    incoming = sp.Matrix([[1-kappa*sn, -sn], [kappa*co, co]])
    outgoing = sp.Matrix([[1-kappa*sn, sn], [-kappa*co, co]])
    assert sp.expand(incoming.det()) == sp.expand(outgoing.det()) == co
    D = sp.Matrix([[1-2*kappa*sn, 2*sn*(1-kappa*sn)/co],
                   [-2*kappa*co, 1-2*kappa*sn]])
    assert (D*incoming - outgoing).applyfunc(sp.cancel) == sp.zeros(2)
    assert sp.cancel(D.det() - 1) == 0
    assert (D.subs(phi, sp.pi - phi)*D - sp.eye(2)).applyfunc(sp.cancel) == sp.zeros(2)
    entry = (D.T*D - sp.eye(2))[0, 1]
    numerator = 2*(kappa-h)*(2*kappa*h-1)
    assert sp.trigsimp(entry*co - numerator.subs(h, sn)) == 0
    # The coefficients as a polynomial in h cannot vanish simultaneously.
    common = sp.gcd_list(sp.Poly(numerator, h).all_coeffs())
    assert sp.degree(common, kappa) == 0
    assert numerator.subs(h, kappa) == 0
    print("  [PASS] 3.5 Center Jacobians, determinant and inverse. For each fixed kappa,")
    print("         (D^T D - I)_12 is not identically zero in the angle. Individual zeros are allowed.")


def check_sign_reversal():
    """Compare degrees d and d-1 of the translated generic fiber equation."""
    w, wb, c, t, eps = sp.symbols("w wb c t eps")
    A1, B1 = sp.symbols("A_dminus1 B_dminus1")
    Bd = sp.Function("B_d")(w, wb)
    # Set (w,wb) -> (w,wb)/eps, multiply by eps^d, and use A_d=c B_d.
    # Terms already carrying eps need only their constant translation term.
    moved = Bd.subs({w: w + 2*t*eps, wb: wb + 2*eps/t})
    left = (c + t)*moved + eps*(A1 + t*B1)
    right = (c - t)*Bd + eps*(A1 - t*B1)
    difference = (c - t)*left - (c + t)*right
    assert difference.subs(eps, 0) == 0
    row = sp.expand(difference.diff(eps).subs(eps, 0).doit() / 2)
    dw, dwb = Bd.diff(w), Bd.diff(wb)
    expected = (c**2 - t**2)*(t*dw + dwb/t) - t*(A1 - c*B1)
    assert sp.expand(row - expected) == 0
    assert row.coeff(t, 3) == -dw
    assert row.coeff(t, -1) == c**2*dwb
    print("  [PASS] 3.6a Sign reversal: t^3 and t^(-1) force both derivatives of B_d to vanish (c != 0)")


def reflection_polynomials(z, t, D, L):
    """Derive the appendix's N_* and D_* from the two reflected coordinates."""
    dz = sp.Symbol("dz")
    # Normalize dY = 1, dX = t and dt = D.
    dw = t + dz
    dwb = 1 - dz/z**2
    dz_dY = sp.solve(dw - L*dwb, dz)[0]
    assert sp.cancel(dz_dY - z**2*(L-t)/(z**2+L)) == 0
    dwp = t - D/z + t*dz_dY/z**2
    dwbp = 1 + D*z/t**2 - dz_dY/t
    N = t**2 * (t*z**3 - D*z**2 + t*(2*L-t)*z - D*L)
    den = z * (D*z**3 + t*(2*t-L)*z**2 + D*L*z + t**2*L)
    multiplier = t**2*z*(z**2 + L)
    assert sp.cancel(multiplier*dwp - N) == 0
    assert sp.cancel(multiplier*dwbp - den) == 0
    return N, den


def check_direction_expansions():
    """Check the printed a=2 rows and the symbolic spiral expansion through u^5."""
    z, t, D, L, u = sp.symbols("z t D L u")
    X, Y, c, alpha, beta = sp.symbols("X Y c alpha beta")
    N, den = reflection_polynomials(z, t, D, L)
    # For a=2 the leading identity separates p=phi_0 and psi_0 as constants.
    p, psi0, phi1, psi1 = sp.symbols("p psi0 phi1 psi1")
    left2 = p/u**2 + (2*p*X + phi1)/u
    right2 = t**2*psi0*u**2 + t**3*(2*Y*psi0 - psi1)*u**3
    diff2 = sp.expand(u**3 * (N - right2*den).subs({z: 1/u, L: left2}))
    assert sp.cancel(diff2.coeff(u, 0)/t**3 - (p*psi0 + 2*p + 1)) == 0
    row2 = sp.cancel(p * diff2.coeff(u, 1).subs(psi0, -2 - 1/p) / t**2)
    expected2 = (p+1)**2*D - t*(2*p*X + phi1) - t**2*(2*p*(2*p+1)*Y + p**2*psi1)
    assert sp.expand(row2 - expected2) == 0
    assert sp.expand(row2.subs(p, -1) - t*(2*X - phi1 - t*(2*Y + psi1))) == 0

    # For a=1 retain independent functions until the row determining each
    # of them has been checked. The spiral has t=cX/Y and D=(c-1)t/Y.
    tau = c*X/Y
    phi = [c/Y, c*(c+1)/Y**2] + [sp.Function(f"phi{i}")(Y) for i in range(2, 5)]
    psi = [c*X, -(c+1)] + [sp.Function(f"psi{i}")(X) for i in range(2, 5)]

    # Binomial convolution for u L and R/u. Only degrees 0,...,4 of
    # these regular series can contribute through u^5 in u^4(N_*-R D_*).
    left, right = [0]*5, [0]*5
    for i in range(5):
        for ell in range(5-i):
            phi_jet = sp.diff(phi[i], Y, ell) / sp.factorial(ell)
            psi_jet = sp.diff(psi[i], X, ell) * (-tau)**ell / sp.factorial(ell)
            for j in range(5-i-ell):
                n = i + ell + j
                left[n] += sp.binomial(1-i, j) * X**j * phi_jet
                right[n] += (-tau)**(i+1) * sp.binomial(i+j, j) * (tau*Y)**j * psi_jet

    # Extract coefficients before substituting the jets to truncate the
    # product without expanding any unnecessary higher-order derivatives.
    lvar, rvar = sp.symbols("l0:5"), sp.symbols("r0:5")
    l_series = sum(value*u**(j-1) for j, value in enumerate(lvar))
    r_series = sum(value*u**(j+1) for j, value in enumerate(rvar))
    residual = sp.expand(u**4 * (N - r_series*den).subs({z: 1/u, L: l_series}))
    data = dict(zip(lvar + rvar, left + right))
    data.update({t: tau, D: (c-1)*tau/Y})
    E = [sp.cancel(Y**j * residual.coeff(u, j).xreplace(data) / ((-tau/Y)*X**2*c**2))
         for j in range(6)]
    assert E[:3] == [0, 0, 0]
    E3 = c*X*psi[2] + Y**3*phi[2] - c*(c+1)**2
    assert sp.cancel(E[3] - E3) == 0
    order3 = {psi[2]: alpha/(c*X), phi[2]: (c*(c+1)**2 - alpha)/Y**3}
    assert sp.cancel(E[3].subs(order3)) == 0

    E4 = (-c**2*X**2*psi[3] + Y**4*phi[3] - c*(c+1)**3
          + (c+1)*alpha*X*Y + 3*(c+1)*alpha)
    fourth = sp.cancel(E[4].subs(order3).doit())
    assert sp.cancel(fourth - E4) == 0
    assert sp.expand(fourth.diff(X, Y) - (c+1)*alpha) == 0
    # For c != -1 the preceding mixed term forces alpha=0. Keep beta free.
    order4 = {psi[3]: beta/(c**2*X**2), phi[3]: (c*(c+1)**3 + beta)/Y**4}
    assert sp.cancel(fourth.subs(alpha, 0).subs(order4)) == 0
    fifth = sp.cancel(E[5].subs(order3).subs(order4).doit().subs(alpha, 0))
    E5 = (Y**5*phi[4] + c**3*X**3*psi[4] - c*(c-1)*(c+1)**2*X**2*Y**2
          - 2*(c+1)*beta*X*Y - 4*(c+1)*beta - c*(c+1)**4)
    assert sp.cancel(fifth - E5) == 0
    assert sp.factor(fifth.diff(X, 2, Y, 2)) == -4*c*(c-1)*(c+1)**2
    print("  [PASS] 3.6b Reflected direction, two a=2 rows, symbolic E_3, E_4, E_5")
    print("         d_X^2 d_Y^2 E_5 = -4*c*(c-1)*(c+1)^2")


def main():
    print("Planar magnetic billiards: finite examples and symbolic identities")
    print("\n[TEST 1] Exact references and separate numerical samples")
    check_references()
    sample_displaced_centers()
    sample_flat_grid()
    sample_concentric_grid()
    print("\n[TEST 2] Numerical decagon action in the annulus")
    check_decagon()
    print("\n[TEST 3] Selected symbolic checks and arithmetic specializations")
    check_shift_and_mobius()
    check_specialized_quartics()
    check_local_discriminants()
    check_center_differential()
    check_sign_reversal()
    check_direction_expansions()
    print("\nAll finite checks and symbolic identities listed above passed.")


if __name__ == "__main__":
    main()
