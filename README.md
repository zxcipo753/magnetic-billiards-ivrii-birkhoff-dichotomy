# Sharp Dichotomy for Periodic Trajectories, Finite-Order Nondegeneracy, and Algebraic Integrability of Planar Magnetic Billiards

**Qian Peng and Peiwei Wu** · [Read the paper](main.pdf)

We establish a sharp dichotomy governing periodic collision trajectories, finite-order nondegeneracy, and algebraic rigidity of planar magnetic billiards in any constant nonzero magnetic field $B > 0$ (fixed Larmor radius $R_L = 1/B > 0$).

- **Disproof of unrestricted smooth magnetic Ivrii (all $B > 0$, all even $q = 2k \ge 4$):** Explicit bounded connected $C^\infty$ planar tables—built both from opposite faces on $k$ parallel lines and from opposite faces on $k$ concentric circles of strictly nonzero curvature—admit nonempty open two-dimensional sets of regular $2k$-periodic collision states ($B_{\mathrm{mag}}^{2k} = \mathrm{id}$ with primitive period $2k$) of positive Liouville measure (both families have magnetic action $\pi k R_L$).
- **Algebraic divisor and rational-integral rigidity (all $B > 0$):** Any irreducible real algebraic curve (not an isotropic line) admitting a nonconstant invariant algebraic divisor on Larmor-center phase space—and in particular a nonconstant rational first integral on center space or a polynomial-in-velocities integral—must be a straight line or a circle.
- **Magnetic Formal-Path Classification Theorem:** Any finite transverse word of real formal curve germs inducing the formal identity on Larmor-center space reduces to the empty word strictly via consecutive cancellations and commuting interchanges of parallel straight lines and concentric circles.
- **Unconditional positive Ivrii and Safarov–Vassiliev theorems and sharpness:** Finite-order nondegeneracy, countable smooth curve covers, Liouville measure zero, and sharp Hausdorff dimension bounds ($1$ on the collision section, $2$ in the colliding interior flow, attained in disks for every $q \ge 2$, with the regular $1$-return set empty in every table) hold unconditionally for all convex smooth and piecewise-smooth tables, all bounded tables with real-analytic boundary, and all odd periods and $q = 2$ on arbitrary smooth or piecewise-smooth tables. In the convex and period-restricted cases, the return order is bounded by a computable integer $N_{\mathrm{mag}}(q)$ independent of the table and field (with local $O(\epsilon^{1/N_{\mathrm{mag}}(q)})$ near-return bounds), while at every even $q \ge 4$ smooth flat returns need not contain line or circle arcs at a hit and analytic tables admit arbitrarily large finite return orders.

## Files

- [main.tex](main.tex) contains the complete self-contained manuscript and bibliography.
- [main.pdf](main.pdf) is the compiled paper (41 pages).
- [verify/verify.py](verify/verify.py) is the standalone Python script checking exact reference itineraries and actions, sampled four-collision grids, numerical decagon action signs, and selected symbolic identities.

## Build and verify

Run these commands from the repository root with Tectonic and Python 3 (with `numpy` and `sympy`) installed:

```sh
tectonic main.tex
python3 verify/verify.py
```
