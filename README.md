# A Machine-Certified Degree-1,109 Counterexample to Smale's Mean Value Conjecture

[![Exact Smale Certification CI](https://github.com/ivan-fr/smale-deg1109/actions/workflows/ci.yml/badge.svg)](https://github.com/ivan-fr/smale-deg1109/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24632539.svg)](https://doi.org/10.5281/zenodo.24632539)

**Author:** Ivan Besevic (ESIEE-IT, France — `ivan.besevic@edu.esiee-it.fr`, ORCID: [`0009-0004-4124-1465`](https://orcid.org/0009-0004-4124-1465))

![Degree-1,109 Certified Smale Counterexample](paper/fig_deg1109.png)

## Certified Theorem

Let $P(z) = \sum_{k=0}^{1109} c_k z^k \in \mathbb{Z}[i][z]$ be the explicit Gaussian-integer polynomial archived in [`data/champion_deg1109.gpoly`](data/champion_deg1109.gpoly) (SHA-256: `5af4bd53d1289e399ef21b4c5afa47bc6fa949e4b4752a7c6254b4f302f2d823`, $c_{1109} \neq 0$, max coefficient bit-length `3,587`, leading coefficient bit-length `3,388`), with exact dyadic anchor and exact multiplicity-12 upper-jaw cusp
$$a = \frac{2185231996 - 1567266744\,i}{2^{32}} = \frac{546307999 - 391816686\,i}{2^{30}} \in \mathbb{Q}(i), \qquad c_{\mathrm{tip}} = \frac{2429494109 + 568929287\,i}{2^{32}} \in \mathbb{Q}(i).$$
Define the normalized polynomial
$$p(u) = \frac{P(u + a) - P(a)}{P'(a)} \in \mathbb{Q}(i)[u], \qquad \deg(p) = 1{,}109 \text{ (prime)}, \quad p(0) = 0, \quad p'(0) = 1.$$

Then:
1. **Exact algebraic cusp factorization in $\mathbb{Z}[i][z]$:**
   $$P'(z) = \bigl(2^{32} z - (2429494109 + 568929287\,i)\bigr)^{12}\, Q(z), \qquad \deg(Q) = 1{,}096.$$
2. **Complete critical-point accounting:** All $1{,}096$ roots of $Q$ are simple and uniquely enclosed by pairwise-disjoint exact dyadic discs $D(z_j, r_j)$ ($r_j \le 2^{-523}$) inside $|w| \le 95/100$ (pairwise separation $\ge 3.976 \times 10^{-3}$, `892x` wider than degree `1,231`). Together with $c_{\mathrm{tip}}$ (multiplicity $12$), this accounts for $1{,}096 + 12 = 1{,}108 = \deg(P) - 1$ critical points.
3. **Unconditionally certified global Smale bound:**
   $$\min_{p'(\zeta) = 0} \left|\frac{p(\zeta)}{\zeta}\right| = \min_{P'(c) = 0} \left|\frac{P(c) - P(a)}{(c - a)\, P'(a)}\right| \in \bigl[\,1.0000034454132673255664314,\;\; 1.0000034454132673255664315\,\bigr] > 1$$
   (attained at simple root `#1087`), with exact cusp ratio in `[1.0000034463840340507377994, 1.0000034463840340507377995]` and global maximum $\le 1.00000347$.

By cusp unfolding ($c_{\mathrm{tip}} \mapsto c_{\mathrm{tip}} + \varepsilon e^{2\pi i k/12}$) and standard leading-term perturbation ($\delta u^n$), explicit counterexamples with exclusively simple critical points also exist at exact degree `1,109` and for every degree $n \ge 1{,}109$.

---

## Comparison with Previous World Records

| Metric | Adamczewski & Colbrook (Oct 2026) | Besevic (`7,299`, Nov 24) | Besevic (`2,799`, Nov 25) | Besevic (`2,419`, Nov 27) | Charalambides & Han (`1,231`, Nov 2026) | **This Work (Nov 28, 2026)** |
|---|---|---|---|---|---|---|
| **Exact Degree $d$** | `29,984` | `7,299` | `2,799` | `2,419` | `1,231` | **`1,109`** (`-122` vs `1,231`; `27.04x` vs `29,984`) |
| **Certified $\min \lvert p(\zeta)/\zeta \rvert$** | `1.000000496` | `1.000027197` | `1.000252081` | `1.000007686` | `1.000000056` | **`1.0000034454132673255664314`** (`62x` margin of `1,231`) |
| **Min Root Separation** | — | — | — | `3.15e-4` | `4.46e-6` | **`3.976e-3`** (`892x` wider than `1,231`) |
| **Certification Engine** | — | Custom BigInt | `pandroots 0.31.0` | `pandroots 0.31.0` | — | **Exact $\mathbb{Z}[i][z]$ + `pandroots 0.31.0` + `BigInt`** |
| **Wall Time** | — | `413.7 s` | `10.43 s` | `8.95 s` | — | **`2.35 s`** (6 threads) |

---

## Key Theoretical & Algorithmic Innovations

1. **Exact High-Multiplicity Cusp Coalescence ($m_{\mathrm{tip}} = 12$) on the `ellip85` Lineage:**
   Built directly upon the elliptical Pac-Man conformal geometry (`ellip85`, $J_{\mathrm{EQ}} = 4{,}264.8$) of [`smale-deg2419`](https://doi.org/10.5281/zenodo.24583377), coalescing $12$ upper-jaw critical points into a single exact dyadic branch point $c_{\mathrm{tip}}$ breaks cleanly through the $\sim 1{,}228$--$1{,}231$ simple-root minimax floor by $122$ degrees while making every remaining critical point well separated ($\ge 3.976 \times 10^{-3}$).
2. **MST–Gauss–Legendre Adjoint Minimax IPM + Tangent Predictor–Corrector Continuation:**
   Fine-quadrature ($h_{\mathrm{sub}} = 0.005$, verified to $5.88 \times 10^{-11}$ against $h_{\mathrm{sub}} = 0.002$) reverse-mode adjoint optimization coupled with Riemannian tangent extrapolation along the curved equioscillating manifold (`scripts/newton_mult.py`) pinpoints the sharp floor at prime degree `1,109` (`deg = 1,108` plateaus at `~0.9999982 < 1`).
3. **Compact Coefficient-Rounded Algebraic Synthesis & Zero-Float Machine Certification:**
   Rounding monic coefficients of $Q(z)$ to `1,400` bits keeps `max_coeff_bits = 3,587` (`2.2 MB` `.gpoly`) while preserving the exact $\mathbb{Z}[i][z]$ cusp factorization. [`src/bin/certify_smale.rs`](src/bin/certify_smale.rs) certifies all `1,108` critical points in `2.35 s` (`0.019 s` Stage 0 exact factorization + `1.90 s` Stage 1 `pandroots 0.31.0` + `0.38 s` Stage 2 exact `BigInt` Smale enclosures), cross-checked by [`verify_independent.py`](verify_independent.py) (exact Python `int` cusp inequality + 600-digit `mpmath` audit: `max |Q/Q'| = 5.0299e-488`, `sep >= 0.0039763`, `75.82 s`, 100% PASS).

---

## Reproducing the Proof

```bash
# 1. Full 100% exact Rust machine certification (zero float assumptions, ~2.4s on 6 threads)
cargo run --release --bin certify_smale -- data/champion_deg1109.gpoly data/champion_deg1109.seeds 6

# 2. Completely independent exact-integer + 600-digit Python mpmath audit
python3 verify_independent.py data/champion_deg1109.gpoly data/champion_deg1109.seeds --dps 600
```

## Artifact Checksums (SHA-256)

| File | Size | SHA-256 |
|---|---|---|
| `data/champion_deg1109.gpoly` | `2.2 MB` | `5af4bd53d1289e399ef21b4c5afa47bc6fa949e4b4752a7c6254b4f302f2d823` |
| `data/champion_deg1109.seeds` | `52 KB` | `ef300ccaf9290dfc2e8d087549c1715a9a72dcc73a0aad4cbe72f0a4b8ac3f6d` |
| `data/champion_deg1109.state` | `55 KB` | `d7cb2e6417cb8f81ccf9ff9bc8a028ba7643b0a131094aab508724464588df5e` |

## License

MIT License. See [`LICENSE`](LICENSE).
