#!/usr/bin/env python3
"""
Compact Exact Gaussian-Integer Polynomial Constructor & 600-digit mpmath Pre-Verifier
for Smale Counterexamples with Optional Exact High-Multiplicity Cusp.

Constructs a compact Gaussian-integer polynomial P(z) in Z[i][z] with exact factorization:
    P'(z) = L * (2^{B_c} z - C_tip)^{m_tip} * Q(z)   in Z[i][z]
by:
  1. Rounding anchor a = u and cusp c_tip to exact B_c-bit dyadic rationals (default B_c=32).
  2. Computing the monic polynomial q(z) = prod_{j=0}^{M-2} (z - s_j) in high-precision mpmath,
     and rounding its coefficients to exact B_q-bit integers:
         Q(z) = round(2^{B_q} * q(z))  in Z[i][z]
     (with B_q ~ 1400 bits, perturbation to every root of Q is < 10^{-100} while keeping
     every coefficient of P(z) super compact: ~3,300 bits instead of ~32,000 bits!).
  3. Multiplying D(z) = (2^{B_c} z - C_tip)^{m_tip} * Q(z) in exact Python int.
  4. Integrating P(z) = L * integral_0^z D(t) dt in exact Python int (where L = lcm(1..deg),
     reduced by gcd with P so P'(z) = (L/g) * (2^{B_c} z - C_tip)^{m_tip} * Q(z) STILL holds!).
  5. Verifying ALL M distinct critical points in 600-digit mpmath directly from P(z).
"""
import argparse
import math
import os
import sys
import time
import numpy as np
import mpmath as mp

sys.set_int_max_str_digits(0)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newton_mult import load_state


def poly_mul_exact(A, B):
    na, nb = len(A), len(B)
    if min(na, nb) <= 32:
        out_re = [0] * (na + nb - 1)
        out_im = [0] * (na + nb - 1)
        for i, (ar, ai) in enumerate(A):
            for j, (br, bi) in enumerate(B):
                out_re[i + j] += ar * br - ai * bi
                out_im[i + j] += ar * bi + ai * br
        return list(zip(out_re, out_im))
    m = max(na, nb) // 2
    A0, A1 = A[:m], A[m:]
    B0, B1 = B[:m], B[m:]
    Z0 = poly_mul_exact(A0, B0)
    Z2 = poly_mul_exact(A1, B1)
    la = max(len(A0), len(A1))
    As = [((A0[i][0] if i < len(A0) else 0) + (A1[i][0] if i < len(A1) else 0),
           (A0[i][1] if i < len(A0) else 0) + (A1[i][1] if i < len(A1) else 0)) for i in range(la)]
    lb = max(len(B0), len(B1))
    Bs = [((B0[i][0] if i < len(B0) else 0) + (B1[i][0] if i < len(B1) else 0),
           (B0[i][1] if i < len(B0) else 0) + (B1[i][1] if i < len(B1) else 0)) for i in range(lb)]
    Z1 = poly_mul_exact(As, Bs)
    out_re = [0] * (na + nb - 1)
    out_im = [0] * (na + nb - 1)
    for i, (r, im) in enumerate(Z0):
        out_re[i] += r; out_im[i] += im
        if i + m < len(out_re):
            out_re[i + m] -= r; out_im[i + m] -= im
    for i, (r, im) in enumerate(Z2):
        if i + 2 * m < len(out_re):
            out_re[i + 2 * m] += r; out_im[i + 2 * m] += im
        if i + m < len(out_re):
            out_re[i + m] -= r; out_im[i + m] -= im
    for i, (r, im) in enumerate(Z1):
        if i + m < len(out_re):
            out_re[i + m] += r; out_im[i + m] += im
    return list(zip(out_re, out_im))


def mp_product_tree(roots):
    if len(roots) == 1:
        return [-roots[0], mp.mpc(1)]
    mid = len(roots) // 2
    A = mp_product_tree(roots[:mid])
    B = mp_product_tree(roots[mid:])
    na, nb = len(A), len(B)
    out = [mp.mpc(0)] * (na + nb - 1)
    for i in range(na):
        ai = A[i]
        for j in range(nb):
            out[i + j] += ai * B[j]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--cusp-bits", type=int, default=32, help="Dyadic bits B_c for anchor a and cusp c_tip")
    ap.add_argument("--coeff-bits", type=int, default=1400, help="Dyadic bits B_q for coefficients of Q(z)")
    ap.add_argument("--dps", type=int, default=650, help="mpmath decimal precision")
    args = ap.parse_args()

    t0 = time.time()
    u, s, m = load_state(args.inp)
    deg = int(np.sum(m)) + 1
    Bc = args.cusp_bits
    Bq = args.coeff_bits
    scale_c = 1 << Bc

    cusp_idxs = [i for i, mi in enumerate(m) if mi > 1]
    assert len(cusp_idxs) <= 1, f"Expected at most 1 high-multiplicity cusp, got {cusp_idxs}"
    if len(cusp_idxs) == 1:
        ci = cusp_idxs[0]
        m_tip = int(m[ci])
        c_tip_f = s[ci]
        simple_s = [s[i] for i in range(len(s)) if i != ci]
    else:
        m_tip = 0
        c_tip_f = 0.0 + 0.0j
        simple_s = list(s)

    a_re = int(round(u.real * scale_c))
    a_im = int(round(u.imag * scale_c))
    c_re = int(round(c_tip_f.real * scale_c))
    c_im = int(round(c_tip_f.imag * scale_c))

    print(f"[BUILD] deg={deg}, simple={len(simple_s)}, m_tip={m_tip}, B_c={Bc}, B_q={Bq}", flush=True)

    mp.mp.dps = args.dps
    roots_mp = [mp.mpc(float(z.real), float(z.imag)) for z in simple_s]
    q_monic = mp_product_tree(roots_mp)
    assert len(q_monic) == len(simple_s) + 1

    scale_q = mp.mpf(1 << Bq)
    Q = [(int(mp.nint(c.real * scale_q)), int(mp.nint(c.imag * scale_q))) for c in q_monic]
    # Exact leading coeff of Q is (2^{Bq}, 0)
    assert Q[-1] == (1 << Bq, 0)

    if m_tip > 0:
        cusp_lin = [(-c_re, -c_im), (scale_c, 0)]
        cusp_pow = [(1, 0)]
        for _ in range(m_tip):
            cusp_pow = poly_mul_exact(cusp_pow, cusp_lin)
        D = poly_mul_exact(cusp_pow, Q)
    else:
        D = Q
    assert len(D) == deg

    L = 1
    for k in range(1, deg + 1):
        L = math.lcm(L, k)
    P = [(0, 0)]
    for k in range(1, deg + 1):
        mult = L // k
        P.append((D[k - 1][0] * mult, D[k - 1][1] * mult))
    assert len(P) == deg + 1

    # Reduce by any gcd dividing both L and all coefficients of P (preserves Z[i][z] factorization!)
    g = L
    for r, im in P:
        g = math.gcd(g, math.gcd(abs(r), abs(im)))
        if g == 1:
            break
    if g > 1:
        P = [(r // g, im // g) for (r, im) in P]
        L //= g

    max_bits = max(max(abs(r).bit_length(), abs(im).bit_length()) for r, im in P)
    print(f"[POLY] Built compact P(z) in {time.time()-t0:.2f}s | max_coeff_bits={max_bits} (~{int(max_bits*0.301)} dec digits)", flush=True)

    # Full high-precision verification of ALL critical points
    t1 = time.time()
    P_mp = [mp.mpc(r, im) for (r, im) in P]
    Q_mp = [mp.mpc(r, im) for (r, im) in Q]
    a_mp = mp.mpc(a_re, a_im) / mp.mpf(scale_c)

    def horner_01(coeffs, z):
        p = coeffs[-1]
        dp = mp.mpc(0)
        for k in range(len(coeffs) - 2, -1, -1):
            dp = dp * z + p
            p = p * z + coeffs[k]
        return p, dp

    pa, dpa = horner_01(P_mp, a_mp)
    abs_dpa = abs(dpa)
    worst_r = mp.mpf("1e9")
    worst_idx = -1
    max_r = mp.mpf(0)

    refined_seeds = []
    for idx, z0 in enumerate(roots_mp):
        z = z0
        # roots_mp are already accurate to ~1e-100+ of Q(z) because B_q >= 1400; 1 Newton polish suffices!
        qv, dqv = horner_01(Q_mp, z)
        step = qv / dqv
        z -= step
        if abs(step) > mp.mpf("1e-200"):
            for _ in range(4):
                qv, dqv = horner_01(Q_mp, z)
                step = qv / dqv
                z -= step
                if abs(step) < mp.mpf("1e-400"):
                    break
        refined_seeds.append(z)
        pz, dpz = horner_01(P_mp, z)
        assert abs(dpz) < abs_dpa * mp.mpf("1e-250"), f"P'(z_{idx}) not zero! |dp|={float(abs(dpz))}"
        r = abs(pz - pa) / (abs(z - a_mp) * abs_dpa)
        if r < worst_r:
            worst_r = r
            worst_idx = idx
        if r > max_r:
            max_r = r

    cusp_r = None
    if m_tip > 0:
        c_mp = mp.mpc(c_re, c_im) / mp.mpf(scale_c)
        pc, dpc = horner_01(P_mp, c_mp)
        assert abs(dpc) < abs_dpa * mp.mpf("1e-300")
        cusp_r = abs(pc - pa) / (abs(c_mp - a_mp) * abs_dpa)
        if cusp_r < worst_r:
            worst_r = cusp_r
            worst_idx = len(refined_seeds)
        if cusp_r > max_r:
            max_r = cusp_r

    print(
        f"[MP{args.dps}] Verified ALL {len(refined_seeds) + int(m_tip > 0)} distinct critical points (sum mult={deg-1}) in {time.time()-t1:.2f}s:",
        flush=True,
    )
    print(f"  Global min R = {mp.nstr(worst_r, 30)} (idx={worst_idx})", flush=True)
    if cusp_r is not None:
        print(f"  Cusp   R     = {mp.nstr(cusp_r, 30)} (mult={m_tip})", flush=True)
    print(f"  Global max R = {mp.nstr(max_r, 12)}", flush=True)

    if worst_r <= mp.mpf(1):
        print("  [FAIL] Global min R <= 1! Do not certify.", flush=True)
        sys.exit(1)

    gpoly_path = args.out_prefix + ".gpoly"
    seeds_path = args.out_prefix + ".seeds"
    with open(gpoly_path, "w") as f:
        if m_tip > 0:
            f.write(f"{deg} {a_re} {a_im} {Bc} {m_tip} {c_re} {c_im} {Bc}\n")
        else:
            f.write(f"{deg} {a_re} {a_im} {Bc}\n")
        for r, im in P:
            f.write(f"{r} {im}\n")

    with open(seeds_path, "w") as f:
        f.write(f"{len(refined_seeds)}\n")
        for z in refined_seeds:
            f.write(f"{float(z.real):.17e} {float(z.imag):.17e}\n")

    print(f"[SAVED] {gpoly_path} and {seeds_path} (margin = +{mp.nstr(worst_r - 1, 8)})!", flush=True)


if __name__ == "__main__":
    main()
