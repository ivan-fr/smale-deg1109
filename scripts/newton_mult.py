#!/usr/bin/env python3
"""
Exact Multiplicity-Aware Full-Jacobian Sequential Minimax QP (IPM Simplex-QP + Damped SOC)
for Smale's Mean Value Conjecture:
    f'(z) = prod_{j=0}^{M-1} ((z - s_j) / (u - s_j))^{m_j},   sum m_j = deg - 1.
Supports automatic coalescence (merging colliding critical points into exact higher multiplicity).
"""
import argparse
import os
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.csgraph import minimum_spanning_tree

_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
GL_T = 0.5 * (_GL_X + 1.0)
GL_W = 0.5 * _GL_W


def load_state(path):
    u = None
    s_list = []
    m_list = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            z = complex(float(parts[0]), float(parts[1]))
            if u is None:
                u = z
            else:
                s_list.append(z)
                m_list.append(int(parts[2]) if len(parts) >= 3 else 1)
    return u, np.array(s_list, dtype=np.complex128), np.array(m_list, dtype=np.int64)


def save_state(path, u, s, m, min_r):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    deg = int(np.sum(m)) + 1
    with open(path, "w") as f:
        f.write(f"# deg={deg} distinct={len(s)} max_mult={int(np.max(m))} min_r={min_r:.15f}\n")
        f.write(f"{u.real:.17e} {u.imag:.17e}\n")
        for z, mj in zip(s, m):
            f.write(f"{z.real:.17e} {z.imag:.17e} {int(mj)}\n")


def merge_close(s, m, merge_tol):
    """Iteratively merge pairs closer than merge_tol into weighted barycenter."""
    if merge_tol <= 0.0:
        return s, m, 0
    s = s.copy()
    m = m.copy()
    merged = 0
    while len(s) > 1:
        diff = np.abs(s[:, None] - s[None, :])
        np.fill_diagonal(diff, 1e9)
        idx = int(np.argmin(diff))
        i, j = divmod(idx, len(s))
        if diff[i, j] >= merge_tol:
            break
        if i > j:
            i, j = j, i
        mi, mj = int(m[i]), int(m[j])
        s[i] = (mi * s[i] + mj * s[j]) / (mi + mj)
        m[i] = mi + mj
        s = np.delete(s, j)
        m = np.delete(m, j)
        merged += 1
    return s, m, merged


def build_mst(u, s):
    pts = np.empty(len(s) + 1, dtype=np.complex128)
    pts[0] = u
    pts[1:] = s
    n = len(pts)
    dist = np.abs(pts[:, None] - pts[None, :])
    mst = minimum_spanning_tree(dist)
    coo = mst.tocoo()
    adj = [[] for _ in range(n)]
    for r, c in zip(coo.row, coo.col):
        adj[r].append(c)
        adj[c].append(r)
    visited = np.zeros(n, dtype=bool)
    visited[0] = True
    queue = [0]
    edges = []
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        for nxt in adj[cur]:
            if not visited[nxt]:
                visited[nxt] = True
                edges.append((cur, nxt))
                queue.append(nxt)
    return pts, edges


def eval_ratios_and_jac(u, s, m, h_sub=0.015, need_jac=True):
    M = len(s)
    mf = m.astype(np.float64)
    pts, edges = build_mst(u, s)
    u_minus_s = u - s
    log_u_sum = np.sum(mf * np.log(u_minus_s))

    a_idx = np.array([e[0] for e in edges], dtype=np.int32)
    b_idx = np.array([e[1] for e in edges], dtype=np.int32)
    p_a = pts[a_idx]
    p_b = pts[b_idx]
    dv = p_b - p_a
    lengths = np.abs(dv)
    n_subs = np.minimum(64, np.maximum(1, np.ceil(lengths / h_sub).astype(np.int32)))

    n_edges = len(edges)
    edge_offsets = np.zeros(n_edges + 1, dtype=np.int32)
    edge_offsets[1:] = np.cumsum(n_subs * 8)
    total_q = int(edge_offsets[-1])

    z_all = np.empty(total_q, dtype=np.complex128)
    w_all = np.empty(total_q, dtype=np.complex128)
    edge_of_q = np.empty(total_q, dtype=np.int32)

    pos = 0
    for e in range(n_edges):
        ns = int(n_subs[e])
        step = dv[e] / ns
        starts = p_a[e] + step * np.arange(ns, dtype=np.float64)
        zq = (starts[:, None] + step * GL_T[None, :]).ravel()
        wq = np.tile(step * GL_W, ns)
        cnt = ns * 8
        z_all[pos : pos + cnt] = zq
        w_all[pos : pos + cnt] = wq
        edge_of_q[pos : pos + cnt] = e
        pos += cnt

    wfp = np.empty(total_q, dtype=np.complex128)
    chunk = 1024
    if need_jac:
        E_mat = np.zeros((n_edges, M), dtype=np.complex128)

    for start in range(0, total_q, chunk):
        end = min(start + chunk, total_q)
        zc = z_all[start:end]
        diff = zc[:, None] - s[None, :]  # (C, M)
        log_fp = np.sum(np.log(diff) * mf[None, :], axis=1) - log_u_sum
        if np.any(log_fp.real > 600.0):
            return None, None, None
        fp = np.exp(log_fp)
        wfp_c = w_all[start:end] * fp
        wfp[start:end] = wfp_c
        if need_jac:
            inv_term = wfp_c[:, None] / diff
            e_ids = edge_of_q[start:end]
            uniq_e, idx_start = np.unique(e_ids, return_index=True)
            seg_sums = np.add.reduceat(inv_term, idx_start, axis=0)
            E_mat[uniq_e] += seg_sums

    edge_F = np.add.reduceat(wfp, edge_offsets[:-1])
    F_node = np.zeros(M + 1, dtype=np.complex128)
    for e in range(n_edges):
        F_node[b_idx[e]] = F_node[a_idx[e]] + edge_F[e]

    F = F_node[1:]
    R = F / (s - u)
    abs_R = np.abs(R)
    if np.any(~np.isfinite(abs_R)) or np.any(abs_R <= 0.0):
        return None, None, None
    logR = np.log(abs_R)

    if not need_jac:
        return logR, abs_R, None

    P_node = np.zeros((M + 1, M), dtype=np.complex128)
    for e in range(n_edges):
        P_node[b_idx[e]] = P_node[a_idx[e]] + E_mat[e]
    P = P_node[1:]  # (M, M)

    inv_us = 1.0 / u_minus_s  # (M,)
    # d(log R_i)/d(s_k) = (m_k + delta_{ik}) / (u - s_k) - m_k * P_{i, k} / F_i
    dlogR_ds = (mf * inv_us)[None, :] - (P * mf[None, :]) / F[:, None]
    dlogR_ds[np.arange(M), np.arange(M)] += inv_us

    # d(log R_i)/d(u) = -1/F_i - sum_k m_k/(u - s_k) - 1/(u - s_i)
    sum_m_inv_us = np.sum(mf * inv_us)
    dlogR_du = -1.0 / F - sum_m_inv_us - inv_us

    J = np.empty((M, 2 * M + 2), dtype=np.float64)
    J[:, 0 : 2 * M : 2] = dlogR_ds.real
    J[:, 1 : 2 * M : 2] = -dlogR_ds.imag
    J[:, 2 * M] = dlogR_du.real
    J[:, 2 * M + 1] = -dlogR_du.imag
    return logR, abs_R, J


def solve_simplex_qp_ipm(G, c, max_iter=60, tol=1e-11):
    d = len(c)
    ones = np.ones(d, dtype=np.float64)
    g_scale = max(1e-12, float(np.median(np.diag(G))))
    Gn = G / g_scale
    cn = c / g_scale

    mu = np.full(d, 1.0 / d, dtype=np.float64)
    g0 = Gn @ mu + cn
    tau = float(np.min(g0) - 1.0)
    s = np.maximum(g0 - tau, 1.0)

    reg = max(1e-14, 1e-13 * float(np.max(np.diag(Gn))))
    err = 1.0

    for _ in range(max_iter):
        r_d = Gn @ mu + cn - tau * ones - s
        r_p = float(np.sum(mu) - 1.0)
        eta = float(np.dot(mu, s) / d)
        err = max(float(np.max(np.abs(r_d))), abs(r_p), eta)
        if err < tol:
            break

        ratio = np.minimum(s / mu, 1e14)
        H = Gn.copy()
        H[np.diag_indices(d)] += ratio + reg
        try:
            cf = cho_factor(H, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            reg = max(reg * 100.0, 1e-10)
            H[np.diag_indices(d)] += reg
            cf = cho_factor(H, lower=True, check_finite=False)

        v1 = cho_solve(cf, ones, check_finite=False)
        denom = float(np.sum(v1))

        r_c_aff = mu * s
        rhs_aff = -r_d - r_c_aff / mu
        vb_aff = cho_solve(cf, rhs_aff, check_finite=False)
        dtau_aff = (-r_p - float(np.sum(vb_aff))) / denom
        dmu_aff = vb_aff + dtau_aff * v1
        ds_aff = -(r_c_aff + s * dmu_aff) / mu

        neg_mu = dmu_aff < 0
        alpha_p_aff = min(1.0, float(np.min(-mu[neg_mu] / dmu_aff[neg_mu]))) if np.any(neg_mu) else 1.0
        neg_s = ds_aff < 0
        alpha_d_aff = min(1.0, float(np.min(-s[neg_s] / ds_aff[neg_s]))) if np.any(neg_s) else 1.0

        eta_aff = float(np.dot(mu + alpha_p_aff * dmu_aff, s + alpha_d_aff * ds_aff) / d)
        sigma = min(0.5, max(1e-4, (eta_aff / max(eta, 1e-30)) ** 3))

        r_c = mu * s + dmu_aff * ds_aff - sigma * eta * ones
        rhs = -r_d - r_c / mu
        vb = cho_solve(cf, rhs, check_finite=False)
        dtau = (-r_p - float(np.sum(vb))) / denom
        dmu = vb + dtau * v1
        ds = -(r_c + s * dmu) / mu

        neg_mu = dmu < 0
        alpha_p = min(1.0, 0.995 * float(np.min(-mu[neg_mu] / dmu[neg_mu]))) if np.any(neg_mu) else 1.0
        neg_s = ds < 0
        alpha_d = min(1.0, 0.995 * float(np.min(-s[neg_s] / ds[neg_s]))) if np.any(neg_s) else 1.0

        mu = np.maximum(mu + alpha_p * dmu, 1e-18)
        tau += alpha_d * dtau
        s = np.maximum(s + alpha_d * ds, 1e-18)

    mu /= np.sum(mu)
    return mu, tau * g_scale, s * g_scale, err


def min_separation(u, s):
    diff = s[:, None] - s[None, :]
    np.fill_diagonal(diff, 1e9)
    return float(np.min(np.abs(diff))), float(np.min(np.abs(s - u)))


def verify_jacobian(u, s, m, h_sub=0.015):
    _, _, J = eval_ratios_and_jac(u, s, m, h_sub=h_sub, need_jac=True)
    M = len(s)
    eps = 1e-7
    idxs = sorted(set([0, M // 2, M - 1, int(np.argmax(m))]))
    max_err = 0.0
    for k in idxs:
        for part in (0, 1):
            sp, sm = s.copy(), s.copy()
            delta = eps if part == 0 else 1j * eps
            sp[k] += delta
            sm[k] -= delta
            lp, _, _ = eval_ratios_and_jac(u, sp, m, h_sub=h_sub, need_jac=False)
            lm, _, _ = eval_ratios_and_jac(u, sm, m, h_sub=h_sub, need_jac=False)
            fd = (lp - lm) / (2.0 * eps)
            an = J[:, 2 * k + part]
            rel = float(np.linalg.norm(fd - an) / max(1e-12, np.linalg.norm(an)))
            max_err = max(max_err, rel)
    for part in (0, 1):
        delta = eps if part == 0 else 1j * eps
        lp, _, _ = eval_ratios_and_jac(u + delta, s, m, h_sub=h_sub, need_jac=False)
        lm, _, _ = eval_ratios_and_jac(u - delta, s, m, h_sub=h_sub, need_jac=False)
        fd = (lp - lm) / (2.0 * eps)
        an = J[:, 2 * M + part]
        rel = float(np.linalg.norm(fd - an) / max(1e-12, np.linalg.norm(an)))
        max_err = max(max_err, rel)
    print(f"[JAC CHECK] max rel err vs central FD = {max_err:.3e} (checked mults {[int(m[k]) for k in idxs]})", flush=True)
    return max_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--u-scale", type=float, default=1.5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--soc-damp", type=float, default=1e-4)
    ap.add_argument("--h-sub", type=float, default=0.015)
    ap.add_argument("--merge-tol", type=float, default=5e-5, help="Auto-merge pairs closer than this")
    ap.add_argument("--sep-min", type=float, default=1e-9)
    ap.add_argument("--su-min", type=float, default=0.015)
    ap.add_argument("--max-step", type=float, default=0.05)
    ap.add_argument("--target", type=float, default=1.005)
    ap.add_argument("--verify-jac", action="store_true")
    args = ap.parse_args()

    u, s, m = load_state(args.inp)
    s, m, n_merged = merge_close(s, m, args.merge_tol)
    deg = int(np.sum(m)) + 1
    if n_merged > 0:
        print(f"[MERGE INIT] merged {n_merged} pairs -> distinct={len(s)}, max_mult={int(np.max(m))}, deg={deg}", flush=True)

    print(f"[INIT] deg={deg} distinct={len(s)} max_mult={int(np.max(m))} gamma={args.gamma} us={args.u_scale} lam={args.lam:.2e}", flush=True)

    if args.verify_jac:
        verify_jacobian(u, s, m, h_sub=args.h_sub)

    lam = args.lam
    t0 = time.time()
    logR, abs_R, J = eval_ratios_and_jac(u, s, m, h_sub=args.h_sub, need_jac=True)
    min_r = float(np.min(abs_R))
    best_min_r = min_r
    min_ss, min_su = min_separation(u, s)
    print(
        f"iter   0 | min_R={min_r:.9f} med={np.median(abs_R):.7f} max={np.max(abs_R):.6f} "
        f"| M={len(s)} m_max={int(np.max(m))} sep={min_ss:.2e} su={min_su:.3f} | t={time.time()-t0:.1f}s",
        flush=True,
    )

    stall = 0
    for it in range(1, args.iters + 1):
        t_it = time.time()
        M = len(s)
        su_dist = np.abs(s - u)
        # Scale down higher-multiplicity points slightly by 1/sqrt(m_k) so gradient norm stays balanced!
        sc_s = np.power(np.maximum(su_dist, 1e-4), args.gamma) / np.sqrt(m.astype(np.float64))
        sc = np.empty(2 * M + 2, dtype=np.float64)
        sc[0 : 2 * M : 2] = sc_s
        sc[1 : 2 * M : 2] = sc_s
        sc[2 * M] = args.u_scale * float(np.median(sc_s))
        sc[2 * M + 1] = args.u_scale * float(np.median(sc_s))

        Js = J * sc[None, :]
        G = Js @ Js.T

        lmin = float(np.min(logR))
        y_shift = logR - lmin

        mu, tau, s_slack, kkt_err = solve_simplex_qp_ipm(G, lam * y_shift, max_iter=60, tol=1e-11)
        dx_tilde = (Js.T @ mu) / lam
        dx = sc * dx_tilde

        pred_all = logR + J @ dx
        pred_gain = float(np.min(pred_all) - lmin)
        step_norm = float(np.linalg.norm(dx))
        step_inf = float(np.max(np.abs(dx)))
        kkt_grad = float(np.linalg.norm(Js.T @ mu))
        n_act = int(np.sum(mu > 1e-5))

        if step_inf > args.max_step or step_norm > 5.0 * args.max_step:
            scale_down = max(step_inf / args.max_step, step_norm / (5.0 * args.max_step))
            lam *= max(2.0, scale_down)
            mu, tau, s_slack, kkt_err = solve_simplex_qp_ipm(G, lam * y_shift, max_iter=60, tol=1e-11)
            dx_tilde = (Js.T @ mu) / lam
            dx = sc * dx_tilde
            pred_all = logR + J @ dx
            pred_gain = float(np.min(pred_all) - lmin)
            step_norm = float(np.linalg.norm(dx))
            step_inf = float(np.max(np.abs(dx)))
            kkt_grad = float(np.linalg.norm(Js.T @ mu))
            n_act = int(np.sum(mu > 1e-5))

        if pred_gain <= 1e-14:
            if kkt_grad > 1e-7 and lam < 1e13:
                lam *= 10.0
                stall += 1
                print(f"iter {it:3d} | IPM retry (pred={pred_gain:.2e}, kkt_err={kkt_err:.1e}, kkt={kkt_grad:.2e}) -> lam={lam:.2e}", flush=True)
                if stall >= 12:
                    break
                continue
            print(f"[STOP] pred_gain={pred_gain:.3e}, kkt_grad={kkt_grad:.3e} -> stationary!", flush=True)
            break

        ds = dx[0 : 2 * M : 2] + 1j * dx[1 : 2 * M : 2]
        du = complex(dx[2 * M], dx[2 * M + 1])

        cf_soc = None
        if args.soc_damp > 0.0:
            G_soc = G.copy()
            G_soc[np.diag_indices(M)] += args.soc_damp * float(np.median(np.diag(G)))
            try:
                cf_soc = cho_factor(G_soc, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                cf_soc = None

        accepted = False
        alpha = 1.0
        for bt in range(16):
            s_try = s + alpha * ds
            u_try = u + alpha * du
            mss, msu = min_separation(u_try, s_try)
            if mss < args.sep_min or msu < args.su_min:
                alpha *= 0.5
                continue
            lr_try, ar_try, _ = eval_ratios_and_jac(u_try, s_try, m, h_sub=args.h_sub, need_jac=False)
            if lr_try is None:
                alpha *= 0.5
                continue
            new_lmin = float(np.min(lr_try))
            act_gain = new_lmin - lmin

            if act_gain > 0.35 * alpha * pred_gain:
                s, u, logR, abs_R = s_try, u_try, lr_try, ar_try
                accepted = True
                break

            if cf_soc is not None and bt <= 4:
                target_lvl = lmin + alpha * pred_gain
                res = np.maximum(target_lvl - lr_try, -0.05)
                dx2 = sc * (Js.T @ cho_solve(cf_soc, res, check_finite=False))
                if float(np.max(np.abs(dx2))) < 2.0 * args.max_step:
                    ds2 = dx2[0 : 2 * M : 2] + 1j * dx2[1 : 2 * M : 2]
                    du2 = complex(dx2[2 * M], dx2[2 * M + 1])
                    s_soc, u_soc = s_try + ds2, u_try + du2
                    mss2, msu2 = min_separation(u_soc, s_soc)
                    if mss2 >= args.sep_min and msu2 >= args.su_min:
                        lr_soc, ar_soc, _ = eval_ratios_and_jac(u_soc, s_soc, m, h_sub=args.h_sub, need_jac=False)
                        if lr_soc is not None:
                            soc_gain = float(np.min(lr_soc)) - lmin
                            if soc_gain > max(act_gain, 0.05 * alpha * pred_gain):
                                s, u, logR, abs_R = s_soc, u_soc, lr_soc, ar_soc
                                act_gain = soc_gain
                                accepted = True
                                break

            if act_gain > 0.05 * alpha * pred_gain or (bt >= 8 and act_gain > 1e-11):
                s, u, logR, abs_R = s_try, u_try, lr_try, ar_try
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            lam *= 4.0
            stall += 1
            print(f"iter {it:3d} | REJECTED (pred={pred_gain:.2e}, step_inf={step_inf:.2e}) -> lam={lam:.2e}", flush=True)
            if stall >= 8 or lam > 1e14:
                break
            continue

        stall = 0
        ratio_gain = act_gain / max(1e-16, alpha * pred_gain)
        if alpha == 1.0 and ratio_gain > 0.55:
            lam = max(1e-3, lam * 0.5)
        elif alpha == 1.0 and ratio_gain > 0.12:
            lam = max(1e-3, lam * 0.75)
        elif alpha < 0.25:
            lam *= 2.5
        elif alpha < 0.5:
            lam *= 1.5

        # Auto-merge any newly colliding pair!
        s_new, m_new, nm = merge_close(s, m, args.merge_tol)
        if nm > 0:
            s, m = s_new, m_new
            logR, abs_R, J = eval_ratios_and_jac(u, s, m, h_sub=args.h_sub, need_jac=True)
            lam = min(lam, 1.0)
            print(f"  [AUTO-MERGE] merged {nm} pair(s) -> M={len(s)}, max_mult={int(np.max(m))}, min_R={np.min(abs_R):.9f}", flush=True)
        else:
            logR, abs_R, J = eval_ratios_and_jac(u, s, m, h_sub=args.h_sub, need_jac=True)

        min_r = float(np.min(abs_R))
        med_r = float(np.median(abs_R))
        max_r = float(np.max(abs_R))
        min_ss, min_su = min_separation(u, s)
        n_tight = int(np.sum(abs_R <= min_r + 1e-4))
        dt_it = time.time() - t_it

        if min_r > best_min_r:
            best_min_r = min_r
            save_state(args.out, u, s, m, min_r)

        print(
            f"iter {it:3d} | min_R={min_r:.9f} (+{act_gain:.2e}, pred={pred_gain:.2e}, a={alpha:.3f}) "
            f"| med={med_r:.7f} max={max_r:.5f} | M={len(s)} m_max={int(np.max(m))} "
            f"| kkt={kkt_grad:.2e} lam={lam:.1e} sep={min_ss:.1e} su={min_su:.3f} | {dt_it:.2f}s",
            flush=True,
        )

        if min_r >= args.target:
            print(f"[TARGET REACHED] min_R={min_r:.9f} >= {args.target}!", flush=True)
            break

    print(f"[DONE] best min_R={best_min_r:.9f} saved to {args.out} (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
