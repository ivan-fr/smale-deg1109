//! Direct Critical-Point MST-Gauss-Legendre Exact-Adjoint Minimax Optimizer
//! for Smale's Mean Value Conjecture.
//!
//! Works directly in the space of critical points (s_1, ..., s_d) and base u,
//! with ZERO root-finding, ZERO Arnoldi basis, and ZERO floating-point overflow.
//! Computes exact Wirtinger adjoint gradients across all 2d+2 variables in parallel.

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    #[inline] fn new(re: f64, im: f64) -> Self { Self { re, im } }
    #[inline] fn zero() -> Self { Self { re: 0.0, im: 0.0 } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline] fn mul(self, o: Self) -> Self {
        Self::new(
            self.re.mul_add(o.re, -self.im * o.im),
            self.re.mul_add(o.im, self.im * o.re),
        )
    }
    #[inline] fn scale(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
    #[inline] fn conj(self) -> Self { Self::new(self.re, -self.im) }
    #[inline] fn norm_sqr(self) -> f64 { self.re.mul_add(self.re, self.im * self.im) }
    #[inline] fn abs(self) -> f64 { self.norm_sqr().sqrt() }
    #[inline] fn inv(self) -> Self {
        let ns = self.norm_sqr();
        Self::new(self.re / ns, -self.im / ns)
    }
    #[inline] fn div(self, o: Self) -> Self { self.mul(o.inv()) }
    #[inline] fn ln(self) -> Self {
        Self::new(0.5 * self.norm_sqr().ln(), self.im.atan2(self.re))
    }
    #[inline] fn exp(self) -> Self {
        let er = self.re.exp();
        Self::new(er * self.im.cos(), er * self.im.sin())
    }
}

// 8-point Gauss-Legendre nodes & weights on [0, 1]
const GL8_T: [f64; 8] = [
    0.019855071751231884,
    0.10166676129318663,
    0.23723379504183551,
    0.4082826787521751,
    0.5917173212478249,
    0.7627662049581645,
    0.8983332387068134,
    0.9801449282487681,
];
const GL8_W: [f64; 8] = [
    0.05061426814518813,
    0.11119051722668724,
    0.15685332293894364,
    0.181341891689181,
    0.181341891689181,
    0.15685332293894364,
    0.11119051722668724,
    0.05061426814518813,
];

/// Prim's MST rooted at node 0 (= base u), nodes 1..=d = critical points s_0..s_{d-1}.
/// Returns directed tree edges in BFS/parent-before-child order: (parent, child, dist).
fn build_mst(u: C, s: &[C]) -> Vec<(usize, usize, f64)> {
    let n = s.len() + 1;
    let mut pts = Vec::with_capacity(n);
    pts.push(u);
    pts.extend_from_slice(s);

    let mut in_tree = vec![false; n];
    let mut min_dist2 = vec![f64::INFINITY; n];
    let mut parent = vec![0usize; n];
    in_tree[0] = true;
    for j in 1..n {
        min_dist2[j] = pts[j].sub(pts[0]).norm_sqr();
        parent[j] = 0;
    }

    let mut edges = Vec::with_capacity(n - 1);
    for _ in 1..n {
        let mut best_v = 0usize;
        let mut best_d2 = f64::INFINITY;
        for j in 1..n {
            if !in_tree[j] && min_dist2[j] < best_d2 {
                best_d2 = min_dist2[j];
                best_v = j;
            }
        }
        in_tree[best_v] = true;
        edges.push((parent[best_v], best_v, best_d2.sqrt()));
        let pv = pts[best_v];
        for j in 1..n {
            if !in_tree[j] {
                let d2 = pts[j].sub(pv).norm_sqr();
                if d2 < min_dist2[j] {
                    min_dist2[j] = d2;
                    parent[j] = best_v;
                }
            }
        }
    }
    edges
}

struct EvalResult {
    lse: f64,       // smooth min log|R| - rep_penalty (to MAXIMIZE)
    min_r: f64,     // true min |R_i|
    min_idx: usize,
    max_r: f64,
    med_r: f64,
    min_sep: f64,
    ratios: Vec<f64>,
    grad_s: Vec<C>, // ascent gradient d(obj)/ds_k (re, im)
    grad_u: C,      // ascent gradient d(obj)/du (re, im)
}

fn eval_and_grad(
    u: C,
    s: &[C],
    edges: &[(usize, usize, f64)],
    beta: f64,
    h_sub: f64,
    r_rep: f64,
    w_rep: f64,
    n_threads: usize,
    compute_grad: bool,
) -> EvalResult {
    let d = s.len();
    let mut pts = Vec::with_capacity(d + 1);
    pts.push(u);
    pts.extend_from_slice(s);

    // Build quadrature nodes along MST edges
    let mut all_z: Vec<C> = Vec::with_capacity(d * 9);
    let mut all_w: Vec<C> = Vec::with_capacity(d * 9);
    let mut edge_slices: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(edges.len());

    for &(a, b, len) in edges {
        let nsub = ((len / h_sub).ceil() as usize).max(1);
        let pa = pts[a];
        let pb = pts[b];
        let step = pb.sub(pa).scale(1.0 / (nsub as f64));
        let start = all_z.len();
        for sub in 0..nsub {
            let base = pa.add(step.scale(sub as f64));
            for q in 0..8 {
                all_z.push(base.add(step.scale(GL8_T[q])));
                all_w.push(step.scale(GL8_W[q]));
            }
        }
        edge_slices.push((a, b, start, nsub * 8));
    }

    let m = all_z.len();

    // log D(u) = sum log(u - s_j)
    let mut log_du = C::zero();
    for &sk in s {
        log_du = log_du.add(u.sub(sk).ln());
    }

    // Parallel forward pass: evaluate f'(z_q) = exp(sum log(z_q - s_j) - log D(u))
    let mut fp = vec![C::zero(); m];
    let chunk = (m + n_threads - 1) / n_threads;
    thread::scope(|scope| {
        for (tid, fp_chunk) in fp.chunks_mut(chunk).enumerate() {
            let z_start = tid * chunk;
            let z_slice = &all_z[z_start..z_start + fp_chunk.len()];
            scope.spawn(move || {
                for (local_i, &zq) in z_slice.iter().enumerate() {
                    let mut acc_re = -log_du.re;
                    let mut acc_im = -log_du.im;
                    for &sk in s {
                        let dr = zq.re - sk.re;
                        let di = zq.im - sk.im;
                        acc_re += 0.5 * (dr * dr + di * di).ln();
                        acc_im += di.atan2(dr);
                    }
                    let er = acc_re.exp();
                    fp_chunk[local_i] = C::new(er * acc_im.cos(), er * acc_im.sin());
                }
            });
        }
    });

    // Accumulate F[b] = F[a] + integral_edge f'(z) dz
    let mut f_val = vec![C::zero(); d + 1];
    for &(a, b, start, cnt) in &edge_slices {
        let mut seg = C::zero();
        for q in start..start + cnt {
            seg = seg.add(fp[q].mul(all_w[q]));
        }
        f_val[b] = f_val[a].add(seg);
    }

    // Compute ratios R_i = |F_i / (s_i - u)| and log|R_i|
    let mut ratios = vec![0.0f64; d];
    let mut log_r = vec![0.0f64; d];
    let mut min_r = f64::INFINITY;
    let mut min_idx = 0usize;
    let mut max_r = 0.0f64;
    let mut min_log_r = f64::INFINITY;
    for i in 0..d {
        let ri = f_val[i + 1].abs() / s[i].sub(u).abs();
        ratios[i] = ri;
        let lr = ri.ln();
        log_r[i] = lr;
        if ri < min_r {
            min_r = ri;
            min_idx = i;
        }
        if ri > max_r {
            max_r = ri;
        }
        if lr < min_log_r {
            min_log_r = lr;
        }
    }

    let mut sorted_r = ratios.clone();
    sorted_r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_r = sorted_r[d / 2];

    // LogSumExp smooth approximation to min_i log|R_i|
    let mut ex = vec![0.0f64; d];
    let mut sum_ex = 0.0f64;
    for i in 0..d {
        let e = (-beta * (log_r[i] - min_log_r)).exp();
        ex[i] = e;
        sum_ex += e;
    }
    let mut lse = min_log_r - sum_ex.ln() / beta;

    let mut grad_s = vec![C::zero(); d];
    let mut grad_u = C::zero();

    if compute_grad {
        let mut lam = vec![0.0f64; d];
        let inv_z = 1.0 / sum_ex;
        for i in 0..d {
            lam[i] = ex[i] * inv_z;
        }

        // Bottom-up subtree adjoint accumulation on MST
        let mut w_sub = vec![C::zero(); d + 1];
        for i in 0..d {
            w_sub[i + 1] = f_val[i + 1].inv().scale(lam[i]);
        }
        let mut edge_w = vec![C::zero(); edge_slices.len()];
        for e_idx in (0..edge_slices.len()).rev() {
            let (a, b, _, _) = edge_slices[e_idx];
            edge_w[e_idx] = w_sub[b];
            w_sub[a] = w_sub[a].add(w_sub[b]);
        }

        // Precompute alpha_q = W_{e(q)} * w_q * f'(z_q)
        let mut alpha = vec![C::zero(); m];
        for (e_idx, &(_, _, start, cnt)) in edge_slices.iter().enumerate() {
            let we = edge_w[e_idx];
            for q in start..start + cnt {
                alpha[q] = we.mul(all_w[q]).mul(fp[q]);
            }
        }

        // Parallel reverse pass: sum_q alpha_q / (z_q - s_k) for each k=0..d
        let s_chunk = (d + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (tid, gs_chunk) in grad_s.chunks_mut(s_chunk).enumerate() {
                let k_start = tid * s_chunk;
                let s_ref = s;
                let z_ref = &all_z;
                let a_ref = &alpha;
                let lam_ref = &lam;
                scope.spawn(move || {
                    for (loc, gs_out) in gs_chunk.iter_mut().enumerate() {
                        let k = k_start + loc;
                        let sk = s_ref[k];
                        let mut sum_re = 0.0f64;
                        let mut sum_im = 0.0f64;
                        for q in 0..m {
                            let dr = z_ref[q].re - sk.re;
                            let di = z_ref[q].im - sk.im;
                            let inv_ns = 1.0 / (dr * dr + di * di);
                            let ir = dr * inv_ns;
                            let ii = -di * inv_ns;
                            let ar = a_ref[q].re;
                            let ai = a_ref[q].im;
                            sum_re += ar * ir - ai * ii;
                            sum_im += ar * ii + ai * ir;
                        }
                        let term1 = u.sub(sk).inv().scale(1.0 + lam_ref[k]);
                        let dpsi = C::new(term1.re - sum_re, term1.im - sum_im);
                        *gs_out = dpsi.conj();
                    }
                });
            }
        });

        let mut dpsi_u = C::zero();
        for i in 0..d {
            dpsi_u = dpsi_u.sub(u.sub(s[i]).inv().scale(1.0 + lam[i]));
            dpsi_u = dpsi_u.sub(f_val[i + 1].inv().scale(lam[i]));
        }
        grad_u = dpsi_u.conj();
    }

    // Pairwise separation check & optional smooth repulsion barrier
    let mut min_sep2 = f64::INFINITY;
    let r_rep2 = r_rep * r_rep;
    for i in 0..d {
        let si = s[i];
        for j in (i + 1)..d {
            let dr = si.re - s[j].re;
            let di = si.im - s[j].im;
            let d2 = dr * dr + di * di;
            if d2 < min_sep2 {
                min_sep2 = d2;
            }
            if w_rep > 0.0 && d2 < r_rep2 {
                let dist = d2.sqrt().max(1e-12);
                let gap = r_rep - dist;
                lse -= w_rep * gap * gap;
                if compute_grad {
                    // Ascent gradient of -w_rep * (r_rep - dist)^2 is +2 * w_rep * (r_rep - dist) * (s_i - s_j)/dist
                    let fac = 2.0 * w_rep * gap / dist;
                    grad_s[i].re += fac * dr;
                    grad_s[i].im += fac * di;
                    grad_s[j].re -= fac * dr;
                    grad_s[j].im -= fac * di;
                }
            }
        }
    }

    EvalResult {
        lse,
        min_r,
        min_idx,
        max_r,
        med_r,
        min_sep: min_sep2.sqrt(),
        ratios,
        grad_s,
        grad_u,
    }
}

/// Simple text I/O: line 0 = "u_re u_im", lines 1..=d = "s_re s_im"
fn load_state(path: &str) -> (C, Vec<C>) {
    let f = File::open(path).expect("failed to open state file");
    let reader = BufReader::new(f);
    let mut pts = Vec::new();
    for line in reader.lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let mut it = t.split_whitespace();
        let re: f64 = it.next().unwrap().parse().unwrap();
        let im: f64 = it.next().unwrap().parse().unwrap();
        pts.push(C::new(re, im));
    }
    let u = pts[0];
    let s = pts[1..].to_vec();
    (u, s)
}

fn save_state(path: &str, u: C, s: &[C], min_r: f64) {
    let f = File::create(path).expect("failed to create state file");
    let mut w = BufWriter::new(f);
    writeln!(w, "# deg={} min_r={:.15}", s.len() + 1, min_r).unwrap();
    writeln!(w, "{:.17e} {:.17e}", u.re, u.im).unwrap();
    for &sk in s {
        writeln!(w, "{:.17e} {:.17e}", sk.re, sk.im).unwrap();
    }
}

/// Merge K pairs of close critical points (preferring close pairs with high slack ratio).
fn reduce_degree_merge(s: &[C], ratios: &[f64], drop_k: usize) -> Vec<C> {
    let mut cur = s.to_vec();
    let mut cur_r = ratios.to_vec();
    for _ in 0..drop_k {
        let d = cur.len();
        let min_r = cur_r.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best_score = f64::INFINITY;
        for i in 0..d {
            for j in (i + 1)..d {
                let dist = cur[i].sub(cur[j]).abs();
                let slack = (cur_r[i].min(cur_r[j]) - min_r).max(0.0);
                // Smaller distance and larger slack -> smaller score
                let score = dist / (1.0 + 150.0 * slack);
                if score < best_score {
                    best_score = score;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        let mid = cur[best_i].add(cur[best_j]).scale(0.5);
        let mid_r = 0.5 * (cur_r[best_i] + cur_r[best_j]);
        cur[best_i] = mid;
        cur_r[best_i] = mid_r;
        cur.swap_remove(best_j);
        cur_r.swap_remove(best_j);
    }
    cur
}

/// Smoothly drop K points by resampling along nearest-neighbor closed curve ordering
fn reduce_degree_drop_highest(s: &[C], ratios: &[f64], drop_k: usize) -> Vec<C> {
    let mut cur = s.to_vec();
    let mut cur_r = ratios.to_vec();
    for _ in 0..drop_k {
        let mut best_i = 0usize;
        let mut best_val = -1.0f64;
        for i in 0..cur.len() {
            if cur_r[i] > best_val {
                best_val = cur_r[i];
                best_i = i;
            }
        }
        cur.swap_remove(best_i);
        cur_r.swap_remove(best_i);
    }
    cur
}

/// Pack (s, u) into flat f64 vector of length 2*d + 2
fn pack(u: C, s: &[C]) -> Vec<f64> {
    let mut x = Vec::with_capacity(2 * s.len() + 2);
    for &sk in s {
        x.push(sk.re);
        x.push(sk.im);
    }
    x.push(u.re);
    x.push(u.im);
    x
}

fn unpack(x: &[f64]) -> (C, Vec<C>) {
    let d = (x.len() - 2) / 2;
    let mut s = Vec::with_capacity(d);
    for i in 0..d {
        s.push(C::new(x[2 * i], x[2 * i + 1]));
    }
    let u = C::new(x[2 * d], x[2 * d + 1]);
    (u, s)
}

fn pack_grad(gu: C, gs: &[C]) -> Vec<f64> {
    let mut g = Vec::with_capacity(2 * gs.len() + 2);
    for &gk in gs {
        g.push(gk.re);
        g.push(gk.im);
    }
    g.push(gu.re);
    g.push(gu.im);
    g
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// L-BFGS ascent on smooth LSE objective with periodic MST refresh and beta continuation.
fn optimize_at_degree(
    mut u: C,
    mut s: Vec<C>,
    betas: &[f64],
    iters_per_beta: usize,
    h_sub: f64,
    r_rep: f64,
    w_rep: f64,
    n_threads: usize,
    target_stop: f64,
) -> (C, Vec<C>, EvalResult) {
    let d = s.len();
    let nvar = 2 * d + 2;
    let m_hist = 25usize;
    let mut best_min_r = 0.0f64;
    let mut best_u = u;
    let mut best_s = s.clone();

    let mut edges = build_mst(u, &s);

    for &beta in betas {
        let mut x = pack(u, &s);
        let mut res = eval_and_grad(u, &s, &edges, beta, h_sub, r_rep, w_rep, n_threads, true);
        let mut g = pack_grad(res.grad_u, &res.grad_s);
        let mut f = res.lse;

        if res.min_r > best_min_r {
            best_min_r = res.min_r;
            best_u = u;
            best_s = s.clone();
        }

        let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
        let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
        let mut rho_hist: Vec<f64> = Vec::with_capacity(m_hist);

        let t_stage = Instant::now();
        let mut stalls = 0usize;

        for it in 0..iters_per_beta {
            // Refresh MST every 25 iterations
            if it > 0 && it % 25 == 0 {
                edges = build_mst(u, &s);
                res = eval_and_grad(u, &s, &edges, beta, h_sub, r_rep, w_rep, n_threads, true);
                g = pack_grad(res.grad_u, &res.grad_s);
                f = res.lse;
            }

            // L-BFGS two-loop recursion for ASCENT (minimize -f, grad = -g)
            let mut q: Vec<f64> = g.iter().map(|&v| -v).collect();
            let k_len = s_hist.len();
            let mut alpha_v = vec![0.0f64; k_len];
            for i in (0..k_len).rev() {
                let a = rho_hist[i] * dot(&s_hist[i], &q);
                alpha_v[i] = a;
                for j in 0..nvar {
                    q[j] -= a * y_hist[i][j];
                }
            }
            let gamma = if k_len > 0 {
                let sy = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
                let yy = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
                if yy > 1e-30 { (sy / yy).clamp(1e-12, 1e6) } else { 1.0 }
            } else {
                let gn = dot(&g, &g).sqrt();
                if gn > 1e-12 { (5e-4 / gn).min(1.0) } else { 1.0 }
            };
            let mut r_dir: Vec<f64> = q.iter().map(|&v| v * gamma).collect();
            for i in 0..k_len {
                let b = rho_hist[i] * dot(&y_hist[i], &r_dir);
                let diff = alpha_v[i] - b;
                for j in 0..nvar {
                    r_dir[j] += s_hist[i][j] * diff;
                }
            }
            // Ascent direction p = -r_dir
            let mut p: Vec<f64> = r_dir.iter().map(|&v| -v).collect();
            let mut dir_deriv = dot(&g, &p);
            if dir_deriv <= 0.0 {
                // Reset L-BFGS history
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                let gn = dot(&g, &g).sqrt();
                let sc = if gn > 1e-12 { 5e-4 / gn } else { 1.0 };
                p = g.iter().map(|&v| v * sc).collect();
                dir_deriv = dot(&g, &p);
            }

            // Cap max coordinate step to 0.015 so topology doesn't blow up
            let max_step = p.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let mut step = if max_step > 0.015 { 0.015 / max_step } else { 1.0 };

            // Armijo backtracking line search
            let mut accepted = false;
            let mut x_new = vec![0.0f64; nvar];
            let mut res_new = None;
            for _ls in 0..14 {
                for j in 0..nvar {
                    x_new[j] = x[j] + step * p[j];
                }
                let (u_try, s_try) = unpack(&x_new);
                let r_try = eval_and_grad(u_try, &s_try, &edges, beta, h_sub, r_rep, w_rep, n_threads, false);
                if r_try.lse.is_finite() && r_try.lse >= f + 1e-4 * step * dir_deriv {
                    accepted = true;
                    // Re-evaluate with gradient at accepted point
                    let r_full = eval_and_grad(u_try, &s_try, &edges, beta, h_sub, r_rep, w_rep, n_threads, true);
                    res_new = Some((u_try, s_try, r_full));
                    break;
                }
                step *= 0.4;
            }

            if !accepted {
                s_hist.clear();
                y_hist.clear();
                rho_hist.clear();
                stalls += 1;
                if stalls >= 3 {
                    break;
                }
                continue;
            }
            stalls = 0;

            let (u_new, s_new, r_full) = res_new.unwrap();
            let g_new = pack_grad(r_full.grad_u, &r_full.grad_s);
            let s_vec: Vec<f64> = (0..nvar).map(|j| x_new[j] - x[j]).collect();
            // For minimizing -f, y = (-g_new) - (-g) = g - g_new
            let y_vec: Vec<f64> = (0..nvar).map(|j| g[j] - g_new[j]).collect();
            let sy = dot(&s_vec, &y_vec);
            if sy > 1e-24 {
                if s_hist.len() == m_hist {
                    s_hist.remove(0);
                    y_hist.remove(0);
                    rho_hist.remove(0);
                }
                s_hist.push(s_vec);
                y_hist.push(y_vec);
                rho_hist.push(1.0 / sy);
            }

            let gain = r_full.lse - f;
            x = x_new;
            u = u_new;
            s = s_new;
            f = r_full.lse;
            g = g_new;
            res = r_full;

            if res.min_r > best_min_r {
                best_min_r = res.min_r;
                best_u = u;
                best_s = s.clone();
            }

            if it % 20 == 0 || it + 1 == iters_per_beta {
                println!(
                    "  [deg={:4} beta={:8.0} it={:3}] min_R={:.10} (best={:.10}) med={:.7} max={:.6} sep={:.2e} lse={:.9} ({:.1}s)",
                    d + 1, beta, it, res.min_r, best_min_r, res.med_r, res.max_r, res.min_sep, res.lse, t_stage.elapsed().as_secs_f64()
                );
            }

            if best_min_r >= target_stop {
                println!("  >>> Reached target_stop {:.8} at deg={}!", target_stop, d + 1);
                break;
            }
            if gain < 1e-11 && it > 15 {
                break;
            }
        }
        if best_min_r >= target_stop {
            break;
        }
    }

    // Final exact evaluation at best_u, best_s with fresh MST
    let final_edges = build_mst(best_u, &best_s);
    let final_res = eval_and_grad(best_u, &best_s, &final_edges, *betas.last().unwrap(), h_sub, r_rep, w_rep, n_threads, false);
    (best_u, best_s, final_res)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: hunt_sub1000 <input_state.txt> <out_dir> [target_deg] [drop_step] [target_margin]");
        std::process::exit(1);
    }
    let in_path = &args[1];
    let out_dir = &args[2];
    let target_deg: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(950);
    let mut drop_step: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(10);
    let target_margin: f64 = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(1.0005);
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);

    fs::create_dir_all(out_dir).unwrap();
    let (mut u, mut s) = load_state(in_path);
    println!("Loaded state from {}: deg={}, threads={}", in_path, s.len() + 1, n_threads);

    let h_sub = 0.014;
    let r_rep = 1.5e-4;
    let w_rep = 5.0;

    // Initial evaluation
    let edges0 = build_mst(u, &s);
    let mut cur_res = eval_and_grad(u, &s, &edges0, 1000.0, h_sub, r_rep, w_rep, n_threads, false);
    println!(
        "Initial deg={}: min_R={:.12} (idx={}), med_R={:.9}, max_R={:.6}, min_sep={:.2e}",
        s.len() + 1, cur_res.min_r, cur_res.min_idx, cur_res.med_r, cur_res.max_r, cur_res.min_sep
    );

    // Stage 0: First boost current degree to see how much headroom exists!
    let betas_boost = [1000.0, 5000.0, 25000.0, 100000.0, 500000.0];
    let (u1, s1, res1) = optimize_at_degree(u, s, &betas_boost, 120, h_sub, r_rep, w_rep, n_threads, target_margin);
    u = u1;
    s = s1;
    cur_res = res1;
    if cur_res.min_r > 1.0 {
        let p = format!("{}/deg_{}.txt", out_dir, s.len() + 1);
        save_state(&p, u, &s, cur_res.min_r);
        println!("SAVED WINNER {} (min_R = {:.12})", p, cur_res.min_r);
    }

    // Iterative degree-crushing loop!
    let mut consecutive_fails = 0usize;
    while s.len() + 1 > target_deg {
        let cur_deg = s.len() + 1;
        let k = drop_step.min(cur_deg - target_deg);
        println!("\n================================================================");
        println!("CRUSHING DEGREE {} -> {} (merge {} pairs, current min_R={:.10})", cur_deg, cur_deg - k, k, cur_res.min_r);
        println!("================================================================");

        let s_next = reduce_degree_merge(&s, &cur_res.ratios, k);
        let betas_crush = [200.0, 1000.0, 5000.0, 25000.0, 100000.0, 500000.0, 2000000.0];
        let (u_try, s_try, res_try) = optimize_at_degree(
            u, s_next, &betas_crush, 160, h_sub, r_rep, w_rep, n_threads, target_margin,
        );

        if res_try.min_r > 1.0000002 {
            u = u_try;
            s = s_try;
            cur_res = res_try;
            consecutive_fails = 0;
            let p = format!("{}/deg_{}.txt", out_dir, s.len() + 1);
            save_state(&p, u, &s, cur_res.min_r);
            println!("*** NEW RECORD deg={} SAVED to {} (min_R = {:.12}, sep = {:.2e}) ***",
                     s.len() + 1, p, cur_res.min_r, cur_res.min_sep);
        } else {
            // Try dropping highest-ratio points instead of merging closest
            println!("Merge-drop stalled at min_R={:.10}; trying drop-highest-ratio...", res_try.min_r);
            let s_alt = reduce_degree_drop_highest(&s, &cur_res.ratios, k);
            let (u_alt, s_alt2, res_alt) = optimize_at_degree(
                u, s_alt, &betas_crush, 160, h_sub, r_rep, w_rep, n_threads, target_margin,
            );
            if res_alt.min_r > 1.0000002 {
                u = u_alt;
                s = s_alt2;
                cur_res = res_alt;
                consecutive_fails = 0;
                let p = format!("{}/deg_{}.txt", out_dir, s.len() + 1);
                save_state(&p, u, &s, cur_res.min_r);
                println!("*** NEW RECORD deg={} SAVED to {} (min_R = {:.12}, sep = {:.2e}) ***",
                         s.len() + 1, p, cur_res.min_r, cur_res.min_sep);
            } else if drop_step > 1 {
                drop_step = (drop_step / 2).max(1);
                println!("Halving drop_step to {} and retrying from deg={}...", drop_step, cur_deg);
                consecutive_fails += 1;
            } else {
                println!("Stalled at drop_step=1 near deg={} (best tried min_R={:.10}). Stopping.",
                         cur_deg, res_try.min_r.max(res_alt.min_r));
                break;
            }
            if consecutive_fails >= 6 {
                break;
            }
        }
    }
}
