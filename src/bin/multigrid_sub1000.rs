//! Multigrid Global-Shape (Chebyshev Complex Modes) + Full-Space Direct Critical-Point
//! Minimax Optimizer for Sub-1000 Smale Mean Value Conjecture Counterexamples.
//!
//! Alternates:
//!   - Coarse Phase: optimizes K+1 complex Chebyshev curve deformation modes
//!       s_k(c) = s_k^0 + sum_{m=0}^K c_m T_m(t_k)  (c_m in C, plus base u in C),
//!     simultaneously morphing global domain geometry (normal) AND sliding critical-point
//!     density along the boundary (tangential) with near-exact quasi-Newton curvature!
//!   - Fine Phase: full 2d+2 preconditioned L-BFGS & Rockafellar-Wets Augmented Lagrangian
//!     equalizing every single critical ratio to the exact minimax ceiling.

use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::thread;
use std::time::Instant;

#[derive(Clone, Copy, Debug, Default)]
struct C { re: f64, im: f64 }
impl C {
    #[inline] fn new(re: f64, im: f64) -> Self { Self { re, im } }
    #[inline] fn zero() -> Self { Self { re: 0.0, im: 0.0 } }
    #[inline] fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    #[inline] fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    #[inline] fn mul(self, o: Self) -> Self {
        Self::new(self.re.mul_add(o.re, -self.im * o.im), self.re.mul_add(o.im, self.im * o.re))
    }
    #[inline] fn scale(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
    #[inline] fn conj(self) -> Self { Self::new(self.re, -self.im) }
    #[inline] fn norm_sqr(self) -> f64 { self.re.mul_add(self.re, self.im * self.im) }
    #[inline] fn abs(self) -> f64 { self.norm_sqr().sqrt() }
    #[inline] fn inv(self) -> Self { let ns = self.norm_sqr(); Self::new(self.re / ns, -self.im / ns) }
    #[inline] fn ln(self) -> Self { Self::new(0.5 * self.norm_sqr().ln(), self.im.atan2(self.re)) }
}

const GL8_T: [f64; 8] = [
    0.019855071751231884, 0.10166676129318663, 0.23723379504183551, 0.4082826787521751,
    0.5917173212478249, 0.7627662049581645, 0.8983332387068134, 0.9801449282487681,
];
const GL8_W: [f64; 8] = [
    0.05061426814518813, 0.11119051722668724, 0.15685332293894364, 0.181341891689181,
    0.181341891689181, 0.15685332293894364, 0.11119051722668724, 0.05061426814518813,
];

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

#[derive(Clone, Copy)]
enum Mode<'a> {
    Lse { beta: f64 },
    Alm { t: f64, rho: f64, lam: &'a [f64] },
}

struct EvalOut {
    obj: f64,
    min_r: f64,
    med_r: f64,
    max_r: f64,
    min_sep: f64,
    log_r: Vec<f64>,
    grad_s: Vec<C>,
    grad_u: C,
    grad_t: f64,
}

fn eval_general(
    u: C,
    s: &[C],
    edges: &[(usize, usize, f64)],
    mode: Mode,
    h_sub: f64,
    r_rep: f64,
    w_rep: f64,
    n_threads: usize,
    compute_grad: bool,
) -> EvalOut {
    let d = s.len();
    let mut pts = Vec::with_capacity(d + 1);
    pts.push(u);
    pts.extend_from_slice(s);

    let mut all_z: Vec<C> = Vec::with_capacity(d * 10);
    let mut all_w: Vec<C> = Vec::with_capacity(d * 10);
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
    let mut log_du = C::zero();
    for &sk in s { log_du = log_du.add(u.sub(sk).ln()); }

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

    let mut f_val = vec![C::zero(); d + 1];
    for &(a, b, start, cnt) in &edge_slices {
        let mut seg = C::zero();
        for q in start..start + cnt { seg = seg.add(fp[q].mul(all_w[q])); }
        f_val[b] = f_val[a].add(seg);
    }

    let mut ratios = vec![0.0f64; d];
    let mut log_r = vec![0.0f64; d];
    let mut min_r = f64::INFINITY;
    let mut max_r = 0.0f64;
    let mut min_log_r = f64::INFINITY;
    for i in 0..d {
        let ri = f_val[i + 1].abs() / s[i].sub(u).abs();
        ratios[i] = ri;
        let lr = ri.ln();
        log_r[i] = lr;
        if ri < min_r { min_r = ri; }
        if ri > max_r { max_r = ri; }
        if lr < min_log_r { min_log_r = lr; }
    }
    let mut sorted_r = ratios.clone();
    sorted_r.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_r = sorted_r[d / 2];

    let mut w_i = vec![0.0f64; d];
    let mut w_tot = 0.0f64;
    let mut obj: f64;
    let mut grad_t = 0.0f64;

    match mode {
        Mode::Lse { beta } => {
            let mut sum_ex = 0.0f64;
            for i in 0..d {
                let e = (-beta * (log_r[i] - min_log_r)).exp();
                w_i[i] = e;
                sum_ex += e;
            }
            obj = min_log_r - sum_ex.ln() / beta;
            let inv_z = 1.0 / sum_ex;
            for i in 0..d { w_i[i] *= inv_z; }
            w_tot = 1.0;
        }
        Mode::Alm { t, rho, lam } => {
            let mut pen = 0.0f64;
            for i in 0..d {
                let v = (lam[i] - rho * (log_r[i] - t)).max(0.0);
                pen += v * v - lam[i] * lam[i];
                w_i[i] = v;
                w_tot += v;
            }
            obj = t - pen / (2.0 * rho);
            grad_t = 1.0 - w_tot;
        }
    }

    let mut grad_s = vec![C::zero(); d];
    let mut grad_u = C::zero();

    if compute_grad {
        let mut w_sub = vec![C::zero(); d + 1];
        for i in 0..d {
            if w_i[i] > 0.0 { w_sub[i + 1] = f_val[i + 1].inv().scale(w_i[i]); }
        }
        let mut edge_w = vec![C::zero(); edge_slices.len()];
        for e_idx in (0..edge_slices.len()).rev() {
            let (a, b, _, _) = edge_slices[e_idx];
            edge_w[e_idx] = w_sub[b];
            w_sub[a] = w_sub[a].add(w_sub[b]);
        }

        let mut alpha = vec![C::zero(); m];
        for (e_idx, &(_, _, start, cnt)) in edge_slices.iter().enumerate() {
            let we = edge_w[e_idx];
            if we.norm_sqr() == 0.0 { continue; }
            for q in start..start + cnt { alpha[q] = we.mul(all_w[q]).mul(fp[q]); }
        }

        let s_chunk = (d + n_threads - 1) / n_threads;
        thread::scope(|scope| {
            for (tid, gs_chunk) in grad_s.chunks_mut(s_chunk).enumerate() {
                let k_start = tid * s_chunk;
                let s_ref = s;
                let z_ref = &all_z;
                let a_ref = &alpha;
                let w_ref = &w_i;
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
                        let term1 = u.sub(sk).inv().scale(w_tot + w_ref[k]);
                        *gs_out = C::new(term1.re - sum_re, term1.im - sum_im).conj();
                    }
                });
            }
        });

        let mut dpsi_u = C::zero();
        for i in 0..d {
            dpsi_u = dpsi_u.sub(u.sub(s[i]).inv().scale(w_tot + w_i[i]));
            if w_i[i] > 0.0 { dpsi_u = dpsi_u.sub(f_val[i + 1].inv().scale(w_i[i])); }
        }
        grad_u = dpsi_u.conj();
    }

    let mut min_sep2 = f64::INFINITY;
    let r_rep2 = r_rep * r_rep;
    for i in 0..d {
        let si = s[i];
        for j in (i + 1)..d {
            let dr = si.re - s[j].re;
            let di = si.im - s[j].im;
            let d2 = dr * dr + di * di;
            if d2 < min_sep2 { min_sep2 = d2; }
            if w_rep > 0.0 && d2 < r_rep2 {
                let dist = d2.sqrt().max(1e-12);
                let gap = r_rep - dist;
                obj -= w_rep * gap * gap;
                if compute_grad {
                    let fac = 2.0 * w_rep * gap / dist;
                    grad_s[i].re += fac * dr; grad_s[i].im += fac * di;
                    grad_s[j].re -= fac * dr; grad_s[j].im -= fac * di;
                }
            }
        }
    }

    EvalOut { obj, min_r, med_r, max_r, min_sep: min_sep2.sqrt(), log_r, grad_s, grad_u, grad_t }
}

fn load_state(path: &str) -> (C, Vec<C>) {
    let f = File::open(path).expect("failed to open state file");
    let mut pts = Vec::new();
    for line in BufReader::new(f).lines() {
        let l = line.unwrap();
        let t = l.trim();
        if t.is_empty() || t.starts_with('#') { continue; }
        let mut it = t.split_whitespace();
        pts.push(C::new(it.next().unwrap().parse().unwrap(), it.next().unwrap().parse().unwrap()));
    }
    (pts[0], pts[1..].to_vec())
}

fn save_state(path: &str, u: C, s: &[C], min_r: f64) {
    let f = File::create(path).expect("failed to create state file");
    let mut w = BufWriter::new(f);
    writeln!(w, "# deg={} min_r={:.15}", s.len() + 1, min_r).unwrap();
    writeln!(w, "{:.17e} {:.17e}", u.re, u.im).unwrap();
    for &sk in s { writeln!(w, "{:.17e} {:.17e}", sk.re, sk.im).unwrap(); }
}

fn resample_open(s: &[C], d_new: usize) -> Vec<C> {
    let d = s.len();
    if d == d_new { return s.to_vec(); }
    let mut out = Vec::with_capacity(d_new);
    let span = (d - 1) as f64;
    let denom = (d_new - 1) as f64;
    for j in 0..d_new {
        let pos = (j as f64) * span / denom;
        let i0 = (pos.floor() as usize).min(d - 2);
        let frac = pos - (i0 as f64);
        out.push(s[i0].scale(1.0 - frac).add(s[i0 + 1].scale(frac)));
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for i in 0..a.len() { s += a[i] * b[i]; }
    s
}

/// Build Chebyshev basis matrix T[m][k] = cos(m * arccos(t_k)) for m=0..=K, k=0..d
fn cheb_basis(d: usize, k_modes: usize) -> Vec<Vec<f64>> {
    let mut basis = vec![vec![0.0f64; d]; k_modes + 1];
    for k in 0..d {
        let tk = 2.0 * (k as f64) / ((d - 1) as f64) - 1.0;
        let th = tk.clamp(-1.0, 1.0).acos();
        for m in 0..=k_modes {
            basis[m][k] = ((m as f64) * th).cos();
        }
    }
    basis
}

/// Coarse-space L-BFGS on K+1 complex Chebyshev modes + u (total 2*(K+1) + 2 vars, near-exact Hessian!)
fn coarse_cheb_ascent(
    u0: C,
    s0: &[C],
    k_modes: usize,
    beta: f64,
    max_iters: usize,
    h_sub: f64,
    r_rep: f64,
    w_rep: f64,
    n_threads: usize,
    best_min_r: &mut f64,
    best_u: &mut C,
    best_s: &mut Vec<C>,
    stop_min_r: f64,
    tag: &str,
) -> (C, Vec<C>) {
    let d = s0.len();
    let basis = cheb_basis(d, k_modes);
    let n_c = k_modes + 1;
    let nvar = 2 * n_c + 2; // c_0..c_K (re,im) + u (re,im)
    let m_hist = 45usize;

    // Gentle high-frequency damping so low-freq global warps lead
    let mut sc = vec![1.0f64; nvar];
    for m in 0..n_c {
        let w = 1.0 / (1.0 + 0.15 * (m as f64));
        sc[2 * m] = w;
        sc[2 * m + 1] = w;
    }
    sc[2 * n_c] = 0.5;
    sc[2 * n_c + 1] = 0.5;

    let unpack = |y: &[f64]| -> (C, Vec<C>) {
        let mut s = s0.to_vec();
        for m in 0..n_c {
            let cre = sc[2 * m] * y[2 * m];
            let cim = sc[2 * m + 1] * y[2 * m + 1];
            if cre == 0.0 && cim == 0.0 { continue; }
            let bm = &basis[m];
            for k in 0..d {
                s[k].re += cre * bm[k];
                s[k].im += cim * bm[k];
            }
        }
        let u = C::new(u0.re + sc[2 * n_c] * y[2 * n_c], u0.im + sc[2 * n_c + 1] * y[2 * n_c + 1]);
        (u, s)
    };

    let pack_g = |res: &EvalOut| -> Vec<f64> {
        let mut g = vec![0.0f64; nvar];
        for m in 0..n_c {
            let bm = &basis[m];
            let mut gre = 0.0f64;
            let mut gim = 0.0f64;
            for k in 0..d {
                gre += res.grad_s[k].re * bm[k];
                gim += res.grad_s[k].im * bm[k];
            }
            g[2 * m] = gre * sc[2 * m];
            g[2 * m + 1] = gim * sc[2 * m + 1];
        }
        g[2 * n_c] = res.grad_u.re * sc[2 * n_c];
        g[2 * n_c + 1] = res.grad_u.im * sc[2 * n_c + 1];
        g
    };

    let mut x = vec![0.0f64; nvar];
    let (mut u, mut s) = unpack(&x);
    let mut edges = build_mst(u, &s);
    let mut res = eval_general(u, &s, &edges, Mode::Lse { beta }, h_sub, r_rep, w_rep, n_threads, true);
    let mut g = pack_g(&res);
    let mut f = res.obj;
    if res.min_r > *best_min_r { *best_min_r = res.min_r; *best_u = u; *best_s = s.clone(); }

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_hist);
    let mut stalls = 0usize;
    let t0 = Instant::now();

    for it in 0..max_iters {
        if it > 0 && it % 20 == 0 {
            edges = build_mst(u, &s);
            res = eval_general(u, &s, &edges, Mode::Lse { beta }, h_sub, r_rep, w_rep, n_threads, true);
            g = pack_g(&res);
            f = res.obj;
        }
        let mut q: Vec<f64> = g.iter().map(|&v| -v).collect();
        let k_len = s_hist.len();
        let mut av = vec![0.0f64; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            av[i] = a;
            for j in 0..nvar { q[j] -= a * y_hist[i][j]; }
        }
        let gamma = if k_len > 0 {
            let sy = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            if yy > 1e-30 { (sy / yy).clamp(1e-12, 1e6) } else { 1.0 }
        } else {
            let gn = dot(&g, &g).sqrt();
            if gn > 1e-12 { (2e-3 / gn).min(1.0) } else { 1.0 }
        };
        let mut r_dir: Vec<f64> = q.iter().map(|&v| v * gamma).collect();
        for i in 0..k_len {
            let b = rho_hist[i] * dot(&y_hist[i], &r_dir);
            let diff = av[i] - b;
            for j in 0..nvar { r_dir[j] += s_hist[i][j] * diff; }
        }
        let mut p: Vec<f64> = r_dir.iter().map(|&v| -v).collect();
        let mut dir_deriv = dot(&g, &p);
        if dir_deriv <= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let gn = dot(&g, &g).sqrt();
            let sc0 = if gn > 1e-12 { 1e-3 / gn } else { 1.0 };
            p = g.iter().map(|&v| v * sc0).collect();
            dir_deriv = dot(&g, &p);
        }

        // Cap step size
        let p_norm = dot(&p, &p).sqrt();
        let mut step = if p_norm > 0.04 { 0.04 / p_norm } else { 1.0 };

        let mut accepted = false;
        let mut x_new = vec![0.0f64; nvar];
        let mut res_new = None;
        for _ls in 0..14 {
            for j in 0..nvar { x_new[j] = x[j] + step * p[j]; }
            let (ut, st) = unpack(&x_new);
            let rt = eval_general(ut, &st, &edges, Mode::Lse { beta }, h_sub, r_rep, w_rep, n_threads, false);
            if rt.obj.is_finite() && rt.obj >= f + 1e-4 * step * dir_deriv {
                accepted = true;
                let rf = eval_general(ut, &st, &edges, Mode::Lse { beta }, h_sub, r_rep, w_rep, n_threads, true);
                res_new = Some((ut, st, rf));
                break;
            }
            step *= 0.4;
        }
        if !accepted {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            stalls += 1;
            if stalls >= 3 { break; }
            continue;
        }
        stalls = 0;

        let (un, sn, rf) = res_new.unwrap();
        let gn_vec = pack_g(&rf);
        let sv: Vec<f64> = (0..nvar).map(|j| x_new[j] - x[j]).collect();
        let yv: Vec<f64> = (0..nvar).map(|j| g[j] - gn_vec[j]).collect();
        let sy = dot(&sv, &yv);
        if sy > 1e-26 {
            if s_hist.len() == m_hist { s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0); }
            s_hist.push(sv); y_hist.push(yv); rho_hist.push(1.0 / sy);
        }
        let gain = rf.obj - f;
        x = x_new; u = un; s = sn; f = rf.obj; g = gn_vec; res = rf;
        if res.min_r > *best_min_r { *best_min_r = res.min_r; *best_u = u; *best_s = s.clone(); }

        if it % 25 == 0 || it + 1 == max_iters {
            println!(
                "  [{} K={:2} b={:6.0} it={:3}] min_R={:.9} (best={:.9}) med={:.7} max={:.6} sep={:.2e} ({:.1}s)",
                tag, k_modes, beta, it, res.min_r, *best_min_r, res.med_r, res.max_r, res.min_sep, t0.elapsed().as_secs_f64()
            );
        }
        if *best_min_r >= stop_min_r { break; }
        if gain < 1e-11 && it > 20 { break; }
    }
    (u, s)
}

/// Fine-space preconditioned L-BFGS (LSE or ALM)
fn fine_ascent(
    mut u: C,
    mut s: Vec<C>,
    mut t_val: f64,
    is_alm: bool,
    beta_or_rho: f64,
    lam: &[f64],
    max_iters: usize,
    h_sub: f64,
    r_rep: f64,
    w_rep: f64,
    n_threads: usize,
    best_min_r: &mut f64,
    best_u: &mut C,
    best_s: &mut Vec<C>,
    stop_min_r: f64,
    tag: &str,
) -> (C, Vec<C>, f64, EvalOut) {
    let d = s.len();
    let nvar = if is_alm { 2 * d + 3 } else { 2 * d + 2 };
    let m_hist = 30usize;

    let mut sc = vec![1.0f64; nvar];
    for i in 0..d {
        let dist_u = s[i].sub(u).abs().clamp(0.12, 2.0);
        let w = dist_u.powf(1.25);
        sc[2 * i] = w;
        sc[2 * i + 1] = w;
    }
    sc[2 * d] = 0.25;
    sc[2 * d + 1] = 0.25;
    if is_alm { sc[2 * d + 2] = 0.5; }

    let u0_ref = u;
    let s0_ref = s.clone();
    let t0_ref = t_val;

    let unpack = |y: &[f64]| -> (C, Vec<C>, f64) {
        let mut sv = Vec::with_capacity(d);
        for i in 0..d {
            sv.push(C::new(s0_ref[i].re + sc[2 * i] * y[2 * i], s0_ref[i].im + sc[2 * i + 1] * y[2 * i + 1]));
        }
        let uv = C::new(u0_ref.re + sc[2 * d] * y[2 * d], u0_ref.im + sc[2 * d + 1] * y[2 * d + 1]);
        let tv = if is_alm { t0_ref + sc[2 * d + 2] * y[2 * d + 2] } else { 0.0 };
        (uv, sv, tv)
    };
    let pack_g = |res: &EvalOut| -> Vec<f64> {
        let mut g = Vec::with_capacity(nvar);
        for i in 0..d { g.push(res.grad_s[i].re * sc[2 * i]); g.push(res.grad_s[i].im * sc[2 * i + 1]); }
        g.push(res.grad_u.re * sc[2 * d]); g.push(res.grad_u.im * sc[2 * d + 1]);
        if is_alm { g.push(res.grad_t * sc[2 * d + 2]); }
        g
    };

    let mut edges = build_mst(u, &s);
    let make_mode = |tv: f64| -> Mode {
        if is_alm { Mode::Alm { t: tv, rho: beta_or_rho, lam } } else { Mode::Lse { beta: beta_or_rho } }
    };

    let mut x = vec![0.0f64; nvar];
    let mut res = eval_general(u, &s, &edges, make_mode(t_val), h_sub, r_rep, w_rep, n_threads, true);
    let mut g = pack_g(&res);
    let mut f = res.obj;
    if res.min_r > *best_min_r { *best_min_r = res.min_r; *best_u = u; *best_s = s.clone(); }

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(m_hist);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(m_hist);
    let mut stalls = 0usize;
    let t0 = Instant::now();

    for it in 0..max_iters {
        if it > 0 && it % 25 == 0 {
            edges = build_mst(u, &s);
            res = eval_general(u, &s, &edges, make_mode(t_val), h_sub, r_rep, w_rep, n_threads, true);
            g = pack_g(&res);
            f = res.obj;
        }
        let mut q: Vec<f64> = g.iter().map(|&v| -v).collect();
        let k_len = s_hist.len();
        let mut av = vec![0.0f64; k_len];
        for i in (0..k_len).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            av[i] = a;
            for j in 0..nvar { q[j] -= a * y_hist[i][j]; }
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
            let diff = av[i] - b;
            for j in 0..nvar { r_dir[j] += s_hist[i][j] * diff; }
        }
        let mut p: Vec<f64> = r_dir.iter().map(|&v| -v).collect();
        let mut dir_deriv = dot(&g, &p);
        if dir_deriv <= 0.0 {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            let gn = dot(&g, &g).sqrt();
            let sc0 = if gn > 1e-12 { 5e-4 / gn } else { 1.0 };
            p = g.iter().map(|&v| v * sc0).collect();
            dir_deriv = dot(&g, &p);
        }

        let max_coord = (0..(2 * d + 2)).map(|j| (p[j] * sc[j]).abs()).fold(0.0f64, f64::max);
        let mut step = if max_coord > 0.02 { 0.02 / max_coord } else { 1.0 };

        let mut accepted = false;
        let mut x_new = vec![0.0f64; nvar];
        let mut res_new = None;
        for _ls in 0..14 {
            for j in 0..nvar { x_new[j] = x[j] + step * p[j]; }
            let (ut, st, tt) = unpack(&x_new);
            let rt = eval_general(ut, &st, &edges, make_mode(tt), h_sub, r_rep, w_rep, n_threads, false);
            if rt.obj.is_finite() && rt.obj >= f + 1e-4 * step * dir_deriv {
                accepted = true;
                let rf = eval_general(ut, &st, &edges, make_mode(tt), h_sub, r_rep, w_rep, n_threads, true);
                res_new = Some((ut, st, tt, rf));
                break;
            }
            step *= 0.4;
        }
        if !accepted {
            s_hist.clear(); y_hist.clear(); rho_hist.clear();
            stalls += 1;
            if stalls >= 3 { break; }
            continue;
        }
        stalls = 0;

        let (un, sn, tn, rf) = res_new.unwrap();
        let gn_vec = pack_g(&rf);
        let sv: Vec<f64> = (0..nvar).map(|j| x_new[j] - x[j]).collect();
        let yv: Vec<f64> = (0..nvar).map(|j| g[j] - gn_vec[j]).collect();
        let sy = dot(&sv, &yv);
        if sy > 1e-26 {
            if s_hist.len() == m_hist { s_hist.remove(0); y_hist.remove(0); rho_hist.remove(0); }
            s_hist.push(sv); y_hist.push(yv); rho_hist.push(1.0 / sy);
        }
        let gain = rf.obj - f;
        x = x_new; u = un; s = sn; t_val = tn; f = rf.obj; g = gn_vec; res = rf;
        if res.min_r > *best_min_r { *best_min_r = res.min_r; *best_u = u; *best_s = s.clone(); }

        if it % 25 == 0 || it + 1 == max_iters {
            println!(
                "  [{} deg={:4} it={:3}] min_R={:.9} (best={:.9}) med={:.7} max={:.6} sep={:.2e} ({:.1}s)",
                tag, d + 1, it, res.min_r, *best_min_r, res.med_r, res.max_r, res.min_sep, t0.elapsed().as_secs_f64()
            );
        }
        if *best_min_r >= stop_min_r { break; }
        if gain < 1e-12 && it > 20 { break; }
    }
    (u, s, t_val, res)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage: multigrid_sub1000 <seed.txt> <target_deg> <out_path.txt> [stop_min_r]");
        std::process::exit(1);
    }
    let in_path = &args[1];
    let target_deg: usize = args[2].parse().unwrap();
    let out_path = &args[3];
    let stop_min_r: f64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(1.0005);
    let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(8);

    if let Some(parent) = std::path::Path::new(out_path).parent() {
        fs::create_dir_all(parent).ok();
    }

    let (mut u, s_in) = load_state(in_path);
    let mut s = resample_open(&s_in, target_deg - 1);
    println!("Multigrid Optimizer: {} (deg={}) -> deg={} ({} threads)", in_path, s_in.len() + 1, target_deg, n_threads);

    let h_sub = 0.015;
    let r_rep = 2e-5;
    let w_rep = 1.0;

    let mut best_min_r = 0.0f64;
    let mut best_u = u;
    let mut best_s = s.clone();
    let empty_lam: Vec<f64> = vec![];

    // 4 Multigrid V-cycles: Coarse Global Chebyshev Warp (K=24, 48, 80) <-> Fine 2d Polish!
    let schedule: &[(usize, f64, usize, f64, usize)] = &[
        // (K_modes, beta_coarse, iters_coarse, beta_fine, iters_fine)
        (24,   500.0, 120,  1000.0, 120),
        (48,  1500.0, 140,  4000.0, 140),
        (64,  5000.0, 140, 15000.0, 140),
        (96, 15000.0, 140, 50000.0, 160),
        (96, 50000.0, 140,200000.0, 160),
    ];

    for (cyc, &(km, bc, ic, bf, ifine)) in schedule.iter().enumerate() {
        println!("\n--- V-CYCLE {} (Coarse K={}, b={:.0} -> Fine b={:.0}) ---", cyc + 1, km, bc, bf);
        let (uc, sc_s) = coarse_cheb_ascent(
            u, &s, km, bc, ic, h_sub, r_rep, w_rep, n_threads,
            &mut best_min_r, &mut best_u, &mut best_s, stop_min_r, &format!("CHEB#{}", cyc + 1),
        );
        u = uc; s = sc_s;
        if best_min_r > 1.000001 {
            save_state(out_path, best_u, &best_s, best_min_r);
            println!("  *** SAVED WINNER {} (min_R = {:.10}) ***", out_path, best_min_r);
        }
        if best_min_r >= stop_min_r { break; }

        let (uf, sf, _, _) = fine_ascent(
            u, s, 0.0, false, bf, &empty_lam, ifine, h_sub, r_rep, w_rep, n_threads,
            &mut best_min_r, &mut best_u, &mut best_s, stop_min_r, &format!("FINE#{} b={:.0}", cyc + 1, bf),
        );
        u = uf; s = sf;
        if best_min_r > 1.000001 {
            save_state(out_path, best_u, &best_s, best_min_r);
            println!("  *** SAVED WINNER {} (min_R = {:.10}) ***", out_path, best_min_r);
        }
        if best_min_r >= stop_min_r { break; }
    }

    // Final ALM minimax polish (zero smoothing bias!)
    if best_min_r < stop_min_r {
        println!("\n--- FINAL ALM MINIMAX POLISH ---");
        u = best_u; s = best_s.clone();
        let d = s.len();
        let edges = build_mst(u, &s);
        let r0 = eval_general(u, &s, &edges, Mode::Lse { beta: 100000.0 }, h_sub, r_rep, w_rep, n_threads, false);
        let mut t_val = r0.min_r.ln();
        let mut lam = vec![0.0f64; d];
        let mut zsum = 0.0f64;
        for i in 0..d {
            let e = (-100000.0 * (r0.log_r[i] - t_val)).exp();
            lam[i] = e; zsum += e;
        }
        for i in 0..d { lam[i] /= zsum; }
        let mut rho = 50000.0f64;
        for outer in 0..12 {
            let (un, sn, tn, res_out) = fine_ascent(
                u, s, t_val, true, rho, &lam, 100, h_sub, r_rep, w_rep, n_threads,
                &mut best_min_r, &mut best_u, &mut best_s, stop_min_r, &format!("ALM#{:02}", outer),
            );
            u = un; s = sn; t_val = tn;
            let mut sum_l = 0.0f64;
            let mut max_viol = 0.0f64;
            for i in 0..d {
                let viol = (t_val - res_out.log_r[i]).max(0.0);
                if viol > max_viol { max_viol = viol; }
                let nl = (lam[i] - rho * (res_out.log_r[i] - t_val)).max(0.0);
                lam[i] = nl; sum_l += nl;
            }
            if sum_l > 1e-12 { for i in 0..d { lam[i] /= sum_l; } }
            if max_viol > 1e-6 && rho < 5e6 { rho *= 1.8; }
            if best_min_r > 1.000001 {
                save_state(out_path, best_u, &best_s, best_min_r);
                println!("  *** SAVED WINNER {} (min_R = {:.10}) ***", out_path, best_min_r);
            }
            if best_min_r >= stop_min_r { break; }
        }
    }

    save_state(out_path, best_u, &best_s, best_min_r);
    println!("\nFINAL MULTIGRID deg={}: best_min_R = {:.12} (saved to {})", target_deg, best_min_r, out_path);
}
