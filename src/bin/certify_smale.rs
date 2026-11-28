//! 100% Unconditional, Zero-Float-Assumption Machine Certifier for
//! Counterexamples to Smale's Mean Value Conjecture (including exact
//! high-multiplicity cusp critical points).
//!
//! Architecture:
//!   Stage 0 (Exact Algebraic Factorization in Z[i][z]):
//!     If header specifies a cusp multiplicity m_tip > 0 at exact dyadic
//!     c_tip = (c_num_re + i * c_num_im) / 2^{c_shift}, divides P'(z) by
//!     (2^{c_shift} * z - C_tip)^{m_tip} in exact Gaussian-integer arithmetic,
//!     and independently re-multiplies to assert the exact polynomial identity
//!         P'(z) == (2^{c_shift} * z - C_tip)^{m_tip} * Q(z)   in Z[i][z].
//!     If m_tip == 0, sets Q(z) = P'(z).
//!
//!   Stage 1 (Root Certification via `pandroots` 0.31.0):
//!     Calls `pandroots::certify_roots_exact` on Q(z) in Z[i][z]. Using exact
//!     `u64` limb ball arithmetic, exact Rouche's theorem on every disc, and
//!     exact integer sweep-line pairwise disjointness, `pandroots` proves
//!     unconditionally that all deg(Q) = deg(P) - 1 - m_tip roots of Q in C
//!     are simple and uniquely enclosed by pairwise-disjoint exact dyadic discs
//!     D(z_j, r_j). Together with Stage 0 and the Fundamental Theorem of Algebra,
//!     this accounts for 100% of all deg(P) - 1 critical points of P in C
//!     (counted with multiplicity).
//!
//!   Stage 2 (Exact BigInt Smale Ratio Enclosure):
//!     Directly consumes the exact dyadic centers z_j and radii r_j = 2^{e_j}
//!     returned by `pandroots::certify_roots_exact` (plus the exact dyadic cusp
//!     c_tip if m_tip > 0), with zero floating-point assumptions anywhere in the
//!     proof, and computes rigorous outward-rounded integer bounds on
//!         |(P(w) - P(a)) / ((w - a) * P'(a))|
//!     proving that every critical point of P has Smale ratio strictly > 1.

use num_bigint::BigInt;
use num_traits::{Signed, Zero};
use pandroots::{certify_roots_exact, GPoly, SeedCertOptions, C};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::str::FromStr;
use std::thread;
use std::time::Instant;

/// Exact complex fixed-point number representing `(re + i * im) * 2^{-f_bits}`.
#[derive(Clone)]
struct CFP {
    re: BigInt,
    im: BigInt,
}

impl CFP {
    fn zero() -> Self {
        Self {
            re: BigInt::zero(),
            im: BigInt::zero(),
        }
    }
}

/// Exact Gaussian-integer complex multiply `(a.0 + i a.1) * (b.0 + i b.1)`.
#[inline]
fn gi_mul(a: &(BigInt, BigInt), b: &(BigInt, BigInt)) -> (BigInt, BigInt) {
    let p1 = &a.0 * &b.0;
    let p2 = &a.1 * &b.1;
    let p3 = (&a.0 + &a.1) * (&b.0 + &b.1);
    (p1 - &p2, p3 - (&a.0 * &b.0) - p2)
}

/// Exact division of a Gaussian-integer polynomial `poly` (ascending degree)
/// by the linear Gaussian-integer factor `(scale * z - c)` where `scale = 2^{shift}`.
/// Panics if any quotient coefficient is not an exact integer or remainder is nonzero.
fn exact_div_linear(
    poly_asc: &[(BigInt, BigInt)],
    c_re: &BigInt,
    c_im: &BigInt,
    shift: usize,
) -> Vec<(BigInt, BigInt)> {
    let n = poly_asc.len() - 1;
    assert!(n >= 1);
    let mask = (BigInt::from(1u8) << shift) - BigInt::from(1u8);
    let mut rem = poly_asc.to_vec();
    let mut q = vec![(BigInt::zero(), BigInt::zero()); n];

    for k in (1..=n).rev() {
        let (rk_re, rk_im) = rem[k].clone();
        // Check exact divisibility by 2^shift: (x & mask) == 0 works for non-negative;
        // use exact div_rem / bit check on abs for signed BigInt.
        let r_mod_re = &rk_re.abs() & &mask;
        let r_mod_im = &rk_im.abs() & &mask;
        assert!(
            r_mod_re.is_zero() && r_mod_im.is_zero(),
            "exact_div_linear: coefficient {k} not divisible by 2^{shift}"
        );
        let qk_re = rk_re >> shift;
        let qk_im = rk_im >> shift;
        // Subtract qk * (2^shift * z - c) * z^{k-1} from rem:
        // rem[k] becomes 0; rem[k-1] += qk * c
        let prod_re = &qk_re * c_re - &qk_im * c_im;
        let prod_im = &qk_re * c_im + &qk_im * c_re;
        rem[k - 1].0 += prod_re;
        rem[k - 1].1 += prod_im;
        q[k - 1] = (qk_re, qk_im);
    }
    assert!(
        rem[0].0.is_zero() && rem[0].1.is_zero(),
        "exact_div_linear: nonzero remainder ({}, {})",
        rem[0].0,
        rem[0].1
    );
    q
}

/// Exact multiplication of ascending Gaussian-integer polynomial by `(2^shift * z - c)`.
fn exact_mul_linear(
    poly_asc: &[(BigInt, BigInt)],
    c_re: &BigInt,
    c_im: &BigInt,
    shift: usize,
) -> Vec<(BigInt, BigInt)> {
    let n = poly_asc.len();
    let mut out = vec![(BigInt::zero(), BigInt::zero()); n + 1];
    for (k, (re, im)) in poly_asc.iter().enumerate() {
        out[k + 1].0 += re << shift;
        out[k + 1].1 += im << shift;
        let prod_re = re * c_re - im * c_im;
        let prod_im = re * c_im + im * c_re;
        out[k].0 -= prod_re;
        out[k].1 -= prod_im;
    }
    out
}

/// 3-multiplication Karatsuba complex multiply shifted right by `f_bits`.
#[inline]
fn cfp_mul(a: &CFP, b: &CFP, f_bits: usize) -> CFP {
    let p1 = &a.re * &b.re;
    let p2 = &a.im * &b.im;
    let p3 = (&a.re + &a.im) * (&b.re + &b.im);
    let im = (p3 - &p1 - &p2) >> f_bits;
    let re = (p1 - p2) >> f_bits;
    CFP { re, im }
}

#[inline]
fn cfp_add(a: &CFP, b: &CFP) -> CFP {
    CFP {
        re: &a.re + &b.re,
        im: &a.im + &b.im,
    }
}

#[inline]
fn cfp_sub(a: &CFP, b: &CFP) -> CFP {
    CFP {
        re: &a.re - &b.re,
        im: &a.im - &b.im,
    }
}

/// Rigorous upper bound `ceil(sqrt(re^2 + im^2))` in integer units of `2^{-f_bits}`.
fn cfp_abs_hi(z: &CFP) -> BigInt {
    let n2 = &z.re * &z.re + &z.im * &z.im;
    let s = n2.sqrt();
    if &s * &s < n2 {
        s + 1u8
    } else {
        s
    }
}

/// Rigorous lower bound `floor(sqrt(re^2 + im^2))` in integer units of `2^{-f_bits}`.
fn cfp_abs_lo(z: &CFP) -> BigInt {
    let n2 = &z.re * &z.re + &z.im * &z.im;
    n2.sqrt()
}

/// Display-only conversion of `x * 2^{-shift}` to `f64`. Never used in any proof inequality.
fn fp_to_f64(x: &BigInt, shift: i64) -> f64 {
    if x.is_zero() {
        return 0.0;
    }
    let neg = x.is_negative();
    let ax = x.abs();
    let bits = ax.bits() as i64;
    let keep = 60i64;
    let (mant, eff_exp) = if bits > keep {
        let s = (bits - keep) as usize;
        let top: u64 = (&ax >> s).try_into().unwrap();
        (top as f64, (s as i64) - shift)
    } else {
        let top: u64 = ax.try_into().unwrap();
        (top as f64, -shift)
    };
    let val = mant * (eff_exp as f64).exp2();
    if neg { -val } else { val }
}

/// Rigorous Horner evaluation of `P(z)` and `P'(z)` at exact dyadic `z = (re + i*im) * 2^{-f_bits}`.
fn eval_01_rigorous(c_scaled: &[CFP], z: &CFP, f_bits: usize) -> (CFP, CFP, BigInt, BigInt) {
    let d = c_scaled.len() - 1;
    let z_hi = cfp_abs_hi(z);
    let mut p = c_scaled[d].clone();
    let mut dp = CFP::zero();
    let mut ep = BigInt::zero();
    let mut edp = BigInt::zero();
    let three = BigInt::from(3u8);

    for k in (0..d).rev() {
        let dp_z = cfp_mul(&dp, z, f_bits);
        dp = cfp_add(&dp_z, &p);
        edp = ((&edp * &z_hi) >> f_bits) + &ep + &three;

        let p_z = cfp_mul(&p, z, f_bits);
        p = cfp_add(&p_z, &c_scaled[k]);
        ep = ((&ep * &z_hi) >> f_bits) + &three;
    }
    (p, dp, ep, edp)
}

/// Rigorous Horner evaluation of `P(z)` only at exact dyadic `z = (re + i*im) * 2^{-f_bits}`.
fn eval_p_rigorous(c_scaled: &[CFP], z: &CFP, f_bits: usize) -> (CFP, BigInt) {
    let d = c_scaled.len() - 1;
    let z_hi = cfp_abs_hi(z);
    let mut p = c_scaled[d].clone();
    let mut ep = BigInt::zero();
    let three = BigInt::from(3u8);

    for k in (0..d).rev() {
        let p_z = cfp_mul(&p, z, f_bits);
        p = cfp_add(&p_z, &c_scaled[k]);
        ep = ((&ep * &z_hi) >> f_bits) + &three;
    }
    (p, ep)
}

/// Format an exact integer `val_128` representing `val_128 * 2^{-128}` rounded outward
/// (`round_up = false` -> floor, `round_up = true` -> ceil) to `digits` decimal places.
fn format_dec_128(val_128: &BigInt, digits: u32, round_up: bool) -> String {
    let scale = BigInt::from(10u64).pow(digits);
    let one_128 = BigInt::from(1u8) << 128;
    let scaled = if round_up {
        ((val_128 * &scale) + (&one_128 - 1u8)) >> 128usize
    } else {
        (val_128 * &scale) >> 128usize
    };
    let s = scaled.to_string();
    let d = digits as usize;
    if s.len() <= d {
        format!("0.{}{}", "0".repeat(d - s.len()), s)
    } else {
        format!("{}.{}", &s[..s.len() - d], &s[s.len() - d..])
    }
}

fn main() {
    let _ = gi_mul; // silence unused helper if not needed
    let args: Vec<String> = env::args().collect();
    let gpoly_path = args
        .get(1)
        .map(|s| s.as_str())
        .expect("usage: certify_smale <champion.gpoly> <champion.seeds> [threads]");
    let seeds_path = args
        .get(2)
        .map(|s| s.as_str())
        .expect("usage: certify_smale <champion.gpoly> <champion.seeds> [threads]");
    let threads: usize = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| thread::available_parallelism().map(|n| n.get()).unwrap_or(4));

    let t0 = Instant::now();

    let f = File::open(gpoly_path).expect("open gpoly file");
    let mut lines = BufReader::new(f).lines();
    let hdr = lines.next().expect("header line").unwrap();
    let ht: Vec<&str> = hdr.split_whitespace().collect();
    assert!(
        ht.len() == 4 || ht.len() == 8,
        "header must have 4 tokens (deg a_re a_im a_shift) or 8 tokens (+ m_tip c_re c_im c_shift)"
    );
    let deg: usize = ht[0].parse().unwrap();
    let a_num_re = BigInt::from_str(ht[1]).unwrap();
    let a_num_im = BigInt::from_str(ht[2]).unwrap();
    let a_shift: usize = ht[3].parse().unwrap();

    let (m_tip, c_num_re, c_num_im, c_shift) = if ht.len() == 8 {
        (
            ht[4].parse::<usize>().unwrap(),
            BigInt::from_str(ht[5]).unwrap(),
            BigInt::from_str(ht[6]).unwrap(),
            ht[7].parse::<usize>().unwrap(),
        )
    } else {
        (0usize, BigInt::zero(), BigInt::zero(), 0usize)
    };

    let mut c_asc: Vec<(BigInt, BigInt)> = Vec::with_capacity(deg + 1);
    let mut c_abs_hi: Vec<BigInt> = Vec::with_capacity(deg + 1);
    for l in lines {
        let s = l.unwrap();
        if s.trim().is_empty() {
            continue;
        }
        let mut t = s.split_whitespace();
        let re = BigInt::from_str(t.next().unwrap()).unwrap();
        let im = BigInt::from_str(t.next().unwrap()).unwrap();
        let n2 = &re * &re + &im * &im;
        let sq = n2.sqrt();
        let abs_hi = if &sq * &sq < n2 { sq + 1u8 } else { sq };
        c_abs_hi.push(abs_hi);
        c_asc.push((re, im));
    }
    assert_eq!(c_asc.len(), deg + 1, "expected deg+1 coefficients");
    assert!(
        !c_asc[deg].0.is_zero() || !c_asc[deg].1.is_zero(),
        "leading coefficient c[deg] must be nonzero so deg(P') = deg - 1"
    );
    let max_coeff_bits = c_asc
        .iter()
        .map(|(r, i)| r.bits().max(i.bits()))
        .max()
        .unwrap_or(0);
    let lead_bits = c_asc[deg].0.bits().max(c_asc[deg].1.bits());

    // Exact derivative P'(z) in ascending order (degree deg - 1)
    let mut dp_asc: Vec<(BigInt, BigInt)> = Vec::with_capacity(deg);
    for k in 1..=deg {
        let kb = BigInt::from(k);
        dp_asc.push((&c_asc[k].0 * &kb, &c_asc[k].1 * &kb));
    }

    println!("================================================================================");
    println!("  SMALE MEAN VALUE CONJECTURE -- EXACT MACHINE CERTIFIER (deg = {deg})");
    println!("================================================================================");
    println!("  Polynomial file          : {gpoly_path}");
    println!("  Exact degree             : {deg} (c_{deg} != 0, max_bits={max_coeff_bits}, lead_bits={lead_bits})");
    println!("  Exact anchor a in Q(i)   : ({a_num_re} + ({a_num_im})*i) / 2^{a_shift}");
    if m_tip > 0 {
        println!(
            "  Exact cusp critical pt   : mult={m_tip} at ({c_num_re} + ({c_num_im})*i) / 2^{c_shift}"
        );
    }
    println!("  Worker threads           : {threads}");

    // Stage 0: Exact Gaussian-integer polynomial division & verification
    let q_asc = if m_tip > 0 {
        let t_div = Instant::now();
        let mut cur = dp_asc.clone();
        for _ in 0..m_tip {
            cur = exact_div_linear(&cur, &c_num_re, &c_num_im, c_shift);
        }
        // Independent exact re-multiplication check: (2^{c_shift} z - C_tip)^{m_tip} * Q(z) == P'(z)
        let mut recon = cur.clone();
        for _ in 0..m_tip {
            recon = exact_mul_linear(&recon, &c_num_re, &c_num_im, c_shift);
        }
        assert_eq!(
            recon, dp_asc,
            "Exact polynomial identity P'(z) == (2^{c_shift} z - C_tip)^{m_tip} Q(z) FAILED!"
        );
        println!(
            "\n[Stage 0] Exact Z[i][z] factorization VERIFIED in {:.3}s: P'(z) == (2^{c_shift} z - C_tip)^{m_tip} * Q(z), deg(Q)={}",
            t_div.elapsed().as_secs_f64(),
            cur.len() - 1
        );
        cur
    } else {
        dp_asc.clone()
    };

    let q_deg = deg - 1 - m_tip;
    assert_eq!(q_asc.len(), q_deg + 1);
    assert!(
        !q_asc[q_deg].0.is_zero() || !q_asc[q_deg].1.is_zero(),
        "leading coefficient of Q must be nonzero"
    );

    // pandroots expects descending-degree GPoly
    let mut q_gpoly: GPoly = Vec::with_capacity(q_deg + 1);
    for k in (0..=q_deg).rev() {
        q_gpoly.push(q_asc[k].clone());
    }

    let sf = File::open(seeds_path).expect("open seeds file");
    let mut slines = BufReader::new(sf).lines();
    let n_seeds: usize = slines
        .next()
        .unwrap()
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(n_seeds, q_deg, "expected deg(Q) = {q_deg} simple seeds");
    let mut seeds: Vec<C> = Vec::with_capacity(n_seeds);
    for l in slines {
        let s = l.unwrap();
        if s.trim().is_empty() {
            continue;
        }
        let mut t = s.split_whitespace();
        let re: f64 = t.next().unwrap().parse().unwrap();
        let im: f64 = t.next().unwrap().parse().unwrap();
        seeds.push(C::new(re, im));
    }
    assert_eq!(seeds.len(), q_deg);

    let max_seed_abs = seeds.iter().map(|z| z.abs()).fold(0.0f64, f64::max);
    let r_bound_num = (max_seed_abs * 100.0).ceil() as u64 + 1;
    let r_bound_den = 100u64;

    let f_init = 1024usize.max(a_shift + 64).max(c_shift + 64);
    let c_init: Vec<CFP> = c_asc
        .iter()
        .map(|(r, i)| CFP {
            re: r << f_init,
            im: i << f_init,
        })
        .collect();
    let a_init = CFP {
        re: &a_num_re << (f_init - a_shift),
        im: &a_num_im << (f_init - a_shift),
    };
    let (_, dpa_init, _, edpa_init) = eval_01_rigorous(&c_init, &a_init, f_init);
    let dpa_init_lo = cfp_abs_lo(&dpa_init) - &edpa_init;
    assert!(dpa_init_lo.is_positive(), "P'(a) must be nonzero");
    let dpa_net_bits = dpa_init_lo.bits().saturating_sub(f_init as u64) as usize;

    let mut r_pow = BigInt::from(1u8) << f_init;
    let mut m1_init = BigInt::zero();
    for k in 1..=deg {
        m1_init += BigInt::from(k) * &c_abs_hi[k] * &r_pow;
        r_pow = (&r_pow * BigInt::from(r_bound_num) + BigInt::from(r_bound_den - 1))
            / BigInt::from(r_bound_den);
    }
    let m1_net_bits = m1_init.bits().saturating_sub(f_init as u64) as usize;
    let target_radius_bits = (m1_net_bits + 130).saturating_sub(dpa_net_bits).max(128);

    println!(
        "\n[Stage 1] Calling pandroots::certify_roots_exact (v0.31.0) on deg(Q)={q_deg} (target r <= 2^-{target_radius_bits})..."
    );
    let opt = SeedCertOptions {
        threads,
        target_radius_bits,
        extra_bits: 128,
        max_newton_steps: 12,
    };
    let (certified_roots, complete, st) = certify_roots_exact(&q_gpoly, &seeds, &opt);
    println!(
        "  pandroots DONE in {:.2}s ({:.1} roots/s): complete={complete}, certified={}/{}, disjoint={}, bits={}, max_r=2^{}",
        st.elapsed_s,
        (st.degree as f64) / st.elapsed_s.max(1e-9),
        st.certified,
        st.degree,
        st.disjoint,
        st.bits,
        st.max_radius_exp
    );
    assert!(complete, "pandroots::certify_roots_exact failed to certify all roots!");
    assert_eq!(st.certified, q_deg);
    assert!(st.disjoint, "pandroots discs must be pairwise disjoint");
    assert_eq!(certified_roots.len(), q_deg);

    let t2 = Instant::now();
    let mut max_center_neg_e = a_shift.max(c_shift);
    for r in &certified_roots {
        assert_eq!(r.count, 1, "every root of Q must be simple (count=1)");
        assert_eq!(r.mult, 1, "every root of Q must have mult=1");
        assert_eq!(
            r.radius.f, 1.0,
            "pandroots seed_cert returns exact power-of-two radii (f == 1.0)"
        );
        if r.z.e < 0 {
            let ne = (-r.z.e) as usize;
            if ne > max_center_neg_e {
                max_center_neg_e = ne;
            }
        }
    }
    let f_bits = max_center_neg_e.max(target_radius_bits + 128).max(1024);
    println!(
        "\n[Stage 2] Computing exact BigInt Smale ratio enclosures over all {} critical points (F={f_bits} bits, zero center rounding)...",
        q_deg + usize::from(m_tip > 0)
    );

    let c_scaled: Vec<CFP> = c_asc
        .iter()
        .map(|(r, i)| CFP {
            re: r << f_bits,
            im: i << f_bits,
        })
        .collect();
    let a_fp = CFP {
        re: &a_num_re << (f_bits - a_shift),
        im: &a_num_im << (f_bits - a_shift),
    };

    let r_bound_fp = (BigInt::from(r_bound_num) << f_bits) / BigInt::from(r_bound_den);
    let mut r_pow = BigInt::from(1u8) << f_bits;
    let mut m1_bound = BigInt::zero();
    for k in 1..=deg {
        m1_bound += BigInt::from(k) * &c_abs_hi[k] * &r_pow;
        r_pow = (&r_pow * BigInt::from(r_bound_num) + BigInt::from(r_bound_den - 1))
            / BigInt::from(r_bound_den);
    }

    let (pa, dpa, epa, edpa) = eval_01_rigorous(&c_scaled, &a_fp, f_bits);
    let dpa_lo = cfp_abs_lo(&dpa) - &edpa;
    let dpa_hi = cfp_abs_hi(&dpa) + &edpa;
    assert!(dpa_lo.is_positive(), "P'(a) must be strictly nonzero");

    let chunk = certified_roots.len().div_ceil(threads);
    let one = BigInt::from(1u8);

    let results: Vec<Vec<(usize, usize, CFP, bool, BigInt, BigInt)>> = thread::scope(|s| {
        let mut hs = Vec::new();
        for t in 0..threads {
            let st_idx = t * chunk;
            let en_idx = ((t + 1) * chunk).min(certified_roots.len());
            let slice = &certified_roots[st_idx..en_idx];
            let c_ref = &c_scaled;
            let pa_r = &pa;
            let epa_r = &epa;
            let dpa_lo_r = &dpa_lo;
            let dpa_hi_r = &dpa_hi;
            let a_ref = &a_fp;
            let m1_r = &m1_bound;
            let rb_r = &r_bound_fp;
            let one_r = &one;
            hs.push(s.spawn(move || {
                let mut out = Vec::with_capacity(slice.len());
                for (loc, pr) in slice.iter().enumerate() {
                    let idx = st_idx + loc;
                    let shift_z = (f_bits as i64) + pr.z.e;
                    assert!(shift_z >= 0, "f_bits must cover z.e exactly");
                    let z = CFP {
                        re: &pr.z.re << (shift_z as usize),
                        im: &pr.z.im << (shift_z as usize),
                    };

                    let r_exp = pr.radius.e;
                    let r_fp = if (f_bits as i64) + r_exp >= 0 {
                        BigInt::from(1u8) << (((f_bits as i64) + r_exp) as usize)
                    } else {
                        BigInt::from(1u8)
                    };

                    let z_abs_hi = cfp_abs_hi(&z);
                    let in_r_bound = (&z_abs_hi + &r_fp) <= *rb_r;

                    let lip_p = if r_exp < 0 {
                        (m1_r >> ((-r_exp) as usize)) + one_r
                    } else {
                        m1_r << (r_exp as usize)
                    };

                    let (pz, ep) = eval_p_rigorous(c_ref, &z, f_bits);

                    let diff_p = cfp_sub(&pz, pa_r);
                    let err_num = &ep + epa_r + &lip_p;
                    let num_lo = cfp_abs_lo(&diff_p) - &err_num;
                    let num_hi = cfp_abs_hi(&diff_p) + &err_num;

                    let diff_z = cfp_sub(&z, a_ref);
                    let dz_lo = cfp_abs_lo(&diff_z) - &r_fp;
                    let dz_hi = cfp_abs_hi(&diff_z) + &r_fp;

                    let den_hi = &dz_hi * dpa_hi_r;
                    let den_lo = &dz_lo * dpa_lo_r;

                    let sm_lo_128 = if in_r_bound && num_lo.is_positive() && den_hi.is_positive() {
                        (&num_lo << (f_bits + 128)) / &den_hi
                    } else {
                        BigInt::zero()
                    };
                    let sm_hi_128 = if in_r_bound && dz_lo.is_positive() && den_lo.is_positive() {
                        ((&num_hi << (f_bits + 128)) + &den_lo - one_r) / &den_lo
                    } else {
                        BigInt::from(1u8) << 200
                    };
                    out.push((idx, 1usize, z, in_r_bound, sm_lo_128, sm_hi_128));
                }
                out
            }));
        }
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut all: Vec<_> = results.into_iter().flatten().collect();

    // Evaluate exact dyadic cusp point c_tip (zero radius, exact BigInt!) if m_tip > 0
    if m_tip > 0 {
        let z_tip = CFP {
            re: &c_num_re << (f_bits - c_shift),
            im: &c_num_im << (f_bits - c_shift),
        };
        let (pz, ep) = eval_p_rigorous(&c_scaled, &z_tip, f_bits);
        let diff_p = cfp_sub(&pz, &pa);
        let err_num = &ep + &epa;
        let num_lo = cfp_abs_lo(&diff_p) - &err_num;
        let num_hi = cfp_abs_hi(&diff_p) + &err_num;

        let diff_z = cfp_sub(&z_tip, &a_fp);
        let dz_lo = cfp_abs_lo(&diff_z);
        let dz_hi = cfp_abs_hi(&diff_z);
        let den_hi = &dz_hi * &dpa_hi;
        let den_lo = &dz_lo * &dpa_lo;

        let sm_lo_128 = if num_lo.is_positive() && den_hi.is_positive() {
            (&num_lo << (f_bits + 128)) / &den_hi
        } else {
            BigInt::zero()
        };
        let sm_hi_128 = if dz_lo.is_positive() && den_lo.is_positive() {
            ((&num_hi << (f_bits + 128)) + &den_lo - &one) / &den_lo
        } else {
            BigInt::from(1u8) << 200
        };
        let lo_c = format_dec_128(&sm_lo_128, 25, false);
        let hi_c = format_dec_128(&sm_hi_128, 25, true);
        println!("  Exact cusp (m={m_tip}) ratio : [{lo_c}, {hi_c}]");
        all.push((q_deg, m_tip, z_tip, true, sm_lo_128, sm_hi_128));
    }

    let total_mult: usize = all.iter().map(|x| x.1).sum();
    assert_eq!(total_mult, deg - 1, "total critical point multiplicity must equal deg - 1");

    let in_bound_count = all.iter().filter(|x| x.3).count();
    let one_128 = BigInt::from(1u8) << 128;
    let above_one_strict = all.iter().filter(|x| x.4 > one_128).count();
    let mult_above_one: usize = all.iter().filter(|x| x.4 > one_128).map(|x| x.1).sum();
    let min_entry = all.iter().min_by(|a, b| a.4.cmp(&b.4)).unwrap();
    let min_hi_128 = all.iter().map(|x| &x.5).min().unwrap();
    let max_entry = all.iter().max_by(|a, b| a.5.cmp(&b.5)).unwrap();

    let lo_str = format_dec_128(&min_entry.4, 25, false);
    let hi_str = format_dec_128(min_hi_128, 25, true);
    let max_str = format_dec_128(&max_entry.5, 8, true);

    println!("  Stage 2 DONE in {:.2}s!", t2.elapsed().as_secs_f64());
    println!("\n================================================================================");
    println!("  100% RIGOROUS CERTIFICATION SUMMARY (deg = {deg})");
    println!("================================================================================");
    println!(
        "  Total wall time          : {:.2}s (pandroots: {:.2}s, Smale bounds: {:.2}s)",
        t0.elapsed().as_secs_f64(),
        st.elapsed_s,
        t2.elapsed().as_secs_f64()
    );
    println!(
        "  pandroots 0.31.0 Rouche  : {}/{} simple roots of Q PASSED (disjoint={}, max_r=2^{})",
        st.certified, q_deg, st.disjoint, st.max_radius_exp
    );
    println!(
        "  Total critical points    : {total_mult}/{} accounted for ({q_deg} simple + 1 cusp of mult {m_tip})",
        deg - 1
    );
    println!("  Discs in |w| <= {r_bound_num}/{r_bound_den}   : {in_bound_count}/{}", all.len());
    println!("  Strictly > 1 (exact Z)   : {above_one_strict}/{} distinct ({mult_above_one}/{} with mult)", all.len(), deg - 1);
    println!("  CERTIFIED GLOBAL MIN     : [{lo_str}, {hi_str}]");
    println!(
        "  Worst critical point     : root #{} (mult={}) at ({:.12}, {:.12})",
        min_entry.0,
        min_entry.1,
        fp_to_f64(&min_entry.2.re, f_bits as i64),
        fp_to_f64(&min_entry.2.im, f_bits as i64)
    );
    println!("  Certified max ratio      : <= {max_str}");

    assert_eq!(in_bound_count, all.len(), "All discs must lie inside R_bound");
    assert_eq!(
        above_one_strict,
        all.len(),
        "Not all critical values were proved strictly > 1!"
    );

    println!("\n  >>> Q.E.D.!! 100% UNCONDITIONALLY CERTIFIED DEGREE-{deg} COUNTEREXAMPLE TO SMALE'S CONJECTURE!! <<<");
}
