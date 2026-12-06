//! Speculative sampling: checking drafted tokens so the output has exactly
//! the distribution plain sampling gives (Leviathan et al. 2023, Chen et al.
//! 2023). Hardware-independent; every backend's drafting uses it.
//!
//! A draft `x` was drawn from the drafter's distribution `q`; the main model
//! gives `p` (the same sampling settings applied to its logits). Accept `x`
//! with probability `min(1, p(x) / q(x))`; otherwise draw the replacement
//! from `max(0, p - q)`, normalized. Whatever `q` is, the token that comes
//! out is distributed as `p`. When every draft is accepted, the next token is
//! drawn from the main model's `p` after the last draft, as plain sampling
//! would. With temperature 0 both are single tokens, and this is greedy
//! checking: keep the draft if it is the main model's choice.

use crate::sampling::Dist;

/// The outcome of checking one draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    Accept,
    /// Rejected; this token takes its place (and the step ends).
    Replace(u32),
}

/// Check draft `x`, drawn from `q`, against the main model's `p`. `u` and
/// `u2` are independent uniform numbers in [0, 1) (`u2` is only used on
/// rejection).
pub fn check(p: &Dist, q: &Dist, x: u32, u: f64, u2: f64) -> Check {
    let px = p.prob(x);
    let qx = q.prob(x);
    // q(x) > 0 for a token drawn from q; guard anyway (accept only what p allows)
    if qx > 0.0 && (px >= qx || u * qx < px) {
        return Check::Accept;
    }
    Check::Replace(residual(p, q, u2))
}

/// Draw from `max(0, p - q)` normalized. If that is all zeros (p and q equal
/// up to rounding, so a rejection could only come from rounding), draw from
/// `p` instead.
pub fn residual(p: &Dist, q: &Dist, u: f64) -> u32 {
    // q's probabilities by id: one pass over each list (a search per id
    // would cost |p|·|q|, the vocabulary squared for wide distributions)
    let qp: std::collections::HashMap<u32, f64> = q.ids.iter().zip(&q.probs).map(|(&id, &qq)| (id, qq / q.mass)).collect();
    let r: Vec<f64> = p.ids.iter().zip(&p.probs).map(|(&id, &pp)| (pp / p.mass - qp.get(&id).copied().unwrap_or(0.0)).max(0.0)).collect();
    let total: f64 = r.iter().sum();
    if !(total > 0.0) {
        return p.draw(u);
    }
    let mut x = u * total;
    for (j, &v) in r.iter().enumerate() {
        if x < v {
            return p.ids[j];
        }
        x -= v;
    }
    // rounding: the last candidate with weight
    let j = r.iter().rposition(|&v| v > 0.0).unwrap_or(0);
    p.ids[j]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling::Rng;

    fn dist(pairs: &[(u32, f64)]) -> Dist {
        let mass = pairs.iter().map(|p| p.1).sum();
        Dist { ids: pairs.iter().map(|p| p.0).collect(), probs: pairs.iter().map(|p| p.1).collect(), mass, fixed: false }
    }

    /// Draw x from q, check against p: the output must follow p, for several
    /// shapes of q (close to p, far from it, missing p's tokens, extra ones).
    #[test]
    fn output_follows_p() {
        let p = dist(&[(3, 0.5), (1, 0.3), (7, 0.15), (2, 0.05)]);
        let qs = [
            dist(&[(3, 0.4), (1, 0.4), (7, 0.1), (2, 0.1)]),
            dist(&[(9, 0.7), (3, 0.2), (2, 0.1)]),
            dist(&[(1, 1.0)]),
            dist(&[(3, 0.5), (1, 0.3), (7, 0.15), (2, 0.05)]),
            // not normalized: mass 0.8
            dist(&[(7, 0.6), (3, 0.2)]),
        ];
        let n = 400_000;
        for (qi, q) in qs.iter().enumerate() {
            let mut rng = Rng::new(11 + qi as u64);
            let mut counts = [0usize; 10];
            for _ in 0..n {
                let x = q.draw(rng.next_f64());
                let out = match check(&p, q, x, rng.next_f64(), rng.next_f64()) {
                    Check::Accept => x,
                    Check::Replace(y) => y,
                };
                counts[out as usize] += 1;
            }
            for id in 0..10u32 {
                let want = p.prob(id);
                let got = counts[id as usize] as f64 / n as f64;
                // 5 standard deviations of a binomial share
                let sd = (want * (1.0 - want) / n as f64).sqrt();
                assert!((got - want).abs() <= 5.0 * sd + 1e-12, "q {qi}, token {id}: {got} vs {want}");
            }
        }
    }

    #[test]
    fn greedy_is_exact_match() {
        let p = Dist { ids: vec![5], probs: vec![1.0], mass: 1.0, fixed: true };
        let same = Dist { ids: vec![5], probs: vec![1.0], mass: 1.0, fixed: true };
        let other = Dist { ids: vec![4], probs: vec![1.0], mass: 1.0, fixed: true };
        for u in [0.0, 0.5, 0.999] {
            assert_eq!(check(&p, &same, 5, u, u), Check::Accept);
            assert_eq!(check(&p, &other, 4, u, u), Check::Replace(5));
        }
    }
}
