//! Sampling distributions for [`crate::RandomizedSearchCV`] and `#[derive(ParamSpace)]` search spaces.

use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// A distribution that can draw one hyperparameter value from a seeded RNG.
///
/// Implemented by [`Choice`], [`Uniform`], [`LogUniform`], [`IntUniform`], and any
/// closure `Fn(&mut ChaCha8Rng) -> T + Send + Sync`.
pub trait Distribution<T>: Send + Sync {
    /// Draw one value.
    fn sample(&self, rng: &mut ChaCha8Rng) -> T;
}

impl<T, F> Distribution<T> for F
where
    F: Fn(&mut ChaCha8Rng) -> T + Send + Sync,
{
    fn sample(&self, rng: &mut ChaCha8Rng) -> T {
        self(rng)
    }
}

/// Uniform `f64` in `[0, 1)` with 53 bits of precision.
#[inline]
pub(crate) fn unit_f64(rng: &mut ChaCha8Rng) -> f64 {
    (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// Uniform choice from a fixed list of values.
#[derive(Debug, Clone)]
pub struct Choice<T>(Vec<T>);

impl<T> Choice<T> {
    /// Build a [`Choice`] distribution. Panics if `values` is empty.
    pub fn new(values: impl IntoIterator<Item = T>) -> Self {
        let values: Vec<T> = values.into_iter().collect();
        assert!(!values.is_empty(), "Choice requires at least one value");
        Self(values)
    }
}

impl<T: Clone + Send + Sync> Distribution<T> for Choice<T> {
    fn sample(&self, rng: &mut ChaCha8Rng) -> T {
        self.0[(rng.next_u64() % self.0.len() as u64) as usize].clone()
    }
}

/// Continuous uniform distribution over `[low, high)`.
#[derive(Debug, Clone, Copy)]
pub struct Uniform {
    low: f64,
    high: f64,
}

impl Uniform {
    /// Uniform over `[low, high)`. Panics unless `low < high` and both are finite.
    pub fn new(low: f64, high: f64) -> Self {
        assert!(
            low.is_finite() && high.is_finite() && low < high,
            "Uniform requires finite low < high"
        );
        Self { low, high }
    }
}

impl Distribution<f64> for Uniform {
    fn sample(&self, rng: &mut ChaCha8Rng) -> f64 {
        self.low + (self.high - self.low) * unit_f64(rng)
    }
}

/// Log-uniform (reciprocal) distribution over `[low, high)`, like `scipy.stats.loguniform`.
#[derive(Debug, Clone, Copy)]
pub struct LogUniform {
    ln_low: f64,
    ln_high: f64,
}

impl LogUniform {
    /// Log-uniform over `[low, high)`. Panics unless `0 < low < high`.
    pub fn new(low: f64, high: f64) -> Self {
        assert!(
            low > 0.0 && high.is_finite() && low < high,
            "LogUniform requires 0 < low < high"
        );
        Self {
            ln_low: low.ln(),
            ln_high: high.ln(),
        }
    }
}

impl Distribution<f64> for LogUniform {
    fn sample(&self, rng: &mut ChaCha8Rng) -> f64 {
        (self.ln_low + (self.ln_high - self.ln_low) * unit_f64(rng)).exp()
    }
}

/// Discrete uniform distribution over the inclusive integer range `[low, high]`.
#[derive(Debug, Clone, Copy)]
pub struct IntUniform {
    low: usize,
    high: usize,
}

impl IntUniform {
    /// Integers in `[low, high]` (inclusive). Panics if `low > high`.
    pub fn new(low: usize, high: usize) -> Self {
        assert!(low <= high, "IntUniform requires low <= high");
        Self { low, high }
    }
}

impl Distribution<usize> for IntUniform {
    fn sample(&self, rng: &mut ChaCha8Rng) -> usize {
        let span = (self.high - self.low) as u64 + 1;
        self.low + (rng.next_u64() % span) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn distributions_stay_in_range() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let u = Uniform::new(-2.0, 3.0);
        let l = LogUniform::new(1e-4, 1e2);
        let i = IntUniform::new(3, 5);
        let c = Choice::new(["a", "b"]);
        let mut seen = [false; 3];
        for _ in 0..500 {
            let v = u.sample(&mut rng);
            assert!((-2.0..3.0).contains(&v));
            let v = l.sample(&mut rng);
            assert!((1e-4..1e2).contains(&v));
            let v = i.sample(&mut rng);
            seen[v - 3] = true;
            assert!(["a", "b"].contains(&c.sample(&mut rng)));
        }
        assert!(
            seen.iter().all(|&s| s),
            "IntUniform must hit both endpoints"
        );
        let closure = |r: &mut ChaCha8Rng| r.next_u64() % 2;
        assert!(closure.sample(&mut rng) < 2);
    }
}
