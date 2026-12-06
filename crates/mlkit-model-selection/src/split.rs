//! Dataset splitting and cross-validation iterators:
//! [`train_test_split`], [`train_test_split_stratified`], [`KFold`], [`StratifiedKFold`],
//! [`GroupKFold`], and [`TimeSeriesSplit`].

use std::collections::BTreeMap;

use mlkit_core::{MlError, Result, SampleSet, TargetSet};
use ndarray::Array1;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Indices belonging to a single train/test fold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Split {
    /// Training sample indices.
    pub train: Vec<usize>,
    /// Validation/test sample indices.
    pub test: Vec<usize>,
}

/// Output of [`train_test_split`] or [`train_test_split_stratified`].
#[derive(Debug, Clone)]
pub struct TrainTestSplit<X, Y> {
    /// Training features.
    pub x_train: X,
    /// Testing features.
    pub x_test: X,
    /// Training targets.
    pub y_train: Y,
    /// Testing targets.
    pub y_test: Y,
}

/// Deterministic Fisher-Yates shuffle using [`ChaCha8Rng`].
pub(crate) fn shuffle_slice<T>(slice: &mut [T], seed: u64) {
    use rand::Rng;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for i in (1..slice.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        slice.swap(i, j);
    }
}

/// Split features `x` and targets `y` into train and test subsets.
///
/// Works seamlessly on both `Array2<f64>` and mixed-type [`mlkit_core::Table`].
pub fn train_test_split<X: SampleSet, Y: TargetSet>(
    x: &X,
    y: &Y,
    test_size: f64,
    seed: Option<u64>,
    shuffle: bool,
) -> Result<TrainTestSplit<X, Y>> {
    let n = x.n_samples();
    if n < 2 {
        return Err(MlError::InvalidSplit(
            "train_test_split requires at least 2 samples".to_owned(),
        ));
    }
    if y.len() != n {
        return Err(MlError::ShapeMismatch(format!(
            "X has {n} samples but y has {}",
            y.len()
        )));
    }
    if !(0.0 < test_size && test_size < 1.0) {
        return Err(MlError::invalid_param(
            "test_size",
            "test_size must be strictly in (0.0, 1.0)",
        ));
    }

    let n_test = ((n as f64) * test_size).round().clamp(1.0, (n - 1) as f64) as usize;
    let n_train = n - n_test;

    let mut indices: Vec<usize> = (0..n).collect();
    if shuffle {
        shuffle_slice(&mut indices, seed.unwrap_or(42));
    }

    let train_idx = &indices[..n_train];
    let test_idx = &indices[n_train..];

    Ok(TrainTestSplit {
        x_train: x.select_rows(train_idx)?,
        x_test: x.select_rows(test_idx)?,
        y_train: y.select_indices(train_idx)?,
        y_test: y.select_indices(test_idx)?,
    })
}

/// Stratified train/test split preserving class proportions from `y`.
pub fn train_test_split_stratified<X: SampleSet>(
    x: &X,
    y: &Array1<usize>,
    test_size: f64,
    seed: u64,
) -> Result<TrainTestSplit<X, Array1<usize>>> {
    let n = x.n_samples();
    if n < 2 {
        return Err(MlError::InvalidSplit(
            "stratified split requires at least 2 samples".to_owned(),
        ));
    }
    if y.len() != n {
        return Err(MlError::ShapeMismatch(format!(
            "X has {n} samples but y has {}",
            y.len()
        )));
    }
    if !(0.0 < test_size && test_size < 1.0) {
        return Err(MlError::invalid_param(
            "test_size",
            "test_size must be strictly in (0.0, 1.0)",
        ));
    }

    let mut by_class: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (idx, &cls) in y.iter().enumerate() {
        by_class.entry(cls).or_default().push(idx);
    }

    let mut train_idx = Vec::new();
    let mut test_idx = Vec::new();
    for (offset, (cls, mut idxs)) in by_class.into_iter().enumerate() {
        if idxs.len() < 2 {
            return Err(MlError::InvalidSplit(format!(
                "class {cls} has only {} sample(s); need at least 2 for stratified split",
                idxs.len()
            )));
        }
        shuffle_slice(&mut idxs, seed.wrapping_add(offset as u64 + 1));
        let k_test = ((idxs.len() as f64) * test_size)
            .round()
            .clamp(1.0, (idxs.len() - 1) as f64) as usize;
        let k_train = idxs.len() - k_test;
        train_idx.extend_from_slice(&idxs[..k_train]);
        test_idx.extend_from_slice(&idxs[k_train..]);
    }

    shuffle_slice(&mut train_idx, seed.wrapping_add(10_000));
    shuffle_slice(&mut test_idx, seed.wrapping_add(20_000));

    Ok(TrainTestSplit {
        x_train: x.select_rows(&train_idx)?,
        x_test: x.select_rows(&test_idx)?,
        y_train: y.select_indices(&train_idx)?,
        y_test: y.select_indices(&test_idx)?,
    })
}

/// K-Folds cross-validator splitting data into `n_splits` consecutive (or shuffled) folds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KFold {
    n_splits: usize,
    shuffle: bool,
    seed: u64,
}

impl KFold {
    /// Create a [`KFold`] splitter with `n_splits` folds (unshuffled by default).
    pub fn new(n_splits: usize) -> Self {
        Self {
            n_splits,
            shuffle: false,
            seed: 42,
        }
    }

    /// Enable or disable shuffling prior to fold partitioning.
    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Set the RNG seed used when `shuffle` is enabled.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Generate `n_splits` train/test [`Split`]s for a dataset of `n_samples` rows.
    pub fn split(&self, n_samples: usize) -> Result<Vec<Split>> {
        if self.n_splits < 2 {
            return Err(MlError::InvalidSplit(
                "KFold requires n_splits >= 2".to_owned(),
            ));
        }
        if n_samples < self.n_splits {
            return Err(MlError::InvalidSplit(format!(
                "cannot create {} folds from {n_samples} samples",
                self.n_splits
            )));
        }

        let mut indices: Vec<usize> = (0..n_samples).collect();
        if self.shuffle {
            shuffle_slice(&mut indices, self.seed);
        }

        let base = n_samples / self.n_splits;
        let rem = n_samples % self.n_splits;
        let mut folds = Vec::with_capacity(self.n_splits);
        let mut start = 0usize;

        for fold in 0..self.n_splits {
            let fold_size = base + usize::from(fold < rem);
            let end = start + fold_size;
            let test = indices[start..end].to_vec();
            let mut train = Vec::with_capacity(n_samples - fold_size);
            train.extend_from_slice(&indices[..start]);
            train.extend_from_slice(&indices[end..]);
            folds.push(Split { train, test });
            start = end;
        }
        Ok(folds)
    }
}

/// Stratified K-Folds cross-validator preserving class distributions in every fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StratifiedKFold {
    n_splits: usize,
    shuffle: bool,
    seed: u64,
}

impl StratifiedKFold {
    /// Create a [`StratifiedKFold`] splitter with `n_splits` folds.
    pub fn new(n_splits: usize) -> Self {
        Self {
            n_splits,
            shuffle: false,
            seed: 42,
        }
    }

    /// Shuffle samples within each class before assigning folds.
    pub fn shuffle(mut self, shuffle: bool) -> Self {
        self.shuffle = shuffle;
        self
    }

    /// Set RNG seed used when shuffling.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    /// Generate `n_splits` stratified train/test [`Split`]s from class labels `y`.
    pub fn split(&self, y: &Array1<usize>) -> Result<Vec<Split>> {
        if self.n_splits < 2 {
            return Err(MlError::InvalidSplit(
                "StratifiedKFold requires n_splits >= 2".to_owned(),
            ));
        }
        let n_samples = y.len();
        if n_samples < self.n_splits {
            return Err(MlError::InvalidSplit(format!(
                "cannot create {} folds from {n_samples} samples",
                self.n_splits
            )));
        }

        let mut by_class: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (i, &cls) in y.iter().enumerate() {
            by_class.entry(cls).or_default().push(i);
        }

        for (&cls, idxs) in &by_class {
            if idxs.len() < self.n_splits {
                return Err(MlError::InvalidSplit(format!(
                    "class {cls} has only {} members, fewer than n_splits ({})",
                    idxs.len(),
                    self.n_splits
                )));
            }
        }

        let mut test_folds: Vec<Vec<usize>> = vec![Vec::new(); self.n_splits];
        for (offset, (_, mut idxs)) in by_class.into_iter().enumerate() {
            if self.shuffle {
                shuffle_slice(&mut idxs, self.seed.wrapping_add(offset as u64 + 1));
            }
            for (pos, sample_idx) in idxs.into_iter().enumerate() {
                test_folds[pos % self.n_splits].push(sample_idx);
            }
        }

        let mut splits = Vec::with_capacity(self.n_splits);
        for fold in 0..self.n_splits {
            let mut test = test_folds[fold].clone();
            test.sort_unstable();
            let mut train = Vec::with_capacity(n_samples - test.len());
            for (other_fold, idxs) in test_folds.iter().enumerate() {
                if other_fold != fold {
                    train.extend_from_slice(idxs);
                }
            }
            train.sort_unstable();
            splits.push(Split { train, test });
        }
        Ok(splits)
    }
}

/// Group-aware K-Folds ensuring the same group never appears in both train and test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupKFold {
    n_splits: usize,
}

impl GroupKFold {
    /// Create a [`GroupKFold`] splitter.
    pub fn new(n_splits: usize) -> Self {
        Self { n_splits }
    }

    /// Generate `n_splits` group-disjoint [`Split`]s using greedy balanced bin packing.
    pub fn split(&self, groups: &[usize]) -> Result<Vec<Split>> {
        if self.n_splits < 2 {
            return Err(MlError::InvalidSplit(
                "GroupKFold requires n_splits >= 2".to_owned(),
            ));
        }
        let mut by_group: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (idx, &g) in groups.iter().enumerate() {
            by_group.entry(g).or_default().push(idx);
        }
        if by_group.len() < self.n_splits {
            return Err(MlError::InvalidSplit(format!(
                "only {} distinct groups available for {} splits",
                by_group.len(),
                self.n_splits
            )));
        }

        // Assign largest groups first to the currently lightest fold
        let mut group_lists: Vec<Vec<usize>> = by_group.into_values().collect();
        group_lists.sort_by_key(|g| std::cmp::Reverse(g.len()));

        let mut fold_tests: Vec<Vec<usize>> = vec![Vec::new(); self.n_splits];
        for g in group_lists {
            let lightest = fold_tests
                .iter()
                .enumerate()
                .min_by_key(|(_, v)| v.len())
                .map_or(0, |(i, _)| i);
            fold_tests[lightest].extend(g);
        }

        let n_samples = groups.len();
        let mut splits = Vec::with_capacity(self.n_splits);
        for fold in 0..self.n_splits {
            let mut test = fold_tests[fold].clone();
            test.sort_unstable();
            let mut train = Vec::with_capacity(n_samples - test.len());
            for (other, idxs) in fold_tests.iter().enumerate() {
                if other != fold {
                    train.extend_from_slice(idxs);
                }
            }
            train.sort_unstable();
            splits.push(Split { train, test });
        }
        Ok(splits)
    }
}

/// Expanding-window (or sliding-window) time-series cross-validator preserving temporal order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimeSeriesSplit {
    n_splits: usize,
    max_train_size: Option<usize>,
    gap: usize,
}

impl TimeSeriesSplit {
    /// Create a [`TimeSeriesSplit`] with `n_splits` forward-chaining folds.
    pub fn new(n_splits: usize) -> Self {
        Self {
            n_splits,
            max_train_size: None,
            gap: 0,
        }
    }

    /// Limit training window to the most recent `max_train_size` observations.
    pub fn max_train_size(mut self, size: usize) -> Self {
        self.max_train_size = Some(size);
        self
    }

    /// Number of samples skipped between the end of train and the start of test.
    pub fn gap(mut self, gap: usize) -> Self {
        self.gap = gap;
        self
    }

    /// Generate forward-chaining temporal [`Split`]s.
    pub fn split(&self, n_samples: usize) -> Result<Vec<Split>> {
        if self.n_splits < 1 {
            return Err(MlError::InvalidSplit(
                "TimeSeriesSplit requires n_splits >= 1".to_owned(),
            ));
        }
        let n_folds = self.n_splits + 1;
        if n_samples < n_folds {
            return Err(MlError::InvalidSplit(format!(
                "TimeSeriesSplit requires at least {} samples for {} splits",
                n_folds, self.n_splits
            )));
        }

        let test_size = n_samples / n_folds;
        let mut splits = Vec::with_capacity(self.n_splits);

        for i in 0..self.n_splits {
            let test_start = n_samples - (self.n_splits - i) * test_size;
            let test_end = test_start + test_size;
            if test_start <= self.gap {
                return Err(MlError::InvalidSplit(
                    "gap is too large for the dataset size and n_splits".to_owned(),
                ));
            }
            let train_end = test_start - self.gap;
            let train_start = match self.max_train_size {
                Some(max) => train_end.saturating_sub(max),
                None => 0,
            };
            splits.push(Split {
                train: (train_start..train_end).collect(),
                test: (test_start..test_end).collect(),
            });
        }
        Ok(splits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn stratified_kfold_preserves_class_ratios() {
        let y = array![0usize, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
        let splits = StratifiedKFold::new(3)
            .shuffle(true)
            .seed(7)
            .split(&y)
            .unwrap();
        assert_eq!(splits.len(), 3);
        for s in &splits {
            assert_eq!(s.test.len(), 4);
            let ones = s.test.iter().filter(|&&i| y[i] == 1).count();
            assert_eq!(ones, 2);
        }
    }

    #[test]
    fn group_kfold_never_leaks_groups() {
        let groups = [0, 0, 1, 1, 2, 2, 3, 3];
        let splits = GroupKFold::new(2).split(&groups).unwrap();
        for s in &splits {
            let train_groups: std::collections::HashSet<_> =
                s.train.iter().map(|&i| groups[i]).collect();
            for &ti in &s.test {
                assert!(!train_groups.contains(&groups[ti]));
            }
        }
    }

    #[test]
    fn time_series_split_respects_order_and_gap() {
        let splits = TimeSeriesSplit::new(3).gap(1).split(12).unwrap();
        assert_eq!(splits.len(), 3);
        for s in &splits {
            assert!(*s.train.last().unwrap() + 1 < s.test[0]);
        }
    }
}
