use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::drift::{ExactFloatSum, WelfordState};

/// Maximum number of slice dimensions evaluated in a single diff.
pub const MAX_SHAPLEY_DIMS: usize = 8;
/// Maximum number of metric columns evaluated in a single diff.
pub const MAX_SHAPLEY_METRICS: usize = 4;
/// Maximum distinct slice keys tracked per dimension before marking it overflowed.
pub const MAX_SHAPLEY_SLICES_PER_DIM: usize = 4096;

/// Per-slice streaming accumulator combining row count and Welford numeric moments.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SliceAccum {
    pub row_count: u64,
    pub welford: WelfordState,
}

/// Supported aggregate metrics for exact midpoint slice decomposition.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ShapleyMetric {
    Count,
    Sum,
    Avg,
    PopVariance,
}

/// Per-slice attribution result within a [`DimensionAttributionReport`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SliceAttributionResult {
    pub slice_key: String,
    pub contribution: f64,
    pub rate_effect: Option<f64>,
    pub mix_effect: Option<f64>,
    pub left_count: u64,
    pub right_count: u64,
    pub left_mean: Option<f64>,
    pub right_mean: Option<f64>,
}

/// Exact midpoint slice decomposition report for one `(dimension, metric)` pair.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DimensionAttributionReport {
    pub dimension: String,
    pub metric_col: Option<String>,
    pub metric: ShapleyMetric,
    pub delta_total: f64,
    pub residual: f64,
    pub simpson_flag: bool,
    pub overflowed: bool,
    pub status_unknown: bool,
    pub slices: Vec<SliceAttributionResult>,
}

/// Computes the exact $O(1)$-per-slice midpoint decomposition for `(dimension, metric)`.
///
/// For `AVG` and `PopVariance`, if either side has zero finite observations (`N_L == 0 || N_R == 0`),
/// `status_unknown` is set to `true` and contributions default to `0.0`.
#[must_use]
pub fn decompose_dimension_midpoint(
    dimension: &str,
    metric_col: Option<&str>,
    metric: ShapleyMetric,
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> DimensionAttributionReport {
    let mut keys: Vec<&String> = left_slices.keys().collect();
    for k in right_slices.keys() {
        if !left_slices.contains_key(k) {
            keys.push(k);
        }
    }
    keys.sort();

    if keys.len() > MAX_SHAPLEY_SLICES_PER_DIM {
        return DimensionAttributionReport {
            dimension: dimension.to_owned(),
            metric_col: metric_col.map(str::to_owned),
            metric,
            delta_total: 0.0,
            residual: 0.0,
            simpson_flag: false,
            overflowed: true,
            status_unknown: true,
            slices: Vec::new(),
        };
    }

    match metric {
        ShapleyMetric::Count => {
            decompose_count(dimension, metric_col, &keys, left_slices, right_slices)
        }
        ShapleyMetric::Sum => {
            decompose_sum(dimension, metric_col, &keys, left_slices, right_slices)
        }
        ShapleyMetric::Avg => {
            decompose_avg(dimension, metric_col, &keys, left_slices, right_slices)
        }
        ShapleyMetric::PopVariance => {
            decompose_pop_variance(dimension, metric_col, &keys, left_slices, right_slices)
        }
    }
}

fn slice_counts_and_means(
    left: Option<&SliceAccum>,
    right: Option<&SliceAccum>,
    use_row_count: bool,
) -> (u64, u64, Option<f64>, Option<f64>) {
    let l_w = left.map(|s| &s.welford);
    let r_w = right.map(|s| &s.welford);
    let lc = if use_row_count {
        left.map_or(0, |s| s.row_count)
    } else {
        l_w.map_or(0, |w| w.count)
    };
    let rc = if use_row_count {
        right.map_or(0, |s| s.row_count)
    } else {
        r_w.map_or(0, |w| w.count)
    };
    let lm = l_w.filter(|w| w.count > 0).map(WelfordState::exact_mean);
    let rm = r_w.filter(|w| w.count > 0).map(WelfordState::exact_mean);
    (lc, rc, lm, rm)
}

fn sort_slices(slices: &mut [SliceAttributionResult]) {
    slices.sort_by(|a, b| {
        b.contribution
            .abs()
            .total_cmp(&a.contribution.abs())
            .then_with(|| a.slice_key.cmp(&b.slice_key))
    });
}

fn decompose_count(
    dimension: &str,
    metric_col: Option<&str>,
    keys: &[&String],
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> DimensionAttributionReport {
    let mut n_l = 0u64;
    let mut n_r = 0u64;
    let mut sum_phi = ExactFloatSum::default();
    let mut slices = Vec::with_capacity(keys.len());

    for &key in keys {
        let l = left_slices.get(key);
        let r = right_slices.get(key);
        let (lc, rc, lm, rm) = slice_counts_and_means(l, r, true);
        n_l = n_l.saturating_add(lc);
        n_r = n_r.saturating_add(rc);
        let phi = (rc as f64) - (lc as f64);
        sum_phi.add(phi);
        slices.push(SliceAttributionResult {
            slice_key: key.clone(),
            contribution: phi,
            rate_effect: None,
            mix_effect: None,
            left_count: lc,
            right_count: rc,
            left_mean: lm,
            right_mean: rm,
        });
    }

    let delta_total = (n_r as f64) - (n_l as f64);
    let residual = delta_total - sum_phi.total();
    sort_slices(&mut slices);

    DimensionAttributionReport {
        dimension: dimension.to_owned(),
        metric_col: metric_col.map(str::to_owned),
        metric: ShapleyMetric::Count,
        delta_total,
        residual,
        simpson_flag: false,
        overflowed: false,
        status_unknown: false,
        slices,
    }
}

fn any_nan_in_slices(
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> bool {
    left_slices.values().any(|s| s.welford.nan_count > 0)
        || right_slices.values().any(|s| s.welford.nan_count > 0)
}

fn decompose_sum(
    dimension: &str,
    metric_col: Option<&str>,
    keys: &[&String],
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> DimensionAttributionReport {
    let mut total_l = ExactFloatSum::default();
    let mut total_r = ExactFloatSum::default();
    let mut sum_phi = ExactFloatSum::default();
    let mut slices = Vec::with_capacity(keys.len());

    for &key in keys {
        let l = left_slices.get(key);
        let r = right_slices.get(key);
        let (lc, rc, lm, rm) = slice_counts_and_means(l, r, false);
        let sl = l.map_or(0.0, |s| s.welford.exact_sum());
        let sr = r.map_or(0.0, |s| s.welford.exact_sum());
        total_l.add(sl);
        total_r.add(sr);
        let phi = sr - sl;
        sum_phi.add(phi);
        slices.push(SliceAttributionResult {
            slice_key: key.clone(),
            contribution: phi,
            rate_effect: None,
            mix_effect: None,
            left_count: lc,
            right_count: rc,
            left_mean: lm,
            right_mean: rm,
        });
    }

    let delta_total = total_r.total() - total_l.total();
    let residual = delta_total - sum_phi.total();
    sort_slices(&mut slices);

    DimensionAttributionReport {
        dimension: dimension.to_owned(),
        metric_col: metric_col.map(str::to_owned),
        metric: ShapleyMetric::Sum,
        delta_total,
        residual,
        simpson_flag: false,
        overflowed: false,
        status_unknown: any_nan_in_slices(left_slices, right_slices),
        slices,
    }
}

fn unknown_slices_report(
    dimension: &str,
    metric_col: Option<&str>,
    metric: ShapleyMetric,
    keys: &[&String],
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> DimensionAttributionReport {
    let mut slices = Vec::with_capacity(keys.len());
    for &key in keys {
        let (lc, rc, lm, rm) =
            slice_counts_and_means(left_slices.get(key), right_slices.get(key), false);
        slices.push(SliceAttributionResult {
            slice_key: key.clone(),
            contribution: 0.0,
            rate_effect: None,
            mix_effect: None,
            left_count: lc,
            right_count: rc,
            left_mean: lm,
            right_mean: rm,
        });
    }
    DimensionAttributionReport {
        dimension: dimension.to_owned(),
        metric_col: metric_col.map(str::to_owned),
        metric,
        delta_total: 0.0,
        residual: 0.0,
        simpson_flag: false,
        overflowed: false,
        status_unknown: true,
        slices,
    }
}

fn decompose_avg(
    dimension: &str,
    metric_col: Option<&str>,
    keys: &[&String],
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> DimensionAttributionReport {
    let mut n_l = 0u64;
    let mut n_r = 0u64;
    let mut sum_l = ExactFloatSum::default();
    let mut sum_r = ExactFloatSum::default();

    for &key in keys {
        if let Some(l) = left_slices.get(key)
            && l.welford.count > 0
        {
            n_l = n_l.saturating_add(l.welford.count);
            sum_l.add(l.welford.exact_sum());
        }
        if let Some(r) = right_slices.get(key)
            && r.welford.count > 0
        {
            n_r = n_r.saturating_add(r.welford.count);
            sum_r.add(r.welford.exact_sum());
        }
    }

    if n_l == 0 || n_r == 0 {
        return unknown_slices_report(
            dimension,
            metric_col,
            ShapleyMetric::Avg,
            keys,
            left_slices,
            right_slices,
        );
    }

    let n_l_f = n_l as f64;
    let n_r_f = n_r as f64;
    let n_bar = 0.5 * (n_l_f + n_r_f);
    let mu_l = sum_l.total() / n_l_f;
    let mu_r = sum_r.total() / n_r_f;
    let mu_bar = 0.5 * (mu_l + mu_r);
    let delta_total = mu_r - mu_l;

    let mut sum_phi = ExactFloatSum::default();
    let mut slices = Vec::with_capacity(keys.len());
    let mut has_paired_nonzero_diff = false;
    let mut all_paired_opposite = true;

    for &key in keys {
        let (lc, rc, lm, rm) =
            slice_counts_and_means(left_slices.get(key), right_slices.get(key), false);
        let l_term = (lc as f64) * (lm.unwrap_or(0.0) - mu_bar);
        let r_term = (rc as f64) * (rm.unwrap_or(0.0) - mu_bar);
        let phi = (r_term - l_term) / n_bar;
        sum_phi.add(phi);

        let w_l = (lc as f64) / n_bar;
        let w_r = (rc as f64) / n_bar;
        let (rate_effect, mix_effect) = match (lm, rm) {
            (Some(ml), Some(mr)) => {
                let w_bar = 0.5 * (w_l + w_r);
                let slice_delta = mr - ml;
                if slice_delta != 0.0 {
                    has_paired_nonzero_diff = true;
                    if delta_total == 0.0 || slice_delta.signum() == delta_total.signum() {
                        all_paired_opposite = false;
                    }
                }
                let rate = w_bar * slice_delta;
                let mix = (w_r - w_l) * (0.5 * (ml + mr) - mu_bar);
                (rate, mix)
            }
            (None, Some(mr)) => (0.0, w_r * (mr - mu_bar)),
            (Some(ml), None) => (0.0, -w_l * (ml - mu_bar)),
            (None, None) => (0.0, 0.0),
        };

        slices.push(SliceAttributionResult {
            slice_key: key.clone(),
            contribution: phi,
            rate_effect: Some(rate_effect),
            mix_effect: Some(mix_effect),
            left_count: lc,
            right_count: rc,
            left_mean: lm,
            right_mean: rm,
        });
    }

    let residual = delta_total - sum_phi.total();
    let simpson_flag = delta_total != 0.0 && has_paired_nonzero_diff && all_paired_opposite;
    sort_slices(&mut slices);

    DimensionAttributionReport {
        dimension: dimension.to_owned(),
        metric_col: metric_col.map(str::to_owned),
        metric: ShapleyMetric::Avg,
        delta_total,
        residual,
        simpson_flag,
        overflowed: false,
        status_unknown: any_nan_in_slices(left_slices, right_slices),
        slices,
    }
}

fn decompose_pop_variance(
    dimension: &str,
    metric_col: Option<&str>,
    keys: &[&String],
    left_slices: &BTreeMap<String, SliceAccum>,
    right_slices: &BTreeMap<String, SliceAccum>,
) -> DimensionAttributionReport {
    let mut n_l = 0u64;
    let mut n_r = 0u64;
    let mut sum_l = ExactFloatSum::default();
    let mut sum_r = ExactFloatSum::default();

    for &key in keys {
        if let Some(l) = left_slices.get(key)
            && l.welford.count > 0
        {
            n_l = n_l.saturating_add(l.welford.count);
            sum_l.add(l.welford.exact_sum());
        }
        if let Some(r) = right_slices.get(key)
            && r.welford.count > 0
        {
            n_r = n_r.saturating_add(r.welford.count);
            sum_r.add(r.welford.exact_sum());
        }
    }

    if n_l == 0 || n_r == 0 {
        return unknown_slices_report(
            dimension,
            metric_col,
            ShapleyMetric::PopVariance,
            keys,
            left_slices,
            right_slices,
        );
    }

    let n_l_f = n_l as f64;
    let n_r_f = n_r as f64;
    let n_bar = 0.5 * (n_l_f + n_r_f);
    let mu_l = sum_l.total() / n_l_f;
    let mu_r = sum_r.total() / n_r_f;
    let mu_bar = 0.5 * (mu_l + mu_r);

    let mut z_l_total = ExactFloatSum::default();
    let mut z_r_total = ExactFloatSum::default();
    let mut var_l_num = ExactFloatSum::default();
    let mut var_r_num = ExactFloatSum::default();

    for &key in keys {
        if let Some(l) = left_slices.get(key)
            && l.welford.count > 0
        {
            let n = l.welford.count as f64;
            let m2 = l.welford.m2.max(0.0);
            let lm = l.welford.exact_mean();
            let d_bar = lm - mu_bar;
            let d_side = lm - mu_l;
            z_l_total.add(m2 + n * d_bar * d_bar);
            var_l_num.add(m2 + n * d_side * d_side);
        }
        if let Some(r) = right_slices.get(key)
            && r.welford.count > 0
        {
            let n = r.welford.count as f64;
            let m2 = r.welford.m2.max(0.0);
            let rm = r.welford.exact_mean();
            let d_bar = rm - mu_bar;
            let d_side = rm - mu_r;
            z_r_total.add(m2 + n * d_bar * d_bar);
            var_r_num.add(m2 + n * d_side * d_side);
        }
    }

    let var_l = var_l_num.total() / n_l_f;
    let var_r = var_r_num.total() / n_r_f;
    let delta_total = var_r - var_l;
    let g_bar = 0.5 * (z_l_total.total() / n_l_f + z_r_total.total() / n_r_f);

    let mut sum_phi = ExactFloatSum::default();
    let mut slices = Vec::with_capacity(keys.len());

    for &key in keys {
        let l = left_slices.get(key);
        let r = right_slices.get(key);
        let (lc, rc, lm, rm) = slice_counts_and_means(l, r, false);
        let z_l = l.filter(|s| s.welford.count > 0).map_or(0.0, |s| {
            let d = s.welford.exact_mean() - mu_bar;
            s.welford.m2.max(0.0) + (s.welford.count as f64) * d * d
        });
        let z_r = r.filter(|s| s.welford.count > 0).map_or(0.0, |s| {
            let d = s.welford.exact_mean() - mu_bar;
            s.welford.m2.max(0.0) + (s.welford.count as f64) * d * d
        });
        let phi = ((z_r - z_l) - g_bar * ((rc as f64) - (lc as f64))) / n_bar;
        sum_phi.add(phi);
        slices.push(SliceAttributionResult {
            slice_key: key.clone(),
            contribution: phi,
            rate_effect: None,
            mix_effect: None,
            left_count: lc,
            right_count: rc,
            left_mean: lm,
            right_mean: rm,
        });
    }

    let residual = delta_total - sum_phi.total();
    sort_slices(&mut slices);

    DimensionAttributionReport {
        dimension: dimension.to_owned(),
        metric_col: metric_col.map(str::to_owned),
        metric: ShapleyMetric::PopVariance,
        delta_total,
        residual,
        simpson_flag: false,
        overflowed: false,
        status_unknown: any_nan_in_slices(left_slices, right_slices),
        slices,
    }
}

/// Exact $O(K)$ closed-form single-table Shapley values for `AVG` over `K` observations
/// (`arXiv:2608.23087`, coalition game $v(S) = \frac{1}{|S|} \sum_{j \in S} x_j$ with $v(\emptyset) = 0$).
#[must_use]
pub fn single_table_avg_shapley(values: &[f64]) -> Vec<f64> {
    let k = values.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![values[0]];
    }
    let kf = k as f64;
    let mut harmonic = 0.0;
    for s in 1..=k {
        harmonic += 1.0 / (s as f64);
    }
    let mut sum_all = ExactFloatSum::default();
    for &x in values {
        sum_all.add(x);
    }
    let s1 = sum_all.total();
    let self_coeff = harmonic / kf;
    let other_coeff = (harmonic - 1.0) / (kf * (kf - 1.0));

    values
        .iter()
        .map(|&x| self_coeff * x - other_coeff * (s1 - x))
        .collect()
}

/// Exact $O(K)$ closed-form single-table Shapley values for population variance `VAR_POP`
/// over `K` observations (`arXiv:2608.23087`).
#[must_use]
pub fn single_table_pop_var_shapley(values: &[f64]) -> Vec<f64> {
    single_table_var_shapley_with_kernel(
        values,
        |s| {
            if s < 2 {
                0.0
            } else {
                let sf = s as f64;
                (sf - 1.0) / (sf * sf)
            }
        },
        |s| {
            if s < 2 {
                0.0
            } else {
                let sf = s as f64;
                -2.0 / (sf * sf)
            }
        },
    )
}

/// Exact $O(K)$ closed-form single-table Shapley values for unbiased sample variance `VAR_SAMP`
/// over `K` observations (`arXiv:2608.23087`).
#[must_use]
pub fn single_table_sample_var_shapley(values: &[f64]) -> Vec<f64> {
    single_table_var_shapley_with_kernel(
        values,
        |s| if s < 2 { 0.0 } else { 1.0 / (s as f64) },
        |s| {
            if s < 2 {
                0.0
            } else {
                let sf = s as f64;
                -2.0 / (sf * (sf - 1.0))
            }
        },
    )
}

fn single_table_var_shapley_with_kernel<F1, F2>(values: &[f64], c1: F1, c2: F2) -> Vec<f64>
where
    F1: Fn(usize) -> f64,
    F2: Fn(usize) -> f64,
{
    let k = values.len();
    if k == 0 {
        return Vec::new();
    }
    if k == 1 {
        return vec![0.0];
    }

    let kf = k as f64;
    let mut w_self_sq = 0.0;
    let mut w_other_sq = 0.0;
    let mut w_self_other = 0.0;
    let mut w_other_pair = 0.0;

    for s in 0..k {
        let sf = s as f64;
        w_self_sq += c1(s + 1);
        if s >= 1 {
            w_other_sq += (sf / (kf - 1.0)) * (c1(s + 1) - c1(s));
            w_self_other += (sf / (kf - 1.0)) * c2(s + 1);
        }
        if s >= 2 && k >= 3 {
            w_other_pair += ((sf * (sf - 1.0)) / ((kf - 1.0) * (kf - 2.0))) * (c2(s + 1) - c2(s));
        }
    }

    w_self_sq /= kf;
    w_other_sq /= kf;
    w_self_other /= kf;
    w_other_pair /= kf;

    let mut sum_raw = ExactFloatSum::default();
    for &x in values {
        sum_raw.add(x);
    }
    let mean = sum_raw.total() / kf;

    let mut sum_1 = ExactFloatSum::default();
    let mut sum_2 = ExactFloatSum::default();
    for &x in values {
        let xc = x - mean;
        sum_1.add(xc);
        sum_2.add(xc * xc);
    }
    let s1 = sum_1.total();
    let s2 = sum_2.total();

    values
        .iter()
        .map(|&x| {
            let xc = x - mean;
            let x2 = xc * xc;
            let rem_1 = s1 - xc;
            let rem_2 = s2 - x2;
            let rem_pairs = 0.5 * (rem_1 * rem_1 - rem_2);
            w_self_sq * x2
                + w_other_sq * rem_2
                + w_self_other * (xc * rem_1)
                + w_other_pair * rem_pairs
        })
        .collect()
}

#[cfg(test)]
#[cfg_attr(test, allow(clippy::unwrap_used))]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn make_accum(vals: &[f64]) -> SliceAccum {
        let mut w = WelfordState::default();
        for &v in vals {
            w.update(v);
        }
        SliceAccum {
            row_count: vals.len() as u64,
            welford: w,
        }
    }

    #[test]
    fn guards_zero_count_on_either_side() {
        let empty = BTreeMap::new();
        let mut right = BTreeMap::new();
        right.insert("us".to_owned(), make_accum(&[10.0, 20.0]));

        let avg_rep = decompose_dimension_midpoint(
            "country",
            Some("amt"),
            ShapleyMetric::Avg,
            &empty,
            &right,
        );
        assert!(avg_rep.status_unknown);
        assert_eq!(avg_rep.delta_total, 0.0);

        let var_rep = decompose_dimension_midpoint(
            "country",
            Some("amt"),
            ShapleyMetric::PopVariance,
            &empty,
            &right,
        );
        assert!(var_rep.status_unknown);
        assert_eq!(var_rep.delta_total, 0.0);
    }

    #[test]
    fn simpsons_paradox_is_detected() {
        let mut left = BTreeMap::new();
        left.insert("A".to_owned(), make_accum(&vec![100.0; 90]));
        left.insert("B".to_owned(), make_accum(&[10.0; 10]));

        let mut right = BTreeMap::new();
        right.insert("A".to_owned(), make_accum(&[102.0; 10]));
        right.insert("B".to_owned(), make_accum(&vec![12.0; 90]));

        let rep = decompose_dimension_midpoint(
            "segment",
            Some("score"),
            ShapleyMetric::Avg,
            &left,
            &right,
        );
        assert!(!rep.status_unknown);
        assert!(rep.delta_total < 0.0);
        assert!(rep.simpson_flag);
        assert!(rep.residual.abs() <= 1e-9 * rep.delta_total.abs().max(1.0));
    }

    #[test]
    fn overflow_marks_dimension_overflowed() {
        let mut left = BTreeMap::new();
        for i in 0..=MAX_SHAPLEY_SLICES_PER_DIM {
            left.insert(format!("k{i}"), make_accum(&[1.0]));
        }
        let rep = decompose_dimension_midpoint(
            "high_card",
            None,
            ShapleyMetric::Count,
            &left,
            &BTreeMap::new(),
        );
        assert!(rep.overflowed);
        assert!(rep.status_unknown);
        assert!(rep.slices.is_empty());
    }

    #[test]
    fn avg_rate_plus_mix_equals_contribution_when_counts_differ() {
        let mut left = BTreeMap::new();
        left.insert("A".to_owned(), make_accum(&[10.0; 10]));
        left.insert("B".to_owned(), make_accum(&[20.0; 30]));

        let mut right = BTreeMap::new();
        right.insert("A".to_owned(), make_accum(&[15.0; 50]));
        right.insert("C".to_owned(), make_accum(&[30.0; 50]));

        let rep =
            decompose_dimension_midpoint("segment", Some("val"), ShapleyMetric::Avg, &left, &right);
        assert!(!rep.status_unknown);
        for slice in &rep.slices {
            let rate = slice.rate_effect.unwrap();
            let mix = slice.mix_effect.unwrap();
            assert!(
                (rate + mix - slice.contribution).abs() <= 1e-12,
                "slice {}: rate ({rate}) + mix ({mix}) != phi ({})",
                slice.slice_key,
                slice.contribution
            );
        }
    }

    #[test]
    fn nan_count_marks_sum_avg_and_pop_variance_unknown() {
        let mut left = BTreeMap::new();
        left.insert("A".to_owned(), make_accum(&[10.0, f64::NAN]));

        let mut right = BTreeMap::new();
        right.insert("A".to_owned(), make_accum(&[12.0, 14.0]));

        for metric in [
            ShapleyMetric::Sum,
            ShapleyMetric::Avg,
            ShapleyMetric::PopVariance,
        ] {
            let rep = decompose_dimension_midpoint("segment", Some("val"), metric, &left, &right);
            assert!(
                rep.status_unknown,
                "expected status_unknown=true when nan_count > 0 for {metric:?}"
            );
        }

        let count_rep =
            decompose_dimension_midpoint("segment", None, ShapleyMetric::Count, &left, &right);
        assert!(!count_rep.status_unknown);
    }

    #[test]
    fn single_table_var_shapley_handles_large_offset_without_cancellation() {
        let values = [1e9, 1e9 + 1.0, 1e9 + 2.0];

        let pv_closed = single_table_pop_var_shapley(&values);
        let pv_oracle = brute_force_shapley(&values, pop_var);
        for (a, b) in pv_closed.iter().zip(pv_oracle.iter()) {
            assert!((a - b).abs() <= 1e-9, "pop_var mismatch: {a} vs {b}");
        }

        let sv_closed = single_table_sample_var_shapley(&values);
        let sv_oracle = brute_force_shapley(&values, sample_var);
        for (a, b) in sv_closed.iter().zip(sv_oracle.iter()) {
            assert!((a - b).abs() <= 1e-9, "sample_var mismatch: {a} vs {b}");
        }
    }

    fn brute_force_shapley<F>(values: &[f64], v_fn: F) -> Vec<f64>
    where
        F: Fn(&[f64]) -> f64,
    {
        let k = values.len();
        let mut fact = vec![1usize; k + 1];
        for i in 1..=k {
            fact[i] = fact[i - 1] * i;
        }
        let mut phi = vec![0.0; k];
        for mask in 0..(1usize << k) {
            let s = mask.count_ones() as usize;
            let subset: Vec<f64> = (0..k)
                .filter(|&j| (mask & (1 << j)) != 0)
                .map(|j| values[j])
                .collect();
            let v_s = if subset.is_empty() {
                0.0
            } else {
                v_fn(&subset)
            };
            for i in 0..k {
                if (mask & (1 << i)) == 0 {
                    let mut with_i = subset.clone();
                    with_i.push(values[i]);
                    let v_si = v_fn(&with_i);
                    let weight = (fact[s] * fact[k - 1 - s]) as f64 / (fact[k] as f64);
                    phi[i] += weight * (v_si - v_s);
                }
            }
        }
        phi
    }

    fn pop_var(xs: &[f64]) -> f64 {
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / n
    }

    fn sample_var(xs: &[f64]) -> f64 {
        if xs.len() < 2 {
            return 0.0;
        }
        let n = xs.len() as f64;
        let mean = xs.iter().sum::<f64>() / n;
        xs.iter().map(|&x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)
    }

    fn slice_map_strategy() -> impl Strategy<Value = BTreeMap<String, SliceAccum>> {
        prop::collection::btree_map(
            "[a-c]",
            prop::collection::vec(-50.0f64..50.0f64, 1..6).prop_map(|v| make_accum(&v)),
            1..=4,
        )
    }

    proptest! {
        #[test]
        fn prop_midpoint_efficiency_and_untouched_zero(
            mut left in slice_map_strategy(),
            mut right in slice_map_strategy(),
            untouched_vals in prop::collection::vec(-50.0f64..50.0f64, 1..5),
        ) {
            let untouched = make_accum(&untouched_vals);
            left.insert("untouched".to_owned(), untouched.clone());
            right.insert("untouched".to_owned(), untouched);

            for metric in [
                ShapleyMetric::Count,
                ShapleyMetric::Sum,
                ShapleyMetric::Avg,
                ShapleyMetric::PopVariance,
            ] {
                let rep = decompose_dimension_midpoint("dim", Some("val"), metric, &left, &right);
                prop_assert!(!rep.status_unknown);
                let untouched_res = rep
                    .slices
                    .iter()
                    .find(|s| s.slice_key == "untouched")
                    .unwrap();
                prop_assert!(
                    untouched_res.contribution.abs() <= 1e-12,
                    "untouched slice had non-zero contribution {} for {:?}",
                    untouched_res.contribution,
                    metric
                );
                let sum_phi: f64 = rep.slices.iter().map(|s| s.contribution).sum();
                let scale = rep.delta_total.abs().max(sum_phi.abs()).max(1.0);
                prop_assert!(
                    rep.residual.abs() <= 1e-9 * scale,
                    "residual {} too large for {:?}",
                    rep.residual,
                    metric
                );
                if metric == ShapleyMetric::Avg {
                    let sum_rm: f64 = rep
                        .slices
                        .iter()
                        .map(|s| s.rate_effect.unwrap() + s.mix_effect.unwrap())
                        .sum();
                    prop_assert!((sum_rm - rep.delta_total).abs() <= 1e-9 * scale);
                }
            }
        }

        #[test]
        fn prop_single_table_shapley_matches_brute_force_oracle(
            values in prop::collection::vec(-100.0f64..100.0f64, 1..=8),
        ) {
            let avg_closed = single_table_avg_shapley(&values);
            let avg_oracle = brute_force_shapley(&values, |xs| xs.iter().sum::<f64>() / (xs.len() as f64));
            for (a, b) in avg_closed.iter().zip(avg_oracle.iter()) {
                prop_assert!((a - b).abs() <= 1e-9, "avg mismatch: {a} vs {b}");
            }

            let pv_closed = single_table_pop_var_shapley(&values);
            let pv_oracle = brute_force_shapley(&values, pop_var);
            for (a, b) in pv_closed.iter().zip(pv_oracle.iter()) {
                prop_assert!((a - b).abs() <= 1e-9, "pop_var mismatch: {a} vs {b}");
            }

            let sv_closed = single_table_sample_var_shapley(&values);
            let sv_oracle = brute_force_shapley(&values, sample_var);
            for (a, b) in sv_closed.iter().zip(sv_oracle.iter()) {
                prop_assert!((a - b).abs() <= 1e-9, "sample_var mismatch: {a} vs {b}");
            }
        }
    }

    #[test]
    fn shapley_sum_and_avg_are_permutation_invariant_on_ill_conditioned_multisets() {
        let vals = vec![1e16_f64, 1.0, 1.0, 1.0, 1.0, -1e16_f64];
        let l_acc = make_accum(&vals);
        let r_vals: Vec<f64> = vals.iter().copied().rev().collect();
        let r_acc = make_accum(&r_vals);

        let mut left_map = BTreeMap::new();
        left_map.insert("only".to_owned(), l_acc);
        let mut right_map = BTreeMap::new();
        right_map.insert("only".to_owned(), r_acc);

        let sum_rep = decompose_dimension_midpoint(
            "dim",
            Some("m"),
            ShapleyMetric::Sum,
            &left_map,
            &right_map,
        );
        assert_eq!(sum_rep.delta_total, 0.0);
        assert_eq!(sum_rep.slices[0].contribution, 0.0);

        let avg_rep = decompose_dimension_midpoint(
            "dim",
            Some("m"),
            ShapleyMetric::Avg,
            &left_map,
            &right_map,
        );
        assert_eq!(avg_rep.delta_total, 0.0);
        assert_eq!(avg_rep.slices[0].contribution, 0.0);
    }
}
