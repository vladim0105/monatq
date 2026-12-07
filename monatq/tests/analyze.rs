use monatq::{Distribution, TensorDigest};
use statrs::distribution::{ContinuousCDF, LogNormal, Normal, Uniform};

fn make_digest(values: impl IntoIterator<Item = f32>) -> TensorDigest<f32> {
    let mut td = TensorDigest::<f32>::new(&[1]);
    for v in values {
        td.update(&[v]).unwrap();
    }
    td.flush();
    td
}

fn samples<D: ContinuousCDF<f64, f64>>(dist: &D, n: usize) -> Vec<f32> {
    (1..=n)
        .map(|i| dist.inverse_cdf(i as f64 / (n + 1) as f64) as f32)
        .collect()
}

fn family_cases() -> [(Distribution, Vec<f32>); 4] {
    let laplace_vals = (1..=2000)
        .map(|i| {
            let u = i as f32 / 2001.0;
            let half = u - 0.5;
            let sign = if half < 0.0 { -1.0f32 } else { 1.0 };
            -sign * (1.0 - 2.0 * half.abs()).ln()
        })
        .collect();
    [
        (
            Distribution::Normal,
            samples(&Normal::new(0.0, 1.0).unwrap(), 2000),
        ),
        (
            Distribution::Uniform,
            samples(&Uniform::new(0.0, 1.0).unwrap(), 2000),
        ),
        (Distribution::Laplace, laplace_vals),
        (
            Distribution::LogNormal,
            samples(&LogNormal::new(0.0, 1.0).unwrap(), 2000),
        ),
    ]
}

#[test]
fn analyze_reference_families() {
    for (expected, values) in family_cases() {
        let d = make_digest(values);
        assert_eq!(d.analyze().unwrap(), vec![expected], "family {expected:?}");
    }
}

#[test]
fn analyze_degenerate_and_empty() {
    let d = make_digest(std::iter::repeat_n(5.0f32, 200));
    assert_eq!(d.analyze().unwrap()[0], Distribution::Unknown);

    let empty = TensorDigest::<f32>::new(&[3]);
    assert_eq!(
        empty.analyze().unwrap(),
        vec![
            Distribution::Unknown,
            Distribution::Unknown,
            Distribution::Unknown
        ]
    );
}

#[test]
fn analyze_binormal() {
    // Generate samples from 0.5·N(-d, σ_c) + 0.5·N(+d, σ_c) with d=√3/2, σ_c=0.5
    const D: f32 = 0.8660254;
    let half = 1000usize;
    let comp = statrs::distribution::Normal::new(0.0, 0.5).unwrap();
    let mut vals: Vec<f32> = (1..=half)
        .map(|i| comp.inverse_cdf(i as f64 / (half + 1) as f64) as f32 - D)
        .chain((1..=half).map(|i| comp.inverse_cdf(i as f64 / (half + 1) as f64) as f32 + D))
        .collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let d = make_digest(vals);
    assert_eq!(d.analyze().unwrap()[0], Distribution::BiNormal);
}

#[test]
fn analyze_tensor_positions_independently() {
    let cases = family_cases();
    let mut td = TensorDigest::<f32>::new(&[cases.len()]);
    for i in 0..cases[0].1.len() {
        let row = cases.each_ref().map(|(_, values)| values[i]);
        td.update(&row).unwrap();
    }
    td.flush();

    let expected: Vec<_> = cases.into_iter().map(|(family, _)| family).collect();
    assert_eq!(td.analyze().unwrap(), expected);
}

#[test]
fn analyze_small_n() {
    let normal_dist = Normal::new(0.0, 1.0).unwrap();
    let uniform_dist = Uniform::new(0.0, 1.0).unwrap();

    let normal_d = make_digest(samples(&normal_dist, 500));
    let uniform_d = make_digest(samples(&uniform_dist, 500));

    assert_eq!(normal_d.analyze().unwrap()[0], Distribution::Normal);
    assert_eq!(uniform_d.analyze().unwrap()[0], Distribution::Uniform);
}

#[test]
fn without_zeros_recovers_the_shape_a_zero_spike_was_hiding() {
    let normal = samples(&Normal::new(0.0, 1.0).unwrap(), 400);
    let mut values: Vec<f32> = vec![0.0; 1600];
    values.extend_from_slice(&normal);
    values.sort_by(f32::total_cmp);

    let td = make_digest(values);
    assert_eq!(td.quantile(0.25).unwrap()[0], 0.0);
    assert_eq!(td.quantile(0.5).unwrap()[0], 0.0);
    assert_eq!(td.quantile(0.75).unwrap()[0], 0.0);

    let filtered = td.without_zeros().unwrap();
    let (q25, q75) = (filtered.quantile(0.25).unwrap()[0], filtered.quantile(0.75).unwrap()[0]);
    assert!(q25 < -0.3, "q25 {q25} should have opened out below zero");
    assert!(q75 > 0.3, "q75 {q75} should have opened out above zero");
    assert!(
        (q75 - q25 - 1.349).abs() < 0.15,
        "recovered IQR {} is not close to the normal's 1.349",
        q75 - q25
    );
}

#[test]
fn without_zeros_keeps_a_nonzero_extremum_and_stays_queryable() {
    let mut td = TensorDigest::<f32>::new(&[1]);
    for _ in 0..500 {
        td.update(&[0.0]).unwrap();
    }
    for step in 1..=100 {
        td.update(&[step as f32]).unwrap();
    }
    td.update(&[-42.0]).unwrap();
    td.flush();

    let filtered = td.without_zeros().unwrap();
    assert_eq!(filtered.min().unwrap()[0], -42.0);
    assert_eq!(filtered.max().unwrap()[0], 100.0);
    assert_eq!(filtered.quantile(0.0).unwrap()[0], -42.0);
    assert_eq!(filtered.quantile(1.0).unwrap()[0], 100.0);
    let _ = filtered.merge_all().unwrap();
}

#[test]
fn without_zeros_on_an_all_zero_position_yields_an_empty_summary() {
    let td = make_digest(std::iter::repeat_n(0.0f32, 200));
    let filtered = td.without_zeros().unwrap();
    assert_eq!(filtered.min().unwrap()[0], 0.0);
    assert_eq!(filtered.max().unwrap()[0], 0.0);
    assert_eq!(filtered.quantile(0.5).unwrap()[0], 0.0);
    assert_eq!(filtered.analyze().unwrap()[0], Distribution::Unknown);
}

#[test]
fn without_zeros_survives_a_snapshot_round_trip() {
    let mut td = TensorDigest::<f32>::new(&[2]);
    for step in 0..300 {
        let v = (step % 7) as f32 - 3.0;
        td.update(&[v, 0.0]).unwrap();
    }
    td.flush();
    let filtered = td.without_zeros().unwrap();
    let bytes = filtered.to_bytes().unwrap();
    let restored = TensorDigest::<f32>::from_bytes(&bytes).unwrap();
    for &q in &[0.0, 0.25, 0.5, 0.75, 1.0] {
        assert_eq!(restored.quantile(q).unwrap(), filtered.quantile(q).unwrap(), "q={q}");
    }
}

#[test]
fn without_zeros_updates_weights_so_subsequent_merges_are_unbiased() {
    let mut td = TensorDigest::<f32>::new(&[2]);
    for i in 0..1_000 {
        let v0 = if i < 10 { 1_000.0 } else { 0.0 };
        td.update(&[v0, 1.0]).unwrap();
    }
    td.flush();
    let filtered = td.without_zeros().unwrap();
    assert_eq!(filtered.total_weight(0).unwrap(), 10);
    assert_eq!(filtered.total_weight(1).unwrap(), 1_000);

    let merged = filtered.merge_all().unwrap();
    assert_eq!(merged.sample_count(), 1_010);
    assert_eq!(merged.quantile(0.5).unwrap()[0], 1.0);
    assert_eq!(merged.quantile(0.95).unwrap()[0], 1.0);
    assert_eq!(merged.quantile(0.995).unwrap()[0], 1_000.0);
}
