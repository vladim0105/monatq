use monatq::{RankKnotConfig, TensorDigest};

/// Tie-aware rank error of `estimate` as an answer for probability `q`, measured against the
/// exact sorted population. A value lying inside a CDF jump is a valid generalized quantile
/// and scores zero. This mirrors `backend_accuracy`'s metric.
fn rank_interval_error(sorted: &[f32], estimate: f32, q: f32) -> f64 {
    let lower = sorted.partition_point(|&value| value < estimate) as f64 / sorted.len() as f64;
    let upper = sorted.partition_point(|&value| value <= estimate) as f64 / sorted.len() as f64;
    let q = q as f64;
    if q < lower {
        lower - q
    } else if q > upper {
        q - upper
    } else {
        0.0
    }
}

/// Deterministic LCG so fidelity thresholds are reproducible across platforms.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((self.0 >> 40) as f32) / ((1_u64 << 24) as f32)
    }

    fn normal(&mut self) -> f32 {
        let u = self.uniform().max(1e-7);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f32::consts::TAU * v).cos()
    }
}

/// Collect `rows` samples of `channels` positions, merge every position, and return the
/// mean/max tie-aware rank error of the merged digest and of a reference digest fed the
/// pooled stream directly. The reference is the accuracy floor K32 imposes on this pooled
/// distribution, so it separates merge-induced loss from ordinary compression loss.
fn merge_fidelity(
    channels: usize,
    rows: usize,
    mut draw: impl FnMut(&mut Rng, usize) -> f32,
) -> ((f64, f64), (f64, f64)) {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    let mut digest = TensorDigest::<f32>::new(&[channels]);
    let mut truth = Vec::with_capacity(channels * rows);
    for _ in 0..rows {
        let sample = (0..channels).map(|c| draw(&mut rng, c)).collect::<Vec<_>>();
        truth.extend_from_slice(&sample);
        digest.update(&sample).unwrap();
    }
    truth.sort_unstable_by(f32::total_cmp);

    let mut pooled = TensorDigest::<f32>::new(&[1]);
    for &value in &truth {
        pooled.update(&[value]).unwrap();
    }
    digest.flush();
    pooled.flush();

    let qs = (1..1_000).map(|i| i as f32 / 1_000.0).collect::<Vec<_>>();
    let merged = digest.merge_all().unwrap();
    assert_eq!(merged.sample_count(), (channels * rows) as u64);
    assert_eq!(merged.min().unwrap()[0], truth[0]);
    assert_eq!(merged.max().unwrap()[0], truth[truth.len() - 1]);

    let score = |estimates: Vec<f32>| {
        let errors = qs
            .iter()
            .zip(&estimates)
            .map(|(&q, &estimate)| rank_interval_error(&truth, estimate, q))
            .collect::<Vec<_>>();
        (
            errors.iter().sum::<f64>() / errors.len() as f64,
            errors.iter().copied().fold(0.0, f64::max),
        )
    };
    (
        score(merged.cell_quantiles(0, &qs).unwrap()),
        score(pooled.cell_quantiles(0, &qs).unwrap()),
    )
}

fn digest(values: &[f32]) -> TensorDigest<f32> {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    for &value in values {
        digest.update(&[value]).unwrap();
    }
    digest.flush();
    digest
}

#[test]
fn merge_cells_unions_support_and_extrema() {
    let mut digest = TensorDigest::<f32>::new(&[3]);
    for i in 0..5_000 {
        let x = i as f32 / 5_000.0;
        digest.update(&[x, x + 1.0, -100.0 * x]).unwrap();
    }
    digest.flush();

    let merged = digest.merge_cells(&[0, 1]).unwrap();
    assert_eq!(merged.sample_count(), 10_000);
    assert_eq!(merged.min().unwrap(), vec![0.0]);
    assert_eq!(merged.max().unwrap(), vec![1.9998]);
    // The union of U(0,1) and U(1,2) is U(0,2).
    for (q, expected) in [(0.25, 0.5), (0.5, 1.0), (0.75, 1.5)] {
        let estimate = merged.quantile(q).unwrap()[0];
        assert!(
            (estimate - expected).abs() < 0.02,
            "q={q}: {estimate} vs {expected}"
        );
    }

    let single = digest.merge_cells(&[2]).unwrap();
    assert_eq!(single.sample_count(), 5_000);
    assert!((single.quantile(0.5).unwrap()[0] + 50.0).abs() < 1.0);
}

#[test]
fn merge_cells_of_nothing_is_empty() {
    let mut digest = TensorDigest::<f32>::new(&[2]);
    digest.update(&[1.0, 2.0]).unwrap();
    digest.flush();
    let merged = digest.merge_cells(&[]).unwrap();
    assert_eq!(merged.sample_count(), 0);
    assert_eq!(merged.quantile(0.5).unwrap(), vec![0.0]);
}

/// The merged distribution is checked against the *exact* pooled population with a tie-aware
/// rank metric at 999 probabilities, not against another approximation. Caps carry roughly
/// 2x headroom over observed values so ordinary numeric drift does not flake the suite.
#[test]
fn merged_distribution_tracks_the_exact_pooled_population() {
    struct Case {
        name: &'static str,
        channels: usize,
        rows: usize,
        draw: fn(&mut Rng, usize) -> f32,
        mean_cap: f64,
        max_cap: f64,
    }

    let cases = [
        Case {
            name: "uniform, homogeneous channels",
            channels: 8,
            rows: 4_000,
            draw: |rng, _| rng.uniform(),
            mean_cap: 0.0010,
            max_cap: 0.0035,
        },
        Case {
            name: "normal, homogeneous channels",
            channels: 8,
            rows: 4_000,
            draw: |rng, _| rng.normal(),
            mean_cap: 0.0013,
            max_cap: 0.0038,
        },
        Case {
            name: "lognormal, heavy right tail",
            channels: 8,
            rows: 4_000,
            draw: |rng, _| rng.normal().exp(),
            mean_cap: 0.0024,
            max_cap: 0.0065,
        },
        Case {
            name: "per-channel location shift",
            channels: 8,
            rows: 4_000,
            draw: |rng, channel| rng.normal() + 10.0 * channel as f32,
            mean_cap: 0.0165,
            max_cap: 0.0575,
        },
        Case {
            name: "per-channel scale spread",
            channels: 8,
            rows: 4_000,
            draw: |rng, channel| rng.normal() * (1_u32 << channel) as f32,
            mean_cap: 0.0056,
            max_cap: 0.0150,
        },
        Case {
            name: "separated bimodal channels",
            channels: 8,
            rows: 4_000,
            draw: |rng, channel| {
                if channel % 2 == 0 {
                    rng.normal()
                } else {
                    rng.normal() + 50.0
                }
            },
            mean_cap: 0.0040,
            max_cap: 0.0460,
        },
        Case {
            name: "half of the channels are zero",
            channels: 8,
            rows: 4_000,
            draw: |rng, channel| {
                if channel % 2 == 0 { 0.0 } else { rng.normal() }
            },
            mean_cap: 0.0008,
            max_cap: 0.0038,
        },
        Case {
            name: "many narrow channels",
            channels: 256,
            rows: 1_000,
            draw: |rng, channel| rng.normal() + channel as f32 * 0.1,
            mean_cap: 0.0004,
            max_cap: 0.0023,
        },
    ];

    for case in cases {
        let ((mean, max), (pooled_mean, _)) = merge_fidelity(case.channels, case.rows, case.draw);
        assert!(
            mean <= case.mean_cap,
            "{}: mean rank error {mean:.6} exceeds {:.6}",
            case.name,
            case.mean_cap
        );
        assert!(
            max <= case.max_cap,
            "{}: max rank error {max:.6} exceeds {:.6}",
            case.name,
            case.max_cap
        );
        // Merging must not cost materially more accuracy than compressing the pooled stream
        // in one pass. It is usually better, because each source resolves its own mode
        // before the union is recompressed.
        assert!(
            mean <= 2.0 * pooled_mean + 1e-4,
            "{}: merge-induced loss too large ({mean:.6} vs pooled {pooled_mean:.6})",
            case.name
        );
    }
}

/// Exactly representable level sets must survive a merge without any rank error at all.
#[test]
fn merging_preserves_discrete_levels_exactly() {
    let ((mean, max), _) = merge_fidelity(8, 4_000, |rng, _| (rng.uniform() * 32.0).floor() / 32.0);
    assert_eq!(mean, 0.0);
    assert_eq!(max, 0.0);
}

/// A merged subset must describe that subset, not the whole tensor.
#[test]
fn merge_cells_tracks_only_the_selected_population() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut digest = TensorDigest::<f32>::new(&[4]);
    let mut truth = Vec::new();
    for _ in 0..4_000 {
        let sample = [
            rng.normal(),
            rng.normal() + 100.0,
            rng.normal() - 100.0,
            rng.normal() * 25.0,
        ];
        truth.push(sample[0]);
        truth.push(sample[2]);
        digest.update(&sample).unwrap();
    }
    truth.sort_unstable_by(f32::total_cmp);

    let merged = digest.merge_cells(&[0, 2]).unwrap();
    assert_eq!(merged.sample_count(), 8_000);
    assert_eq!(merged.min().unwrap()[0], truth[0]);
    assert_eq!(merged.max().unwrap()[0], truth[truth.len() - 1]);

    let qs = (1..1_000).map(|i| i as f32 / 1_000.0).collect::<Vec<_>>();
    let estimates = merged.cell_quantiles(0, &qs).unwrap();
    let errors = qs
        .iter()
        .zip(&estimates)
        .map(|(&q, &estimate)| rank_interval_error(&truth, estimate, q))
        .collect::<Vec<_>>();
    let mean = errors.iter().sum::<f64>() / errors.len() as f64;
    let worst = errors.iter().copied().fold(0.0, f64::max);
    assert!(mean < 0.005, "mean rank error {mean:.6}");
    // The two selected cells are separated modes 100 apart. One knot necessarily straddles
    // the empty gap, and every probability inside that knot's mass decodes to a value in the
    // gap where the exact CDF is flat, so a plateau-sized worst case is structural rather
    // than a merge defect. Assert it stays bounded by that knot's mass.
    assert!(worst < 0.03, "max rank error {worst:.6}");
}

#[test]
fn merge_channels_pools_only_the_selected_channels() {
    let mut digest = TensorDigest::<f32>::new(&[3, 2, 2]);
    for i in 0..2_000 {
        let x = i as f32 / 2_000.0;
        digest
            .update(&[
                x,
                x,
                x,
                x,
                10.0 + x,
                10.0 + x,
                10.0 + x,
                10.0 + x,
                -5.0,
                -5.0,
                -5.0,
                -5.0,
            ])
            .unwrap();
    }

    let merged = digest.merge_channels(&[0, 2]).unwrap();
    assert_eq!(merged.sample_count(), 16_000);
    assert_eq!(merged.min().unwrap(), vec![-5.0]);
    assert_eq!(merged.max().unwrap(), vec![0.9995]);
    // Half the mass is the exact tie at -5.0, the rest is U(0,1).
    assert_eq!(merged.quantile(0.25).unwrap()[0], -5.0);
    assert!((merged.quantile(0.75).unwrap()[0] - 0.5).abs() < 0.05);
}

#[test]
fn merged_digests_keep_accepting_updates() {
    let mut digest = TensorDigest::<f32>::new(&[2]);
    for i in 0..1_000 {
        digest.update(&[i as f32, i as f32]).unwrap();
    }
    digest.flush();
    let mut merged = digest.merge_all().unwrap();
    for _ in 0..2_000 {
        merged.update(&[2_000.0]).unwrap();
    }
    merged.flush();
    assert_eq!(merged.sample_count(), 4_000);
    assert_eq!(merged.max().unwrap(), vec![2_000.0]);
    // Half of the 4,000 observations are the appended constant.
    assert_eq!(merged.quantile(0.75).unwrap()[0], 2_000.0);
    assert!(merged.quantile(0.25).unwrap()[0] < 1_000.0);
}

#[test]
fn default_buffer_capacity_is_16() {
    let digest = TensorDigest::<f32>::new(&[17]);
    assert_eq!(digest.config().buffer_capacity, 16);
}

#[test]
fn empty_and_nan_queries_match_backend_conventions() {
    let mut digest = TensorDigest::<f32>::new(&[2]);
    assert_eq!(digest.quantile(0.5).unwrap(), vec![0.0, 0.0]);
    digest.update(&[1.0, 2.0]).unwrap();
    digest.flush();
    assert!(digest.quantile(f32::NAN).unwrap().iter().all(|value| value.is_nan()));
}

#[test]
fn partial_and_full_buffers_are_flushed_without_loss() {
    let config = RankKnotConfig { buffer_capacity: 4 };
    let mut digest = TensorDigest::<f32>::with_config(&[2], config);
    for i in 0..11 {
        digest.update(&[i as f32, (100 + i) as f32]).unwrap();
    }
    digest.flush();
    assert_eq!(digest.sample_count(), 11);
    assert_eq!(digest.min().unwrap(), vec![0.0, 100.0]);
    assert_eq!(digest.max().unwrap(), vec![10.0, 110.0]);
}

#[test]
fn endpoint_queries_use_exact_extrema_after_compression() {
    let mut values = (0..2_000).map(|i| i as f32).collect::<Vec<_>>();
    values[123] = -1.0e30;
    values[1789] = 1.0e30;
    let digest = digest(&values);
    assert_eq!(digest.quantile(-1.0).unwrap()[0], -1.0e30);
    assert_eq!(digest.quantile(0.0).unwrap()[0], -1.0e30);
    assert_eq!(digest.quantile(1.0).unwrap()[0], 1.0e30);
    assert_eq!(digest.quantile(2.0).unwrap()[0], 1.0e30);
    assert_eq!(digest.cell_min(0).unwrap(), -1.0e30);
    assert_eq!(digest.cell_max(0).unwrap(), 1.0e30);
}

#[test]
fn retained_ties_cover_their_interior_rank_interval() {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    for i in 0..2_000 {
        digest
            .update(&[if i < 1_200 { 7.0 } else { 10.0 + i as f32 }])
            .unwrap();
    }
    for q in [0.01, 0.2, 0.5, 0.59] {
        assert_eq!(digest.quantile(q).unwrap()[0], 7.0, "q={q}");
    }
}

#[test]
fn quantile_curve_is_monotone() {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    let mut state = 0x1234_5678_u32;
    for _ in 0..20_000 {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        digest
            .update(&[((state as f32 / u32::MAX as f32) * 20.0 - 10.0).powi(3)])
            .unwrap();
    }
    let qs = (0..=1_000).map(|i| i as f32 / 1_000.0).collect::<Vec<_>>();
    let estimates = digest.cell_quantiles(0, &qs).unwrap();
    assert!(estimates.windows(2).all(|pair| pair[0] <= pair[1]));
}

#[test]
fn infinities_remain_pure_and_do_not_poison_finite_estimates() {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    for i in 0..10_000 {
        let value = match i % 100 {
            0 => f32::NEG_INFINITY,
            1 => f32::INFINITY,
            _ => (i % 97) as f32,
        };
        digest.update(&[value]).unwrap();
    }
    assert_eq!(digest.quantile(0.0).unwrap()[0], f32::NEG_INFINITY);
    assert_eq!(digest.quantile(1.0).unwrap()[0], f32::INFINITY);
    assert_eq!(digest.quantile(0.005).unwrap()[0], f32::NEG_INFINITY);
    assert_eq!(digest.quantile(0.995).unwrap()[0], f32::INFINITY);
    assert!(digest.quantile(0.5).unwrap()[0].is_finite());
}

#[test]
fn signed_zero_extrema_and_ties_are_deterministic() {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    for i in 0..1_000 {
        digest
            .update(&[if i % 2 == 0 { -0.0 } else { 0.0 }])
            .unwrap();
    }
    digest.flush();
    assert!(digest.quantile(0.0).unwrap()[0].is_sign_negative());
    assert!(digest.quantile(1.0).unwrap()[0].is_sign_positive());
    assert_eq!(digest.quantile(0.5).unwrap()[0], 0.0);
    assert!(digest.quantile(0.5).unwrap()[0].is_sign_negative());
}

#[test]
fn constant_state_preserves_mass_and_value_across_many_flushes() {
    let config = RankKnotConfig { buffer_capacity: 3 };
    let mut digest = TensorDigest::<f32>::with_config(&[1], config);
    for _ in 0..10_001 {
        digest.update(&[42.25]).unwrap();
    }
    digest.flush();
    assert_eq!(digest.sample_count(), 10_001);
    for q in [0.0, 0.001, 0.5, 0.999, 1.0] {
        assert_eq!(digest.quantile(q).unwrap()[0], 42.25);
    }
}

#[test]
fn snapshot_roundtrip_preserves_queries_extrema_and_count() {
    let mut original = TensorDigest::<f32>::new(&[2, 3]);
    let mut rng = Rng(0xcafe_f00d_1234_5678);
    for _ in 0..5_000 {
        original
            .update(&[
                rng.normal(),
                rng.normal() * 100.0,
                0.0,
                -0.0,
                f32::INFINITY,
                rng.uniform(),
            ])
            .unwrap();
    }
    original.flush();
    let qs = (0..=100).map(|i| i as f32 / 100.0).collect::<Vec<_>>();
    let expected = original.quantiles(&qs).unwrap();
    let expected_min = original.min().unwrap();
    let expected_max = original.max().unwrap();

    let bytes = original.to_bytes().expect("serialization failed");
    let loaded =
        TensorDigest::<f32>::from_bytes(&bytes).expect("deserialization failed");

    assert_eq!(loaded.shape(), original.shape());
    assert_eq!(loaded.block_count(), original.block_count());
    assert_eq!(loaded.sample_count(), original.sample_count());
    assert_eq!(loaded.quantiles(&qs).unwrap(), expected);
    assert_eq!(loaded.min().unwrap(), expected_min);
    assert_eq!(loaded.max().unwrap(), expected_max);
    // Signed zero and infinities must survive bit-exactly, not merely compare equal.
    assert!(loaded.cell_min(3).unwrap().is_sign_negative());
    assert_eq!(loaded.cell_max(4).unwrap(), f32::INFINITY);
}

#[test]
fn snapshot_roundtrip_survives_a_file_and_keeps_accepting_updates() {
    let path = std::env::temp_dir().join(format!("monatq_rankknot_{}.bin", std::process::id()));
    let mut original = TensorDigest::<f32>::new(&[1]);
    for i in 0..1_000 {
        original.update(&[i as f32]).unwrap();
    }
    original.flush();
    original.save(&path).expect("save failed");
    let mut loaded = TensorDigest::<f32>::load(&path).expect("load failed");
    std::fs::remove_file(&path).ok();

    assert_eq!(loaded.quantile(0.5).unwrap(), original.quantile(0.5).unwrap());
    for _ in 0..1_000 {
        loaded.update(&[10_000.0]).unwrap();
    }
    loaded.flush();
    assert_eq!(loaded.sample_count(), 2_000);
    assert_eq!(loaded.max().unwrap(), vec![10_000.0]);
    // Half the observations are now the appended constant.
    assert_eq!(loaded.quantile(0.9).unwrap()[0], 10_000.0);
    assert!(loaded.quantile(0.25).unwrap()[0] < 1_000.0);
}

#[test]
fn empty_digest_roundtrips() {
    let original = TensorDigest::<f32>::new(&[4]);
    let bytes = original.to_bytes().expect("serialization failed");
    let loaded =
        TensorDigest::<f32>::from_bytes(&bytes).expect("deserialization failed");
    assert_eq!(loaded.sample_count(), 0);
    assert_eq!(loaded.quantile(0.5).unwrap(), vec![0.0; 4]);
}

#[test]
fn untyped_loader_detects_rankknot_snapshot() {
    let mut original = TensorDigest::<f32>::new(&[1]);
    for i in 0..500 {
        original.update(&[i as f32]).unwrap();
    }
    original.flush();
    let bytes = original.to_bytes().expect("serialization failed");

    let loaded = monatq::from_bytes(&bytes).expect("kernel detection failed");
    assert_eq!(loaded.dtype_name(), "f32");
    assert_eq!(loaded.dtype_name(), "f32");
}

#[test]
fn truncated_and_empty_snapshots_are_rejected() {
    let mut original = TensorDigest::<f32>::new(&[1]);
    for i in 0..500 {
        original.update(&[i as f32]).unwrap();
    }
    original.flush();
    let bytes = original.to_bytes().expect("serialization failed");

    for candidate in [
        &[][..],
        &bytes[..bytes.len() / 2],
        &bytes[..bytes.len() - 1],
    ] {
        let error = TensorDigest::<f32>::from_bytes(candidate)
            .expect_err("damaged snapshot must not load");
        assert!(error.is_invalid_snapshot(), "unexpected error: {error}");
    }
}

// --- i32 element support -------------------------------------------------------------

fn i32_digest(values: &[i32]) -> TensorDigest<i32> {
    let mut td = TensorDigest::<i32>::new(&[1]);
    for &value in values {
        td.update(&[value]).unwrap();
    }
    td.flush();
    td
}

#[test]
fn i32_tensors_are_summarised_and_report_exact_extrema() {
    let values: Vec<i32> = (-500..=500).collect();
    let td = i32_digest(&values);

    assert_eq!(td.sample_count(), values.len() as u64);
    // Endpoints are stored, not interpolated, so they are exact.
    assert_eq!(td.min().unwrap()[0], -500.0);
    assert_eq!(td.max().unwrap()[0], 500.0);
    assert_eq!(td.quantile(0.0).unwrap()[0], -500.0);
    assert_eq!(td.quantile(1.0).unwrap()[0], 500.0);

    // Interior quantiles land near the true rank of a uniform integer ramp.
    let sorted: Vec<f32> = values.iter().map(|&v| v as f32).collect();
    for &q in &[0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99] {
        let error = rank_interval_error(&sorted, td.quantile(q).unwrap()[0], q);
        assert!(error < 0.01, "q={q} rank error {error}");
    }
}

#[test]
fn i32_digests_merge_and_round_trip_like_f32_ones() {
    let mut td = TensorDigest::<i32>::new(&[4]);
    for step in 0..200_i32 {
        td.update(&[step, step * 2, -step, 7]).unwrap();
    }
    td.flush();

    let merged = td.merge_all().unwrap();
    assert_eq!(merged.min().unwrap()[0], -199.0);
    assert_eq!(merged.max().unwrap()[0], 398.0);
    assert_eq!(merged.sample_count(), 800);

    let bytes = td.to_bytes().unwrap();
    let restored = TensorDigest::<i32>::from_bytes(&bytes).unwrap();
    assert_eq!(restored.shape(), td.shape());
    assert_eq!(restored.sample_count(), td.sample_count());
    for &q in &[0.0, 0.25, 0.5, 0.75, 1.0] {
        assert_eq!(restored.quantile(q).unwrap(), td.quantile(q).unwrap(), "q={q}");
    }
}

#[test]
fn an_i32_snapshot_is_not_loadable_as_f32() {
    let mut td = TensorDigest::<i32>::new(&[2]);
    td.update(&[1, 2]).unwrap();
    td.flush();
    let bytes = td.to_bytes().unwrap();

    // The dtype tag is what stops this; without it the payload would decode into a digest
    // whose knots happen to be structurally valid and silently wrong.
    let error = TensorDigest::<f32>::from_bytes(&bytes)
        .expect_err("an i32 snapshot must not load as f32");
    assert!(error.is_invalid_snapshot(), "unexpected error: {error}");
    assert!(error.to_string().contains("dtype mismatch"), "{error}");
}

#[test]
fn i32_values_beyond_the_f32_mantissa_lose_exactness() {
    // Documenting a real limit rather than asserting a guarantee the design cannot make:
    // summary state is f32, so integers above 2^24 are not exactly representable. The
    // t-digest kernel has the same ceiling; this test pins the behaviour so a future change
    // to either kernel has to do so deliberately.
    let below: i32 = (1 << 24) - 1;
    let above: i32 = (1 << 24) + 1;
    assert_eq!(
        below as f32 as i32, below,
        "2^24-1 must survive the round trip"
    );
    assert_ne!(above as f32 as i32, above, "2^24+1 is expected to round");

    let td = i32_digest(&[below, above]);
    // The extremum is stored as f32, so it reports the rounded neighbour, not `above`.
    assert_eq!(td.max().unwrap()[0], above as f32);
    assert_eq!(td.max().unwrap()[0] as i32, above - 1);
}

#[test]
fn nan_update_is_rejected_without_mutating_digest() {
    for capacity in [0, 16] {
        let mut td =
            TensorDigest::<f32>::with_config(&[3], RankKnotConfig { buffer_capacity: capacity });
        td.update(&[1.0, 2.0, 3.0]).unwrap();
        let err = td
            .update(&[4.0, f32::NAN, 6.0])
            .expect_err("NaN input must be rejected");
        assert!(err.is_invalid_input(), "unexpected error: {err}");
        // Digest state must remain untouched by the rejected sample.
        td.flush();
        assert_eq!(td.sample_count(), 1);
        assert_eq!(td.min().unwrap(), vec![1.0, 2.0, 3.0]);
        assert_eq!(td.max().unwrap(), vec![1.0, 2.0, 3.0]);
    }
}

#[test]
fn quantiles_single_pass_matches_scalar_quantile_calls() {
    let mut rng = Rng(0x1357_9bdf_2468_ace0);
    let mut td = TensorDigest::<f32>::new(&[128]);
    for _ in 0..200 {
        let row: Vec<f32> = (0..128).map(|_| rng.normal()).collect();
        td.update(&row).unwrap();
    }
    td.flush();
    assert!(td.quantiles(&[]).unwrap().is_empty());

    let qs = [0.99, 0.0, 0.5, 0.01, 1.0, 0.5, f32::NAN];
    let batch = td.quantiles(&qs).unwrap();
    assert_eq!(batch.len(), qs.len());
    for (qi, &q) in qs.iter().enumerate() {
        let single = td.quantile(q).unwrap();
        for (a, b) in batch[qi].iter().zip(&single) {
            if q.is_nan() {
                assert!(a.is_nan() && b.is_nan());
            } else {
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
fn parallel_merge_all_over_512_blocks_matches_pooled_population() {
    let ((mean, max), _) = merge_fidelity(512, 200, |rng, c| rng.normal() + (c % 8) as f32);
    assert!(mean < 0.002, "mean rank error {mean:.6}");
    assert!(max < 0.01, "max rank error {max:.6}");
}
