use monatq::{BlockConfig, DigestKernel, RankKnot, RankKnotConfig, TDigest, TensorDigest};

fn test_merge_for_kernel<K: DigestKernel<f32>>() {
    let mut a = TensorDigest::<f32, K>::new(&[2, 2]);
    let mut b = TensorDigest::<f32, K>::new(&[2, 2]);
    for i in 0..1_000 {
        let x = i as f32 / 1_000.0; // U(0, 1)
        a.update(&[x, x + 10.0, 0.0, -x]).unwrap();
        b.update(&[x + 1.0, x + 11.0, 1.0, -(x + 1.0)]).unwrap();
    }
    a.merge(&mut b).unwrap();
    // Union of U(0, 1) and U(1, 2) is U(0, 2) -> median ~ 1.0
    let q50 = a.quantile(0.5);
    assert!((q50[0] - 1.0).abs() < 0.03, "pos 0 median {}", q50[0]);
    assert!((q50[1] - 11.0).abs() < 0.03, "pos 1 median {}", q50[1]);
    assert!((q50[3] + 1.0).abs() < 0.03, "pos 3 median {}", q50[3]);
    assert_eq!(a.total_weight(0).unwrap(), 2_000);

    // Mismatched shape or block layout must fail without mutating `a`.
    let mut wrong_shape = TensorDigest::<f32, K>::new(&[4]);
    let err = a.merge(&mut wrong_shape).unwrap_err();
    assert!(err.is_incompatible_layout(), "unexpected error: {err}");
    assert_eq!(a.total_weight(0).unwrap(), 2_000);

    let mut wrong_blocks =
        TensorDigest::<f32, K>::with_blocks(&[2, 2], BlockConfig::block_size(2, 1)).unwrap();
    let err = a.merge(&mut wrong_blocks).unwrap_err();
    assert!(err.is_incompatible_layout(), "unexpected error: {err}");
}

#[test]
fn merge_combines_digests_on_both_kernels() {
    test_merge_for_kernel::<RankKnot>();
    test_merge_for_kernel::<TDigest>();
}

fn test_update_batch_for_kernel<K: DigestKernel<f32>>() {
    let mut single = TensorDigest::<f32, K>::new(&[4]);
    let mut batched = TensorDigest::<f32, K>::new(&[4]);
    let mut all = Vec::new();
    for i in 0..500 {
        let row = [
            i as f32,
            -(i as f32),
            (i % 17) as f32,
            (i as f32 / 500.0).powi(2),
        ];
        single.update(&row).unwrap();
        all.extend_from_slice(&row);
    }
    // Split into uneven batches: 3 rows, 400 rows (direct), 97 rows.
    batched.update_batch(&all[..3 * 4]).unwrap();
    batched.update_batch(&all[3 * 4..403 * 4]).unwrap();
    batched.update_batch(&all[403 * 4..]).unwrap();
    batched.update_batch(&[]).unwrap();

    for q in [0.0, 0.1, 0.5, 0.9, 1.0] {
        let s = single.quantile(q);
        let b = batched.quantile(q);
        for (sv, bv) in s.iter().zip(&b) {
            assert!((sv - bv).abs() < 1e-2, "q={q}: single={sv} vs batched={bv}");
        }
    }

    // Misaligned batch length must fail with ShapeMismatch without mutating state.
    let err = batched.update_batch(&[1.0, 2.0, 3.0]).unwrap_err();
    assert!(
        matches!(err, monatq::Error::ShapeMismatch { expected: 4, actual: 3 }),
        "unexpected error: {err}"
    );
}

#[test]
fn update_batch_matches_single_updates_on_both_kernels() {
    test_update_batch_for_kernel::<RankKnot>();
    test_update_batch_for_kernel::<TDigest>();
}

#[test]
fn update_batch_rejects_nan_atomically_on_rankknot() {
    let mut td =
        TensorDigest::<f32, RankKnot>::with_config(&[2], RankKnotConfig { buffer_capacity: 4 });
    td.update_batch(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let err = td
        .update_batch(&[5.0, 6.0, 7.0, f32::NAN])
        .expect_err("NaN batch must be rejected");
    assert!(err.is_invalid_input());
    assert_eq!(td.sample_count(), 2);
}

fn test_merge_axis_for_kernel<K: DigestKernel<f32>>() {
    // Shape [2, 3, 2]: merge axis 1 (or -2) -> [2, 2].
    let mut td = TensorDigest::<f32, K>::new(&[2, 3, 2]);
    for i in 0..600 {
        let x = i as f32 / 600.0; // U(0, 1)
        // For outer=0: axis1 values cover U(0,1), U(1,2), U(2,3) -> merged is U(0,3), median ~ 1.5
        // For outer=1: axis1 values cover U(10,11), U(11,12), U(12,13) -> merged is U(10,13), median ~ 11.5
        let sample = [
            x,
            x + 100.0,
            x + 1.0,
            x + 101.0,
            x + 2.0,
            x + 102.0,
            x + 10.0,
            x + 200.0,
            x + 11.0,
            x + 201.0,
            x + 12.0,
            x + 202.0,
        ];
        td.update(&sample).unwrap();
    }

    let mut merged = td.merge_axis(-2).unwrap();
    assert_eq!(merged.shape(), &[2, 2]);
    assert_eq!(merged.block_shape(), &[2, 2]);
    let q50 = merged.quantile(0.5);
    assert!((q50[0] - 1.5).abs() < 0.05, "q50[0]={}", q50[0]);
    assert!((q50[1] - 101.5).abs() < 0.05, "q50[1]={}", q50[1]);
    assert!((q50[2] - 11.5).abs() < 0.05, "q50[2]={}", q50[2]);
    assert!((q50[3] - 201.5).abs() < 0.05, "q50[3]={}", q50[3]);

    // Merging the only axis of a 1D digest yields shape [1].
    let mut one_d = TensorDigest::<f32, K>::new(&[4]);
    for i in 0..400 {
        let x = i as f32 / 400.0;
        one_d.update(&[x, x + 1.0, x + 2.0, x + 3.0]).unwrap();
    }
    let mut collapsed = one_d.merge_axis(0).unwrap();
    assert_eq!(collapsed.shape(), &[1]);
    assert!((collapsed.quantile(0.5)[0] - 2.0).abs() < 0.05);

    // Out-of-range axis returns InvalidConfig.
    assert!(matches!(
        td.merge_axis(3),
        Err(monatq::Error::InvalidConfig { .. })
    ));
    assert!(matches!(
        td.merge_axis(-4),
        Err(monatq::Error::InvalidConfig { .. })
    ));
}

#[test]
fn merge_axis_reduces_selected_dimension_on_both_kernels() {
    test_merge_axis_for_kernel::<RankKnot>();
    test_merge_axis_for_kernel::<TDigest>();
}

fn test_cdf_and_quantile_into<K: DigestKernel<f32>>() {
    let mut td = TensorDigest::<f32, K>::new(&[2]);
    // Empty digest returns 0.0 for CDF.
    assert_eq!(td.cdf(0.0), vec![0.0, 0.0]);

    for i in 0..2_000 {
        let u = i as f32 / 2_000.0; // U(0, 1)
        let atom = if i < 1_000 { 0.0 } else { 10.0 };
        td.update(&[u, atom]).unwrap();
    }

    // CDF on U(0, 1)
    assert_eq!(td.cdf(-1.0)[0], 0.0);
    assert_eq!(td.cdf(2.0)[0], 1.0);
    assert!(td.cdf(f32::NAN)[0].is_nan());
    for x in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let p = td.cdf(x)[0];
        assert!((p - x).abs() < 0.02, "cdf({x}) = {p}");
    }

    // cell_cdf matches cdf and is monotone.
    let xs = [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0];
    let cell = td.cell_cdf(0, &xs).unwrap();
    assert!(cell.windows(2).all(|w| w[0] <= w[1]));
    for (&x, &p) in xs.iter().zip(&cell) {
        assert_eq!(p, td.cdf(x)[0]);
    }
    assert!(td.cell_cdf(99, &xs).is_err());

    // quantile_into matches quantile and rejects wrong output buffer length.
    let mut buf = vec![0.0_f32; 2];
    td.quantile_into(0.75, &mut buf).unwrap();
    assert_eq!(buf, td.quantile(0.75));
    assert!(matches!(
        td.quantile_into(0.5, &mut [0.0; 3]),
        Err(monatq::Error::ShapeMismatch { expected: 2, actual: 3 })
    ));
}

#[test]
fn cdf_and_quantile_into_work_on_both_kernels() {
    test_cdf_and_quantile_into::<RankKnot>();
    test_cdf_and_quantile_into::<TDigest>();
}

#[test]
fn cell_knots_exports_ordered_weighted_support() {
    let mut td = TensorDigest::<f32, RankKnot>::new(&[2]);
    assert!(td.cell_knots(0).unwrap().is_empty());
    for i in 0..1_000 {
        let v0 = if i < 600 { 0.0 } else { (i - 599) as f32 };
        td.update(&[v0, 42.0]).unwrap();
    }

    let k0 = td.cell_knots(0).unwrap();
    assert!(!k0.is_empty() && k0.len() <= 32);
    assert!(k0.windows(2).all(|w| w[0].value <= w[1].value));
    assert_eq!(k0.iter().map(|k| u64::from(k.count)).sum::<u64>(), 1_000);
    assert_eq!(k0[0].value, 0.0);
    assert_eq!(k0[0].count, 600);
    assert!(k0[0].pure);

    let k1 = td.cell_knots(1).unwrap();
    assert_eq!(k1.len(), 1);
    assert_eq!(k1[0].value, 42.0);
    assert_eq!(k1[0].count, 1_000);
    assert!(k1[0].pure);

    assert!(td.cell_knots(2).is_err());
}
