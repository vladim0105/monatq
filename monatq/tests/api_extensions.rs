use monatq::{BlockConfig, RankKnotConfig, TensorDigest};

#[test]
fn merge_combines_digests() {
    let mut a = TensorDigest::<f32>::new(&[2, 2]);
    let mut b = TensorDigest::<f32>::new(&[2, 2]);
    for i in 0..1_000 {
        let x = i as f32 / 1_000.0; // U(0, 1)
        a.update(&[x, x + 10.0, 0.0, -x]).unwrap();
        b.update(&[x + 1.0, x + 11.0, 1.0, -(x + 1.0)]).unwrap();
    }
    a.merge(&mut b).unwrap();
    let q50 = a.quantile(0.5);
    assert!((q50[0] - 1.0).abs() < 0.03, "pos 0 median {}", q50[0]);
    assert!((q50[1] - 11.0).abs() < 0.03, "pos 1 median {}", q50[1]);
    assert!((q50[3] + 1.0).abs() < 0.03, "pos 3 median {}", q50[3]);
    assert_eq!(a.total_weight(0).unwrap(), 2_000);

    let mut wrong_numel = TensorDigest::<f32>::new(&[5]);
    let err = a.merge(&mut wrong_numel).unwrap_err();
    assert!(err.is_incompatible_layout(), "unexpected error: {err}");
    assert_eq!(a.total_weight(0).unwrap(), 2_000);

    let mut coarser =
        TensorDigest::<f32>::with_blocks(&[2, 2], BlockConfig::block_size(2, 1)).unwrap();
    let err = a.merge(&mut coarser).unwrap_err();
    assert!(err.is_incompatible_layout(), "unexpected error: {err}");
}

#[test]
fn merge_accepts_finer_and_equivalent_layouts_and_rejects_splits() {
    // 1. Elementwise merged into blocked (non-last axis and last axis).
    let mut coarse =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::block_size(4, -1)).unwrap();
    let mut fine = TensorDigest::<f32>::new(&[2, 8]);
    let mut expected =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::block_size(4, -1)).unwrap();

    for step in 0..200 {
        let a_row: Vec<f32> = (0..16).map(|i| (step * 16 + i) as f32).collect();
        let b_row: Vec<f32> = (0..16).map(|i| -(step * 16 + i) as f32).collect();
        coarse.update(&a_row).unwrap();
        fine.update(&b_row).unwrap();
        expected.update(&a_row).unwrap();
        expected.update(&b_row).unwrap();
    }

    coarse.merge(&mut fine).unwrap();
    assert_eq!(coarse.shape(), &[2, 8]);
    assert_eq!(coarse.block_shape(), &[2, 2]);
    assert_eq!(coarse.sample_count(), 400);
    assert_eq!(coarse.total_weight(0).unwrap(), 400 * 4);
    assert_eq!(coarse.min(), expected.min());
    assert_eq!(coarse.max(), expected.max());
    for (got, want) in coarse.quantile(0.5).iter().zip(expected.quantile(0.5)) {
        assert!((got - want).abs() < 40.0, "got={got}, want={want}");
    }

    // 2. Finer blocked (size 4 with remainder 2) into coarser blocked (size 8 with remainder 2).
    let mut dst_rem =
        TensorDigest::<f32>::with_blocks(&[2, 10], BlockConfig::block_size(8, -1)).unwrap();
    let mut src_rem =
        TensorDigest::<f32>::with_blocks(&[2, 10], BlockConfig::block_size(4, -1)).unwrap();
    for step in 0..50 {
        let row: Vec<f32> = (0..20).map(|i| (step * 20 + i) as f32).collect();
        dst_rem.update(&row).unwrap();
        src_rem.update(&row).unwrap();
    }
    dst_rem.merge(&mut src_rem).unwrap();
    assert_eq!(dst_rem.total_weight(0).unwrap(), 100 * 8);
    assert_eq!(dst_rem.total_weight(1).unwrap(), 100 * 2);

    // 3. Equivalent partition (Size(4) vs Count(2) on [2, 8]).
    let mut by_size =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::block_size(4, -1)).unwrap();
    let mut by_count =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::blocks_per_axis(2, -1)).unwrap();
    by_size.update(&[1.0; 16]).unwrap();
    by_count.update(&[3.0; 16]).unwrap();
    by_size.merge(&mut by_count).unwrap();
    assert_eq!(by_size.total_weight(0).unwrap(), 8);
    assert_eq!(by_size.quantile(0.0), vec![1.0; 4]);
    assert_eq!(by_size.quantile(1.0), vec![3.0; 4]);

    // 4. Wide fan-in (> MERGE_FANIN = 64): elementwise [2, 128] into blocks_per_axis(1, -1).
    let mut wide_dst =
        TensorDigest::<f32>::with_blocks(&[2, 128], BlockConfig::blocks_per_axis(1, -1)).unwrap();
    let mut wide_src = TensorDigest::<f32>::new(&[2, 128]);
    let row: Vec<f32> = (0..256).map(|i| i as f32).collect();
    wide_dst.update(&row).unwrap();
    wide_src.update(&row).unwrap();
    wide_dst.merge(&mut wide_src).unwrap();
    assert_eq!(wide_dst.total_weight(0).unwrap(), 256);
    assert_eq!(wide_dst.min(), vec![0.0, 128.0]);
    assert_eq!(wide_dst.max(), vec![127.0, 255.0]);

    // 5. Rejections: misaligned sizes and crossing axes.
    let mut size6 =
        TensorDigest::<f32>::with_blocks(&[2, 10], BlockConfig::block_size(6, -1)).unwrap();
    assert!(size6.merge(&mut src_rem).unwrap_err().is_incompatible_layout());

    let mut axis0 =
        TensorDigest::<f32>::with_blocks(&[4, 4], BlockConfig::block_size(2, 0)).unwrap();
    let mut axis1 =
        TensorDigest::<f32>::with_blocks(&[4, 4], BlockConfig::block_size(2, 1)).unwrap();
    assert!(axis0.merge(&mut axis1).unwrap_err().is_incompatible_layout());
}

#[test]
fn coarsen_pools_blocks_to_coarser_layout() {
    let mut elem = TensorDigest::<f32>::new(&[2, 8]);
    let mut direct =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::block_size(4, -1)).unwrap();
    for step in 0..100 {
        let row: Vec<f32> = (0..16).map(|i| (step * 16 + i) as f32).collect();
        elem.update(&row).unwrap();
        direct.update(&row).unwrap();
    }

    let mut coarsened = elem.coarsen(BlockConfig::block_size(4, -1)).unwrap();
    assert_eq!(coarsened.shape(), &[2, 8]);
    assert_eq!(coarsened.block_shape(), &[2, 2]);
    assert_eq!(coarsened.sample_count(), 100);
    assert_eq!(coarsened.total_weight(0).unwrap(), 400);
    assert_eq!(coarsened.min(), direct.min());
    assert_eq!(coarsened.max(), direct.max());
    for (got, want) in coarsened.quantile(0.5).iter().zip(direct.quantile(0.5)) {
        assert!((got - want).abs() < 25.0, "got={got}, want={want}");
    }

    // Coarsen again from size 4 to full-axis block (count 1).
    let mut pooled = coarsened.coarsen(BlockConfig::blocks_per_axis(1, -1)).unwrap();
    assert_eq!(pooled.block_shape(), &[2, 1]);
    assert_eq!(pooled.total_weight(0).unwrap(), 800);
    assert_eq!(pooled.min(), vec![0.0, 8.0]);
    assert_eq!(pooled.max(), vec![99.0 * 16.0 + 7.0, 99.0 * 16.0 + 15.0]);

    // Equivalent partition (Identity fast path).
    let mut equiv = coarsened.coarsen(BlockConfig::blocks_per_axis(2, -1)).unwrap();
    assert_eq!(equiv.block_shape(), &[2, 2]);
    assert_eq!(equiv.quantile(0.5), coarsened.quantile(0.5));

    // Reject splitting or crossing axes.
    assert!(
        coarsened
            .coarsen(BlockConfig::block_size(2, -1))
            .unwrap_err()
            .is_incompatible_layout()
    );
    assert!(
        coarsened
            .coarsen(BlockConfig::block_size(2, 0))
            .unwrap_err()
            .is_incompatible_layout()
    );
    assert!(matches!(
        coarsened.coarsen(BlockConfig::block_size(2, 5)),
        Err(monatq::Error::InvalidConfig { .. })
    ));
}

#[test]
fn update_batch_matches_single_updates() {
    let mut single = TensorDigest::<f32>::new(&[4]);
    let mut batched = TensorDigest::<f32>::new(&[4]);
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

    let err = batched.update_batch(&[1.0, 2.0, 3.0]).unwrap_err();
    assert!(
        matches!(err, monatq::Error::ShapeMismatch { expected: 4, actual: 3 }),
        "unexpected error: {err}"
    );
}

#[test]
fn update_batch_rejects_nan_atomically() {
    let mut td =
        TensorDigest::<f32>::with_config(&[2], RankKnotConfig { buffer_capacity: 4 });
    td.update_batch(&[1.0, 2.0, 3.0, 4.0]).unwrap();
    let err = td
        .update_batch(&[5.0, 6.0, 7.0, f32::NAN])
        .expect_err("NaN batch must be rejected");
    assert!(err.is_invalid_input());
    assert_eq!(td.sample_count(), 2);
}

#[test]
fn merge_axis_reduces_selected_dimension() {
    let mut td = TensorDigest::<f32>::new(&[2, 3, 2]);
    for i in 0..600 {
        let x = i as f32 / 600.0;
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

    let mut one_d = TensorDigest::<f32>::new(&[4]);
    for i in 0..400 {
        let x = i as f32 / 400.0;
        one_d.update(&[x, x + 1.0, x + 2.0, x + 3.0]).unwrap();
    }
    let mut collapsed = one_d.merge_axis(0).unwrap();
    assert_eq!(collapsed.shape(), &[1]);
    assert!((collapsed.quantile(0.5)[0] - 2.0).abs() < 0.05);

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
fn cdf_and_quantile_into_work() {
    let mut td = TensorDigest::<f32>::new(&[2]);
    assert_eq!(td.cdf(0.0), vec![0.0, 0.0]);

    for i in 0..2_000 {
        let u = i as f32 / 2_000.0;
        let atom = if i < 1_000 { 0.0 } else { 10.0 };
        td.update(&[u, atom]).unwrap();
    }

    assert_eq!(td.cdf(-1.0)[0], 0.0);
    assert_eq!(td.cdf(2.0)[0], 1.0);
    assert!(td.cdf(f32::NAN)[0].is_nan());
    for x in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let p = td.cdf(x)[0];
        assert!((p - x).abs() < 0.02, "cdf({x}) = {p}");
    }

    let xs = [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0];
    let cell = td.cell_cdf(0, &xs).unwrap();
    assert!(cell.windows(2).all(|w| w[0] <= w[1]));
    for (&x, &p) in xs.iter().zip(&cell) {
        assert_eq!(p, td.cdf(x)[0]);
    }
    assert!(td.cell_cdf(99, &xs).is_err());

    let mut buf = vec![0.0_f32; 2];
    td.quantile_into(0.75, &mut buf).unwrap();
    assert_eq!(buf, td.quantile(0.75));
    assert!(matches!(
        td.quantile_into(0.5, &mut [0.0; 3]),
        Err(monatq::Error::ShapeMismatch { expected: 2, actual: 3 })
    ));
}

#[test]
fn cell_knots_exports_ordered_weighted_support() {
    let mut td = TensorDigest::<f32>::new(&[2]);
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
