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
    a.flush();
    b.flush();
    a.merge(&b).unwrap();
    let q50 = a.quantile(0.5).unwrap();
    assert!((q50[0] - 1.0).abs() < 0.03, "pos 0 median {}", q50[0]);
    assert!((q50[1] - 11.0).abs() < 0.03, "pos 1 median {}", q50[1]);
    assert!((q50[3] + 1.0).abs() < 0.03, "pos 3 median {}", q50[3]);
    assert_eq!(a.total_weight(0).unwrap(), 2_000);

    let wrong_numel = TensorDigest::<f32>::new(&[5]);
    let err = a.merge(&wrong_numel).unwrap_err();
    assert!(err.is_incompatible_layout(), "unexpected error: {err}");
    assert_eq!(a.total_weight(0).unwrap(), 2_000);

    let coarser =
        TensorDigest::<f32>::with_blocks(&[2, 2], BlockConfig::block_size(2, 1)).unwrap();
    let err = a.merge(&coarser).unwrap_err();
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

    coarse.flush();
    fine.flush();
    expected.flush();
    coarse.merge(&fine).unwrap();
    assert_eq!(coarse.shape(), &[2, 8]);
    assert_eq!(coarse.block_shape(), &[2, 2]);
    assert_eq!(coarse.sample_count(), 400);
    assert_eq!(coarse.total_weight(0).unwrap(), 400 * 4);
    assert_eq!(coarse.min().unwrap(), expected.min().unwrap());
    assert_eq!(coarse.max().unwrap(), expected.max().unwrap());
    for (got, want) in coarse
        .quantile(0.5)
        .unwrap()
        .iter()
        .zip(expected.quantile(0.5).unwrap())
    {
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
    dst_rem.flush();
    src_rem.flush();
    dst_rem.merge(&src_rem).unwrap();
    assert_eq!(dst_rem.total_weight(0).unwrap(), 100 * 8);
    assert_eq!(dst_rem.total_weight(1).unwrap(), 100 * 2);

    // 3. Equivalent partition (Size(4) vs Count(2) on [2, 8]).
    let mut by_size =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::block_size(4, -1)).unwrap();
    let mut by_count =
        TensorDigest::<f32>::with_blocks(&[2, 8], BlockConfig::blocks_per_axis(2, -1)).unwrap();
    by_size.update(&[1.0; 16]).unwrap();
    by_count.update(&[3.0; 16]).unwrap();
    by_size.flush();
    by_count.flush();
    by_size.merge(&by_count).unwrap();
    assert_eq!(by_size.total_weight(0).unwrap(), 8);
    assert_eq!(by_size.quantile(0.0).unwrap(), vec![1.0; 4]);
    assert_eq!(by_size.quantile(1.0).unwrap(), vec![3.0; 4]);

    // 4. Wide fan-in (> MERGE_FANIN = 64): elementwise [2, 128] into blocks_per_axis(1, -1).
    let mut wide_dst =
        TensorDigest::<f32>::with_blocks(&[2, 128], BlockConfig::blocks_per_axis(1, -1)).unwrap();
    let mut wide_src = TensorDigest::<f32>::new(&[2, 128]);
    let row: Vec<f32> = (0..256).map(|i| i as f32).collect();
    wide_dst.update(&row).unwrap();
    wide_src.update(&row).unwrap();
    wide_dst.flush();
    wide_src.flush();
    wide_dst.merge(&wide_src).unwrap();
    assert_eq!(wide_dst.total_weight(0).unwrap(), 256);
    assert_eq!(wide_dst.min().unwrap(), vec![0.0, 128.0]);
    assert_eq!(wide_dst.max().unwrap(), vec![127.0, 255.0]);

    // 5. Rejections: misaligned sizes and crossing axes.
    let mut size6 =
        TensorDigest::<f32>::with_blocks(&[2, 10], BlockConfig::block_size(6, -1)).unwrap();
    assert!(size6.merge(&src_rem).unwrap_err().is_incompatible_layout());

    let mut axis0 =
        TensorDigest::<f32>::with_blocks(&[4, 4], BlockConfig::block_size(2, 0)).unwrap();
    let axis1 =
        TensorDigest::<f32>::with_blocks(&[4, 4], BlockConfig::block_size(2, 1)).unwrap();
    assert!(axis0.merge(&axis1).unwrap_err().is_incompatible_layout());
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

    elem.flush();
    direct.flush();
    let coarsened = elem.coarsen(BlockConfig::block_size(4, -1)).unwrap();
    assert_eq!(coarsened.shape(), &[2, 8]);
    assert_eq!(coarsened.block_shape(), &[2, 2]);
    assert_eq!(coarsened.sample_count(), 100);
    assert_eq!(coarsened.total_weight(0).unwrap(), 400);
    assert_eq!(coarsened.min().unwrap(), direct.min().unwrap());
    assert_eq!(coarsened.max().unwrap(), direct.max().unwrap());
    for (got, want) in coarsened
        .quantile(0.5)
        .unwrap()
        .iter()
        .zip(direct.quantile(0.5).unwrap())
    {
        assert!((got - want).abs() < 25.0, "got={got}, want={want}");
    }

    // Coarsen again from size 4 to full-axis block (count 1).
    let pooled = coarsened.coarsen(BlockConfig::blocks_per_axis(1, -1)).unwrap();
    assert_eq!(pooled.block_shape(), &[2, 1]);
    assert_eq!(pooled.total_weight(0).unwrap(), 800);
    assert_eq!(pooled.min().unwrap(), vec![0.0, 8.0]);
    assert_eq!(pooled.max().unwrap(), vec![99.0 * 16.0 + 7.0, 99.0 * 16.0 + 15.0]);

    // Equivalent partition (Identity fast path).
    let equiv = coarsened.coarsen(BlockConfig::blocks_per_axis(2, -1)).unwrap();
    assert_eq!(equiv.block_shape(), &[2, 2]);
    assert_eq!(equiv.quantile(0.5).unwrap(), coarsened.quantile(0.5).unwrap());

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
    single.flush();
    batched.flush();

    for q in [0.0, 0.1, 0.5, 0.9, 1.0] {
        let s = single.quantile(q).unwrap();
        let b = batched.quantile(q).unwrap();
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
    td.flush();

    let merged = td.merge_axis(-2).unwrap();
    assert_eq!(merged.shape(), &[2, 2]);
    assert_eq!(merged.block_shape(), &[2, 2]);
    let q50 = merged.quantile(0.5).unwrap();
    assert!((q50[0] - 1.5).abs() < 0.05, "q50[0]={}", q50[0]);
    assert!((q50[1] - 101.5).abs() < 0.05, "q50[1]={}", q50[1]);
    assert!((q50[2] - 11.5).abs() < 0.05, "q50[2]={}", q50[2]);
    assert!((q50[3] - 201.5).abs() < 0.05, "q50[3]={}", q50[3]);

    let mut one_d = TensorDigest::<f32>::new(&[4]);
    for i in 0..400 {
        let x = i as f32 / 400.0;
        one_d.update(&[x, x + 1.0, x + 2.0, x + 3.0]).unwrap();
    }
    one_d.flush();
    let collapsed = one_d.merge_axis(0).unwrap();
    assert_eq!(collapsed.shape(), &[1]);
    assert!((collapsed.quantile(0.5).unwrap()[0] - 2.0).abs() < 0.05);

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
    assert_eq!(td.cdf(0.0).unwrap(), vec![0.0, 0.0]);

    for i in 0..2_000 {
        let u = i as f32 / 2_000.0;
        let atom = if i < 1_000 { 0.0 } else { 10.0 };
        td.update(&[u, atom]).unwrap();
    }

    assert_eq!(td.cdf(-1.0).unwrap()[0], 0.0);
    assert_eq!(td.cdf(2.0).unwrap()[0], 1.0);
    assert!(td.cdf(f32::NAN).unwrap()[0].is_nan());
    for x in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let p = td.cdf(x).unwrap()[0];
        assert!((p - x).abs() < 0.02, "cdf({x}) = {p}");
    }

    let xs = [-1.0, 0.0, 0.25, 0.5, 0.75, 1.0, 2.0];
    let cell = td.cell_cdf(0, &xs).unwrap();
    assert!(cell.windows(2).all(|w| w[0] <= w[1]));
    for (&x, &p) in xs.iter().zip(&cell) {
        assert_eq!(p, td.cdf(x).unwrap()[0]);
    }
    assert!(td.cell_cdf(99, &xs).is_err());

    let mut buf = vec![0.0_f32; 2];
    td.quantile_into(0.75, &mut buf).unwrap();
    assert_eq!(buf, td.quantile(0.75).unwrap());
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
    td.flush();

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

#[test]
fn merge_axes_reduces_multiple_dimensions_in_one_pass() {
    // 4-D tensor [B=2, C=3, H=2, W=2]: reduce [B, H, W] -> per-channel [C=3].
    let mut td = TensorDigest::<f32>::new(&[2, 3, 2, 2]);
    for step in 0..100 {
        let mut sample = Vec::with_capacity(24);
        for b in 0..2 {
            for c in 0..3 {
                for hw in 0..4 {
                    sample.push(c as f32 * 100.0 + (step * 8 + b * 4 + hw) as f32 * 0.01);
                }
            }
        }
        td.update(&sample).unwrap();
    }
    td.flush();

    let per_channel = td.merge_axes(&[0, 2, -1]).unwrap();
    assert_eq!(per_channel.shape(), &[3]);
    assert_eq!(per_channel.block_shape(), &[3]);
    assert_eq!(per_channel.min().unwrap(), vec![0.0, 100.0, 200.0]);
    for c in 0..3 {
        assert_eq!(per_channel.total_weight(c).unwrap(), 100 * 8);
    }

    // Reducing all axes produces a [1] scalar digest matching merge_all.
    let all = td.merge_axes(&[0, 1, 2, 3]).unwrap();
    assert_eq!(all.shape(), &[1]);
    assert_eq!(all.min().unwrap(), td.merge_all().unwrap().min().unwrap());
    assert_eq!(all.max().unwrap(), td.merge_all().unwrap().max().unwrap());

    // Duplicate or out-of-range axes are rejected.
    assert!(matches!(
        td.merge_axes(&[1, -3]),
        Err(monatq::Error::InvalidConfig { .. })
    ));
    assert!(matches!(
        td.merge_axes(&[4]),
        Err(monatq::Error::InvalidConfig { .. })
    ));
}

#[test]
fn slice_split_and_concat_are_exact_and_block_aware() {
    // Fused QKV-style [6, 4] split along axis 0 into [2, 4], [2, 4], [2, 4] and re-concatenated.
    let mut qkv =
        TensorDigest::<f32>::with_blocks(&[6, 4], BlockConfig::block_size(2, -1)).unwrap();
    for step in 0..100 {
        let row: Vec<f32> = (0..24).map(|i| (step * 24 + i) as f32).collect();
        qkv.update(&row).unwrap();
    }
    qkv.flush();

    let parts = qkv.split(0, &[2, 2, 2]).unwrap();
    assert_eq!(parts.len(), 3);
    for part in &parts {
        assert_eq!(part.shape(), &[2, 4]);
        assert_eq!(part.block_shape(), &[2, 2]);
        assert_eq!(part.block_config(), BlockConfig::Size { size: 2, axis: 1 });
    }
    let rejoined = TensorDigest::concat(&[&parts[0], &parts[1], &parts[2]], 0).unwrap();
    assert_eq!(rejoined.shape(), qkv.shape());
    assert_eq!(rejoined.block_shape(), qkv.block_shape());
    assert_eq!(rejoined.min().unwrap(), qkv.min().unwrap());
    assert_eq!(rejoined.max().unwrap(), qkv.max().unwrap());
    assert_eq!(rejoined.quantile(0.5).unwrap(), qkv.quantile(0.5).unwrap());

    // Slicing along the blocked axis on exact block boundaries succeeds; cutting inside fails.
    let left = qkv.slice(1, 0..2).unwrap();
    let right = qkv.slice(1, 2..4).unwrap();
    assert_eq!(left.shape(), &[6, 2]);
    assert_eq!(left.block_shape(), &[6, 1]);
    let recon = TensorDigest::concat(&[&left, &right], -1).unwrap();
    assert_eq!(recon.quantile(0.5).unwrap(), qkv.quantile(0.5).unwrap());

    assert!(qkv.slice(1, 1..3).unwrap_err().is_incompatible_layout());
    assert!(matches!(
        qkv.split(0, &[2, 3]),
        Err(monatq::Error::InvalidConfig { .. })
    ));
}

#[test]
fn abs_quantile_and_quantization_mse_work() {
    // Position 0: symmetric U(-1, 1) -> P(|X| <= t) = t.
    // Position 1: ReLU-like 50% 0.0, 50% U(0, 10) -> P(|X| <= t) = 0.5 + 0.5*(t/10).
    let mut td = TensorDigest::<f32>::new(&[2]);
    for i in 0..2_000 {
        let sym = -1.0 + 2.0 * (i as f32 + 0.5) / 2_000.0;
        let relu = if i < 1_000 {
            0.0
        } else {
            10.0 * ((i - 1_000) as f32 + 0.5) / 1_000.0
        };
        td.update(&[sym, relu]).unwrap();
    }

    let a90 = td.abs_quantile(0.9).unwrap();
    assert!((a90[0] - 0.9).abs() < 0.03, "sym abs_q(0.9)={}", a90[0]);
    assert!((a90[1] - 8.0).abs() < 0.25, "relu abs_q(0.9)={}", a90[1]);
    assert_eq!(td.cell_abs_quantile(0, 0.9).unwrap(), a90[0]);
    assert_eq!(td.cell_abs_quantile(1, 0.25).unwrap(), 0.0);
    assert!(td.cell_abs_quantile(0, f32::NAN).unwrap().is_nan());

    // Exact grid quantization yields 0 MSE; coarser scale yields higher MSE.
    let mut grid = TensorDigest::<f32>::new(&[2]);
    for i in -4..=4 {
        grid.update(&[i as f32 * 0.5, i as f32 * 2.0]).unwrap();
    }
    grid.flush();
    let exact_mse = grid.quantization_mse(&[0.5, 2.0], &[0.0, 0.0], -127, 127).unwrap();
    assert!(exact_mse[0] < 1e-6, "exact mse[0]={}", exact_mse[0]);
    assert!(exact_mse[1] < 1e-6, "exact mse[1]={}", exact_mse[1]);

    let coarse_mse = grid.quantization_mse(&[1.0, 4.0], &[0.0, 0.0], -127, 127).unwrap();
    assert!(coarse_mse[0] > 0.05);
    assert!(coarse_mse[1] > 0.5);

    assert!(grid.quantization_mse(&[0.0, 1.0], &[0.0, 0.0], -127, 127).is_err());
    assert!(grid.quantization_mse(&[1.0, 1.0], &[0.0, 0.0], 10, -10).is_err());
}

#[test]
fn readonly_queries_require_flush_and_work_across_threads() {
    let mut td = TensorDigest::<f32>::with_config(&[4], RankKnotConfig { buffer_capacity: 16 });
    assert!(td.is_flushed());
    for i in 0..5 {
        let v = i as f32;
        td.update(&[v, v + 10.0, v + 20.0, v + 30.0]).unwrap();
    }
    assert!(!td.is_flushed());
    assert!(td.quantile(0.5).unwrap_err().is_unflushed());
    assert!(td.min().unwrap_err().is_unflushed());
    assert!(td.analyze().unwrap_err().is_unflushed());
    assert!(td.to_bytes().unwrap_err().is_unflushed());
    assert!(td.merge_all().unwrap_err().is_unflushed());
    assert!(td.slice(0, 0..2).unwrap_err().is_unflushed());
    assert_eq!(td.sample_count(), 5);
    assert_eq!(td.total_weight(0).unwrap(), 5);

    td.flush();
    assert!(td.is_flushed());
    let q50 = td.quantile(0.5).unwrap();
    assert_eq!(td.cell_quantiles(1, &[0.0, 1.0]).unwrap(), vec![10.0, 14.0]);

    // Concurrent read-only queries via `Arc<TensorDigest<f32>>`.
    let shared = std::sync::Arc::new(td);
    let expected = &q50;
    std::thread::scope(|s| {
        for _ in 0..4 {
            let d = std::sync::Arc::clone(&shared);
            s.spawn(move || {
                assert_eq!(&d.quantile(0.5).unwrap(), expected);
                assert_eq!(d.min().unwrap(), vec![0.0, 10.0, 20.0, 30.0]);
            });
        }
    });
}
