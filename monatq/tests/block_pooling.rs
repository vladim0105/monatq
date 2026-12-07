use monatq::{BlockConfig, Error, RankKnotConfig, TensorDigest};

fn sample(step: usize) -> Vec<f32> {
    (0..20).map(|i| (step * 100 + i) as f32).collect()
}

#[test]
fn explicit_elementwise_matches_default() {
    let mut old = TensorDigest::<f32>::with_config(&[2, 5, 2], RankKnotConfig { buffer_capacity: 3 });
    let mut new = TensorDigest::<f32>::with_block_config(
        &[2, 5, 2],
        RankKnotConfig { buffer_capacity: 3 },
        BlockConfig::Elementwise,
    )
    .unwrap();
    for step in 0..17 {
        let row = sample(step);
        old.update(&row).unwrap();
        new.update(&row).unwrap();
    }
    old.flush();
    new.flush();
    for q in [0.0, 0.25, 0.5, 1.0] {
        assert_eq!(old.quantile(q).unwrap(), new.quantile(q).unwrap());
    }
    let loaded = TensorDigest::<f32>::from_bytes(&new.to_bytes().unwrap()).unwrap();
    assert_eq!(loaded.block_config(), BlockConfig::Elementwise);
}

#[test]
fn pools_nonlast_axis_and_partial_tail_across_updates() {
    let mut d =
        TensorDigest::<f32>::with_blocks(&[2, 5, 2], BlockConfig::blocks_per_axis(2, 1)).unwrap();
    assert_eq!(d.block_shape(), &[2, 2, 2]);
    assert_eq!(d.block_count(), 8);
    assert_eq!(d.shape(), &[2, 5, 2]);
    assert_eq!(d.numel(), 20);
    assert_eq!(d.block_config(), BlockConfig::Count { count: 2, axis: 1 });
    for step in 0..2 {
        d.update(&sample(step)).unwrap();
    }
    let mut outlier = sample(2);
    outlier[8] = 1.0e9;
    d.update(&outlier).unwrap();
    d.flush();
    d.flush();

    assert_eq!(d.total_weight(0).unwrap(), 9);
    assert_eq!(d.total_weight(2).unwrap(), 6);
    assert_eq!(d.quantile(0.5).unwrap().len(), 8);
    assert_eq!(d.cell_quantiles(2, &[0.0, 1.0]).unwrap(), vec![6.0, 1.0e9]);
    assert!(matches!(
        d.cell_quantiles(8, &[0.0]),
        Err(Error::IndexOutOfBounds { .. })
    ));

    let merged = d.merge_cells(&[0, 2]).unwrap();
    assert_eq!(merged.shape(), &[1]);
    assert_eq!(merged.block_shape(), &[1]);
    assert_eq!(merged.total_weight(0).unwrap(), 15);
    assert_eq!(
        merged.cell_quantiles(0, &[0.0, 1.0]).unwrap(),
        vec![0.0, 1.0e9]
    );
}

#[test]
fn scalar_snapshots_remain_supported() {
    let mut d = TensorDigest::<f32>::new(&[]);
    d.update(&[7.0]).unwrap();
    d.flush();
    let restored = TensorDigest::<f32>::from_bytes(&d.to_bytes().unwrap()).unwrap();
    assert_eq!(restored.shape(), &[]);
    assert_eq!(restored.quantile(0.5).unwrap(), vec![7.0]);
}

#[test]
fn zero_length_axis_is_safe() {
    let mut digest =
        TensorDigest::<f32>::with_blocks(&[2, 0, 3], BlockConfig::blocks_per_axis(16, 1)).unwrap();
    assert_eq!(digest.block_shape(), &[2, 0, 3]);
    assert_eq!(digest.block_count(), 0);
    digest.update(&[]).unwrap();
    digest.flush();
    assert!(digest.quantile(0.5).unwrap().is_empty());
    let restored = TensorDigest::<f32>::from_bytes(&digest.to_bytes().unwrap()).unwrap();
    assert_eq!(restored.block_shape(), &[2, 0, 3]);
}

#[test]
fn integer_blocks_pool_raw_values_and_roundtrip() {
    let mut d =
        TensorDigest::<i32>::with_blocks(&[2, 5], BlockConfig::blocks_per_axis(2, 1)).unwrap();
    d.update(&[0, 0, 0, 1000, 5, -10, -10, -10, -10, -5])
        .unwrap();
    d.flush();
    assert_eq!(d.quantile(1.0).unwrap(), vec![0.0, 1000.0, -10.0, -5.0]);
    assert_eq!(d.total_weight(0).unwrap(), 3);
    assert_eq!(d.total_weight(1).unwrap(), 2);
    let filtered = d.without_zeros().unwrap();
    assert_eq!(filtered.block_shape(), &[2, 2]);
    let mut restored = TensorDigest::<i32>::from_bytes(&d.to_bytes().unwrap()).unwrap();
    restored.update(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
    d.update(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).unwrap();
    restored.flush();
    d.flush();
    assert_eq!(restored.quantile(1.0).unwrap(), d.quantile(1.0).unwrap());
    assert_eq!(restored.total_weight(0).unwrap(), 6);
}

#[test]
fn block_config_is_validated_without_panics() {
    let result = TensorDigest::<f32>::with_blocks(&[2, 3], BlockConfig::blocks_per_axis(2, 2));
    assert!(matches!(result, Err(Error::InvalidConfig { .. })));

    let overflow =
        TensorDigest::<f32>::with_blocks(&[usize::MAX, 2], BlockConfig::blocks_per_axis(1, 0));
    assert!(matches!(overflow, Err(Error::InvalidConfig { .. })));

    for zero in [
        BlockConfig::blocks_per_axis(0, 1),
        BlockConfig::block_size(0, 1),
    ] {
        let result = TensorDigest::<f32>::with_blocks(&[2, 3], zero);
        assert!(matches!(result, Err(Error::InvalidConfig { .. })));
    }
}

#[test]
fn zero_one_and_overlong_requested_counts_have_defined_semantics() {
    let mut identity = TensorDigest::<f32>::with_blocks(&[2, 5], BlockConfig::Elementwise).unwrap();
    let mut one =
        TensorDigest::<f32>::with_blocks(&[2, 5], BlockConfig::blocks_per_axis(1, 1)).unwrap();
    let mut clamped =
        TensorDigest::<f32>::with_blocks(&[2, 5], BlockConfig::blocks_per_axis(99, 1)).unwrap();
    let row: Vec<f32> = (0..10).map(|v| v as f32).collect();
    identity.update(&row).unwrap();
    one.update(&row).unwrap();
    clamped.update(&row).unwrap();
    identity.flush();
    one.flush();
    clamped.flush();

    assert_eq!(identity.block_shape(), &[2, 5]);
    assert_eq!(identity.block_config(), BlockConfig::Elementwise);
    assert_eq!(identity.quantile(1.0).unwrap(), row);
    assert_eq!(one.block_shape(), &[2, 1]);
    assert_eq!(one.total_weight(0).unwrap(), 5);
    assert_eq!(one.total_weight(1).unwrap(), 5);
    assert_eq!(clamped.block_shape(), &[2, 5]);
    assert_eq!(
        clamped.block_config(),
        BlockConfig::Count { count: 5, axis: 1 }
    );
    assert_eq!(clamped.quantile(1.0).unwrap(), row);
}

#[test]
fn axis_129_is_partitioned_into_sixteen_balanced_blocks() {
    let shape = [256, 129, 2];
    let mut digest =
        TensorDigest::<f32>::with_blocks(&shape, BlockConfig::blocks_per_axis(16, 1)).unwrap();
    assert_eq!(digest.block_shape(), &[256, 16, 2]);
    assert_eq!(digest.block_count(), 256 * 16 * 2);
    assert_eq!(digest.shape(), &shape);
    assert_eq!(digest.numel(), 256 * 129 * 2);

    let mut row = vec![0.0; digest.numel()];
    for outer in 0..256 {
        for axis in 0..129 {
            for inner in 0..2 {
                row[(outer * 129 + axis) * 2 + inner] = axis as f32;
            }
        }
    }
    row[8 * 2] = 10_000.0;
    digest.update(&row).unwrap();
    digest.flush();
    digest.flush();

    assert_eq!(digest.total_weight(0).unwrap(), 9);
    for block_axis in 1..16 {
        assert_eq!(digest.total_weight(block_axis * 2).unwrap(), 8);
    }
    assert_eq!(
        digest.cell_quantiles(0, &[0.0, 1.0]).unwrap(),
        vec![0.0, 10_000.0]
    );
    assert_eq!(
        digest.cell_quantiles(2, &[0.0, 1.0]).unwrap(),
        vec![9.0, 16.0]
    );
}

#[test]
fn uneven_block_merges_preserve_weights_and_continue() {
    let mut blocked =
        TensorDigest::<f32>::with_blocks(&[5], BlockConfig::blocks_per_axis(2, 0)).unwrap();
    let mut reference = TensorDigest::<f32>::new(&[1]);
    for _ in 0..20 {
        blocked.update(&[0.0, 0.0, 0.0, 10.0, 10.0]).unwrap();
        for value in [0.0, 0.0, 0.0, 10.0, 10.0] {
            reference.update(&[value]).unwrap();
        }
    }

    blocked.flush();
    reference.flush();
    assert_eq!(blocked.total_weight(0).unwrap(), 60);
    assert_eq!(blocked.total_weight(1).unwrap(), 40);
    let mut merged = blocked.merge_all().unwrap();
    assert_eq!(merged.shape(), &[1]);
    assert_eq!(merged.block_shape(), &[1]);
    assert_eq!(merged.total_weight(0).unwrap(), 100);
    assert_eq!(
        merged.quantiles(&[0.0, 0.5, 1.0]).unwrap(),
        reference.quantiles(&[0.0, 0.5, 1.0]).unwrap()
    );

    for _ in 0..25 {
        merged.update(&[10.0]).unwrap();
        reference.update(&[10.0]).unwrap();
    }
    merged.flush();
    reference.flush();
    assert_eq!(merged.total_weight(0).unwrap(), 125);
    let merged_q = merged.quantiles(&[0.0, 0.5, 1.0]).unwrap();
    let reference_q = reference.quantiles(&[0.0, 0.5, 1.0]).unwrap();
    assert_eq!(merged_q[0], reference_q[0]);
    assert_eq!(merged_q[2], reference_q[2]);
    assert!((merged_q[1][0] - reference_q[1][0]).abs() < 1.0);
}

#[test]
fn channel_and_all_merges_visit_compact_blocks_once() {
    let mut digest =
        TensorDigest::<f32>::with_blocks(&[2, 5, 2], BlockConfig::blocks_per_axis(2, 1)).unwrap();
    digest.update(&sample(0)).unwrap();
    digest.flush();
    let channel = digest.merge_channels(&[1]).unwrap();
    assert_eq!(channel.total_weight(0).unwrap(), 10);
    let all = digest.merge_all().unwrap();
    assert_eq!(all.total_weight(0).unwrap(), 20);
}

#[test]
fn blocked_snapshot_roundtrip_preserves_layout_weights_and_queries() {
    let mut rk =
        TensorDigest::<f32>::with_blocks(&[2, 5, 2], BlockConfig::blocks_per_axis(2, 1)).unwrap();
    for step in 0..13 {
        rk.update(&sample(step)).unwrap();
    }
    rk.flush();

    let rk_q = rk.quantiles(&[0.0, 0.5, 1.0]).unwrap();
    let mut rk2 = TensorDigest::<f32>::from_bytes(&rk.to_bytes().unwrap()).unwrap();
    assert_eq!(rk2.block_shape(), &[2, 2, 2]);
    assert_eq!(rk2.block_config(), BlockConfig::Count { count: 2, axis: 1 });
    assert_eq!(rk2.shape(), &[2, 5, 2]);
    assert_eq!(rk2.total_weight(6).unwrap(), 26);
    assert_eq!(rk2.quantiles(&[0.0, 0.5, 1.0]).unwrap(), rk_q);

    rk2.update(&sample(13)).unwrap();
    rk.update(&sample(13)).unwrap();
    rk2.flush();
    rk.flush();
    assert_eq!(rk2.total_weight(0).unwrap(), 42);
    assert_eq!(
        rk2.quantiles(&[0.0, 0.5, 1.0]).unwrap(),
        rk.quantiles(&[0.0, 0.5, 1.0]).unwrap()
    );

    assert!(matches!(
        monatq::from_bytes(&rk.to_bytes().unwrap()).unwrap(),
        monatq::AnyTensorDigest::F32(_)
    ));
}
