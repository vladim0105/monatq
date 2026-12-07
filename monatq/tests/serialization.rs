use monatq::{AnyTensorDigest, TensorDigest};

fn make_f32_digest() -> TensorDigest<f32> {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    for i in 0..500u32 {
        digest.update(&[i as f32 * 0.002]).unwrap();
    }
    digest.flush();
    digest
}

fn make_i32_digest() -> TensorDigest<i32> {
    let mut digest = TensorDigest::<i32>::new(&[2]);
    for i in 0..50 {
        digest.update(&[i, -i]).unwrap();
    }
    digest.flush();
    digest
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("monatq_{name}_{}.bin", std::process::id()))
}

#[test]
fn file_roundtrip() {
    let original = make_f32_digest();
    let expected = original.quantiles(&[0.1, 0.5, 0.9]).unwrap();
    let path = temp_path("file_roundtrip");

    original.save(&path).expect("save failed");
    let loaded = TensorDigest::<f32>::load(&path).expect("load failed");
    std::fs::remove_file(&path).ok();

    assert_eq!(loaded.shape(), original.shape());
    assert_eq!(loaded.block_count(), original.block_count());
    assert_eq!(loaded.quantiles(&[0.1, 0.5, 0.9]).unwrap(), expected);
}

#[test]
fn runtime_dtype_autodetection_from_bytes() {
    let f32_digest = make_f32_digest();
    let f32_bytes = f32_digest.to_bytes().expect("f32 serialization failed");
    match monatq::from_bytes(&f32_bytes).expect("f32 autodetection failed") {
        AnyTensorDigest::F32(loaded) => {
            assert_eq!(
                loaded.quantile(0.5).unwrap(),
                f32_digest.quantile(0.5).unwrap()
            );
        }
        other => panic!("expected f32 snapshot, got {}", other.dtype_name()),
    }

    let i32_digest = make_i32_digest();
    let i32_bytes = i32_digest.to_bytes().expect("i32 serialization failed");
    match monatq::from_bytes(&i32_bytes).expect("i32 autodetection failed") {
        AnyTensorDigest::I32(loaded) => {
            assert_eq!(loaded.quantile(0.5).unwrap(), i32_digest.quantile(0.5).unwrap());
        }
        other => panic!("expected i32 snapshot, got {}", other.dtype_name()),
    }
}

#[test]
fn file_and_bytes_formats_are_cross_compatible() {
    let original = make_f32_digest();
    let expected = original.quantile(0.5).unwrap();
    let path = temp_path("cross_compatible");

    original.save(&path).expect("save failed");
    let file_bytes = std::fs::read(&path).expect("read failed");
    let loaded_from_file_bytes =
        TensorDigest::<f32>::from_bytes(&file_bytes).expect("from_bytes failed");
    assert_eq!(loaded_from_file_bytes.quantile(0.5).unwrap(), expected);

    let memory_bytes = original.to_bytes().expect("to_bytes failed");
    std::fs::write(&path, memory_bytes).expect("write failed");
    let loaded_from_memory_bytes = monatq::load(&path).expect("load failed");
    std::fs::remove_file(&path).ok();
    match loaded_from_memory_bytes {
        AnyTensorDigest::F32(loaded) => assert_eq!(loaded.quantile(0.5).unwrap(), expected),
        other => panic!("expected f32 snapshot, got {}", other.dtype_name()),
    }
}

#[test]
fn to_bytes_includes_pending_data() {
    let mut digest = TensorDigest::<f32>::new(&[1]);
    for step in 0..10 {
        digest.update(&[step as f32]).unwrap();
    }
    assert!(digest.to_bytes().unwrap_err().is_unflushed());
    digest.flush();
    let bytes = digest.to_bytes().expect("serialization failed");
    let loaded = TensorDigest::<f32>::from_bytes(&bytes).expect("deserialization failed");
    assert_eq!(loaded.total_weight(0).unwrap(), 10);
    assert_eq!(loaded.quantile(0.5).unwrap(), digest.quantile(0.5).unwrap());
}

#[test]
fn typed_from_bytes_rejects_dtype_mismatch() {
    let digest = make_f32_digest();
    let bytes = digest.to_bytes().expect("serialization failed");
    let error =
        TensorDigest::<i32>::from_bytes(&bytes).expect_err("expected a dtype mismatch");

    assert!(error.is_invalid_snapshot(), "unexpected error: {error}");
    assert!(error.to_string().contains("dtype mismatch"));
}

#[test]
fn invalid_byte_inputs_are_rejected() {
    for bytes in [&[][..], &[1, 2, 3][..]] {
        let error = monatq::from_bytes(bytes).expect_err("invalid input unexpectedly loaded");
        assert!(error.is_invalid_snapshot(), "unexpected error: {error}");
    }

    let empty_payload = zstd::encode_all(&[][..], 3).expect("compression failed");
    let empty_error =
        monatq::from_bytes(&empty_payload).expect_err("empty payload unexpectedly loaded");
    assert!(
        empty_error.is_invalid_snapshot(),
        "unexpected error: {empty_error}"
    );

    let unknown_payload = zstd::encode_all(&[99][..], 3).expect("compression failed");
    let unknown_error =
        monatq::from_bytes(&unknown_payload).expect_err("unknown tag unexpectedly loaded");
    assert!(
        unknown_error.is_invalid_snapshot(),
        "unexpected error: {unknown_error}"
    );

    let valid_digest = make_f32_digest();
    let mut truncated = valid_digest.to_bytes().expect("serialization failed");
    truncated.truncate(truncated.len() / 2);
    let truncated_error = TensorDigest::<f32>::from_bytes(&truncated)
        .expect_err("truncated snapshot unexpectedly loaded");
    assert!(
        truncated_error.is_invalid_snapshot(),
        "unexpected error: {truncated_error}"
    );
}

#[test]
fn obsolete_and_wrong_version_snapshots_are_rejected() {
    for version in [0_u16, 4, 5, 6, 7, u16::MAX] {
        let header = bincode2::serialize(&(0x52_u8, version, 32_u32, 0_u8)).unwrap();
        let bytes = zstd::encode_all(header.as_slice(), 3).unwrap();
        for error in [
            monatq::from_bytes(&bytes).unwrap_err(),
            TensorDigest::<f32>::from_bytes(&bytes).unwrap_err(),
        ] {
            assert!(error.is_invalid_snapshot(), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("unsupported RankKnot snapshot version"),
                "{error}"
            );
        }
    }
}

#[test]
fn truncated_payloads_are_rejected() {
    let mut rk = TensorDigest::<f32>::new(&[2]);
    rk.update(&[1.0, 2.0]).unwrap();
    rk.flush();
    let bytes = rk.to_bytes().unwrap();
    let payload = zstd::decode_all(bytes.as_slice()).unwrap();
    for len in [1, payload.len() / 2, payload.len() - 1] {
        let truncated = zstd::encode_all(&payload[..len], 3).unwrap();
        let error = monatq::from_bytes(&truncated).expect_err("truncated payload loaded");
        assert!(error.is_invalid_snapshot(), "unexpected error: {error}");
    }
}

fn assert_roundtrip_continuation<T>()
where
    T: monatq::TensorValue + serde::Serialize + serde::de::DeserializeOwned,
{
    for (shape, blocks) in [
        (&[5, 2][..], None),
        (
            &[5, 2][..],
            Some(monatq::BlockConfig::blocks_per_axis(2, 0)),
        ),
        (&[][..], None),
        (&[0, 2][..], None),
    ] {
        for initial_samples in [0, 37] {
            let mut original = match blocks {
                Some(blocks) => TensorDigest::<T>::with_blocks(shape, blocks).unwrap(),
                None => TensorDigest::<T>::new(shape),
            };
            let row = |step: usize| {
                (0..shape.iter().product())
                    .map(|index| T::from_f32(((step * 7 + index * 11) % 53) as f32 - 26.0))
                    .collect::<Vec<_>>()
            };
            for step in 0..initial_samples {
                original.update(&row(step)).unwrap();
            }
            original.flush();
            let bytes = original.to_bytes().unwrap();
            let mut restored = TensorDigest::<T>::from_bytes(&bytes).unwrap();
            assert_eq!(restored.shape(), original.shape());
            assert_eq!(restored.block_count(), original.block_count());
            assert_eq!(restored.block_shape(), original.block_shape());
            assert_eq!(restored.numel(), original.numel());
            assert_eq!(restored.block_config(), original.block_config());
            assert_eq!(restored.to_bytes().unwrap(), bytes);

            let qs = &[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
            assert_eq!(restored.quantiles(qs).unwrap(), original.quantiles(qs).unwrap());

            for step in initial_samples..initial_samples + 270 {
                let values = row(step);
                original.update(&values).unwrap();
                restored.update(&values).unwrap();
            }
            original.flush();
            restored.flush();
            assert_eq!(restored.quantiles(qs).unwrap(), original.quantiles(qs).unwrap());
            for index in 0..original.block_count() {
                assert_eq!(
                    restored.total_weight(index).unwrap(),
                    original.total_weight(index).unwrap()
                );
            }
            assert_eq!(restored.to_bytes().unwrap(), original.to_bytes().unwrap());
        }
    }
}

#[test]
fn snapshots_restore_query_state_and_continuable_storage_for_all_types_and_layouts() {
    assert_roundtrip_continuation::<f32>();
    assert_roundtrip_continuation::<i32>();
}
