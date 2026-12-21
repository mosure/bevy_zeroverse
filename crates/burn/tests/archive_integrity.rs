//! Test public readers on syntactically valid archives with contradictory
//! camera, pose and pixel data. Errors must reach the caller without a panic.
use bevy_zeroverse::{
    render::color::ColorEncoding,
    sample::{Sample, View},
};
use bevy_zeroverse_burn::{
    chunk::{ColorCodec, load_chunk, save_chunk, save_chunk_with_codec},
    compression::Compression,
    fs::{load_sample_dir, save_sample_to_fs, save_sample_to_fs_with_codec},
};
use safetensors::{Dtype, SafeTensors, serialize, tensor::TensorView};
use std::fs;
use tempfile::tempdir;

fn stereo() -> Sample {
    Sample {
        views: [0.25f32, 0.75]
            .into_iter()
            .map(|x| View {
                world_from_view: [[x; 4]; 4],
                fovy: x,
                near: x,
                far: x + 100.,
                time: 0.125,
                color: bytemuck::cast_slice(&[[x, x, x, 1.]; 6]).to_vec(),
                ..Default::default()
            })
            .collect(),
        view_dim: 2,
        color_encoding: ColorEncoding::Srgb,
        ..Default::default()
    }
}

#[test]
fn indexed_chunks_and_folders_remain_in_order_past_six_digits() {
    use bevy_zeroverse_burn::{chunk::discover_chunks, dataset::ChunkDataset, fs::FsDataset};
    use burn::data::dataset::Dataset;
    let dir = tempdir().unwrap();
    for (index, marker) in [(1_000_000, 0.8), (999_999, 0.6), (2, 0.4)] {
        let mut room = stereo();
        room.views[0].fovy = marker;
        save_chunk(
            &[room.clone()],
            dir.path(),
            index,
            Compression::None,
            3,
            2,
            false,
        )
        .unwrap();
        save_sample_to_fs(&room, dir.path(), index, 3, 2, false).unwrap();
    }
    fs::create_dir(dir.path().join("0.safetensors")).unwrap();
    fs::write(dir.path().join("0.safetensors.partial"), b"incomplete").unwrap();
    assert_eq!(discover_chunks(dir.path()).unwrap().len(), 3);
    let chunks = ChunkDataset::from_dir(dir.path()).unwrap();
    let folders = FsDataset::from_dir(dir.path()).unwrap();
    for (index, marker) in [0.4, 0.6, 0.8].into_iter().enumerate() {
        assert_eq!(chunks.get_shared(index).unwrap().views[0].fovy, marker);
        assert_eq!(folders.get(index).unwrap().views[0].fovy, marker);
    }
}

#[test]
fn every_codec_preserves_single_step_camera_order_and_raw_pixels() {
    let sample = stereo();
    for compression in [
        Compression::None,
        Compression::Lz4 { level: 0 },
        Compression::Zstd { level: 1 },
    ] {
        let dir = tempdir().unwrap();
        let path = save_chunk_with_codec(
            std::slice::from_ref(&sample),
            dir.path(),
            0,
            compression,
            3,
            2,
            false,
            ColorCodec::Raw,
        )
        .unwrap();
        let loaded = load_chunk(path).unwrap();
        assert_eq!(loaded, std::slice::from_ref(&sample));
    }
}

#[test]
fn bad_camera_axes_shapes_or_types_cannot_index_outside_a_stored_tensor() {
    let dir = tempdir().unwrap();
    let path = save_chunk(&[stereo()], dir.path(), 0, Compression::None, 3, 2, false).unwrap();
    let bytes = fs::read(&path).unwrap();
    let original = SafeTensors::deserialize(&bytes).unwrap();
    for (name, dtype, shape, data) in [
        (
            "world_from_view",
            Dtype::F32,
            vec![1, 2, 1, 4, 4],
            vec![0; 128],
        ),
        ("time", Dtype::F32, vec![1, 1, 1, 1], vec![0; 4]),
        ("near", Dtype::I32, vec![1, 1, 2, 1], vec![0; 8]),
        ("aabb", Dtype::F32, vec![1, 2], vec![0; 8]),
        ("object_obb_center", Dtype::F32, vec![1, 1, 3], vec![0; 12]),
        (
            "human_pose_position",
            Dtype::F32,
            vec![1, 1, 1, 1, 3],
            vec![0; 12],
        ),
        (
            "color_shape",
            Dtype::I64,
            vec![6],
            bytemuck::cast_slice(&[1i64, 1, 2, 3, 2, 3]).to_vec(),
        ),
        (
            "color_shape",
            Dtype::I64,
            vec![6],
            bytemuck::cast_slice(&[i64::MAX, 3, 2, 2, 3, 3]).to_vec(),
        ),
        (
            "color_shape",
            Dtype::I64,
            vec![6],
            bytemuck::cast_slice(&[1_000_000i64, 2, 2, 2, 3, 3]).to_vec(),
        ),
    ] {
        let mut items = original.tensors();
        items.retain(|(key, _)| key != name);
        items.push((name.into(), TensorView::new(dtype, shape, &data).unwrap()));
        fs::write(&path, serialize(items, None).unwrap()).unwrap();
        assert!(load_chunk(&path).is_err(), "unexpectedly accepted {name}");
    }
}

#[test]
fn malformed_repeated_and_missing_jpegs_do_not_alias_valid_cameras() {
    let dir = tempdir().unwrap();
    let path = save_chunk(&[stereo()], dir.path(), 0, Compression::None, 3, 2, false).unwrap();
    let bytes = fs::read(&path).unwrap();
    let original = SafeTensors::deserialize(&bytes).unwrap();
    for replacement in [None, Some("two"), Some("2"), Some("00")] {
        let mut items = original.tensors();
        items.retain(|(key, _)| key != "color_jpg_1");
        if let Some(index) = replacement {
            items.push((
                format!("color_jpg_{index}"),
                original.tensor("color_jpg_1").unwrap(),
            ));
        }
        fs::write(&path, serialize(items, None).unwrap()).unwrap();
        assert!(load_chunk(&path).is_err(), "accepted {replacement:?}");
    }
}

#[test]
fn numeric_files_take_priority_and_missing_views_do_not_fall_back_to_previews() {
    let dir = tempdir().unwrap();
    let sample = stereo();
    let path =
        save_sample_to_fs_with_codec(&sample, dir.path(), 0, 3, 2, false, ColorCodec::Raw).unwrap();
    fs::write(path.join("color_000_00.jpg"), b"unavailable preview").unwrap();
    assert_eq!(load_sample_dir(&path).unwrap(), sample);
    fs::remove_file(path.join("color_000_01.npz")).unwrap();
    assert!(load_sample_dir(path).is_err());
}

#[test]
fn partial_grid_failed_export_and_retry_do_not_replace_committed_samples() {
    let dir = tempdir().unwrap();
    let sample = stereo();
    let mut bad = sample.clone();
    bad.views[1].color.clear();
    assert!(save_sample_to_fs(&bad, dir.path(), 0, 3, 2, false).is_err());
    // A failure after staging must also allow a retry at this index.
    bad = sample.clone();
    bad.views
        .iter_mut()
        .for_each(|view| view.co_visibility = vec![0; 96]);
    assert!(save_sample_to_fs(&bad, dir.path(), 0, 3, 2, false).is_err());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    let path = save_sample_to_fs(&sample, dir.path(), 0, 3, 2, false).unwrap();
    assert!(save_sample_to_fs(&sample, dir.path(), 0, 3, 2, false).is_err());
    assert_eq!(load_sample_dir(path).unwrap().view_dim, 2);

    let empty = Sample {
        view_dim: 2,
        ..Default::default()
    };
    assert!(save_sample_to_fs(&empty, dir.path(), 1, 3, 2, false).is_err());
    assert!(save_sample_to_fs(&sample, dir.path(), 1, u32::MAX, 4, false).is_err());
    assert!(
        save_chunk(
            &[sample],
            dir.path(),
            0,
            Compression::None,
            1,
            u32::MAX,
            false
        )
        .is_err()
    );
}

#[test]
fn position_only_chunks_keep_binary_hits_and_read_legacy_xyz() {
    let mut sample = stereo();
    let pixels = [
        [0_f32, 0., 0., 1.],
        [0.; 4],
        [0., 0.5, 0., 1.],
        [-1., 2., 3., 1.],
        [1.; 4],
        [0.; 4],
    ];
    for view in &mut sample.views {
        view.color.clear();
        view.position = bytemuck::cast_slice(&pixels).to_vec();
    }
    let dir = tempdir().unwrap();
    let path = save_chunk(
        std::slice::from_ref(&sample),
        dir.path(),
        0,
        Compression::None,
        3,
        2,
        false,
    )
    .unwrap();
    assert_eq!(load_chunk(&path).unwrap()[0].views, sample.views);
    let bytes = fs::read(&path).unwrap();
    let original = SafeTensors::deserialize(&bytes).unwrap();
    let mut items = original.tensors();
    items.retain(|(name, _)| name != "position_valid");
    fs::write(&path, serialize(items.clone(), None).unwrap()).unwrap();
    let legacy = load_chunk(&path).unwrap();
    for view in &legacy[0].views {
        let mut inferred = pixels;
        inferred[0][3] = 0.; // old XYZ files cannot identify a hit at the minimum corner
        assert_eq!(view.position, bytemuck::cast_slice::<_, u8>(&inferred));
    }
    for (dtype, shape, data) in [
        (Dtype::U8, vec![1, 1, 2, 3, 2, 1], vec![0; 12]),
        (Dtype::U8, vec![1, 1, 2, 2, 3, 1], vec![2; 12]),
        (Dtype::F32, vec![1, 1, 2, 2, 3, 1], vec![0; 48]),
    ] {
        let mut broken = items.clone();
        broken.push((
            "position_valid".into(),
            TensorView::new(dtype, shape, &data).unwrap(),
        ));
        fs::write(&path, serialize(broken, None).unwrap()).unwrap();
        assert!(load_chunk(&path).is_err());
    }
    let mut orphan = original.tensors();
    orphan.retain(|(name, _)| name != "position");
    fs::write(&path, serialize(orphan, None).unwrap()).unwrap();
    assert!(load_chunk(path).is_err());

    let path = save_sample_to_fs(&sample, dir.path(), 0, 3, 2, false).unwrap();
    assert_eq!(load_sample_dir(&path).unwrap().views, sample.views);
    let file = fs::File::create(path.join("position_000_00.npz")).unwrap();
    let mut legacy = ndarray_npy::NpzWriter::new(file);
    legacy
        .add_array("position", &ndarray::Array3::<f32>::zeros((2, 3, 3)))
        .unwrap();
    legacy.finish().unwrap();
    assert!(load_sample_dir(&path).is_err());
}

#[test]
fn position_hits_in_mixed_resolution_cameras_are_checked_in_both_directions() {
    use bevy_zeroverse::calibration::CameraCalibration;
    let dir = tempdir().unwrap();
    let mut sample = stereo();
    for (view, w) in sample.views.iter_mut().zip([3u32, 4]) {
        view.calibration =
            Some(CameraCalibration::centered_pinhole(w, 2, 1., w as f32 / 2.).unwrap());
        view.trajectory_progress = Some(0.);
        view.color.clear();
        view.position = bytemuck::cast_slice(&vec![[0_f32, 0., 0., 1.]; w as usize * 2]).to_vec();
    }
    let save = |s: &Sample, id| {
        save_chunk(
            std::slice::from_ref(s),
            dir.path(),
            id,
            Compression::None,
            3,
            2,
            false,
        )
    };
    let path = save(&sample, 0).unwrap();
    assert_eq!(
        load_chunk(&path).unwrap()[0].views[1].position,
        sample.views[1].position
    );
    sample.views[1].position[12..16].copy_from_slice(&0.25_f32.to_ne_bytes());
    assert!(save(&sample, 1).is_err());
    let bytes = fs::read(&path).unwrap();
    let original = SafeTensors::deserialize(&bytes).unwrap();
    let mut items = original.tensors();
    let (_, view) = items
        .iter_mut()
        .find(|(name, _)| name == "native_0_1_position")
        .unwrap();
    *view = TensorView::new(Dtype::F32, vec![2, 4, 4], &sample.views[1].position).unwrap();
    fs::write(&path, serialize(items, None).unwrap()).unwrap();
    assert!(load_chunk(&path).is_err());
}

#[test]
fn sparse_exports_keep_wide_ids_and_reject_overlapping_rooms() {
    use bevy_zeroverse::sample::OvoxelSample;
    let mut sample = stereo();
    let mut labels = vec!["unlabeled".to_owned(); 401];
    labels[400] = "high_id".to_owned();
    sample.ovoxel = Some(OvoxelSample {
        coords: vec![[300, 0, 0], [0, 0, 0]],
        dual_vertices: vec![[1; 3], [2; 3]],
        intersected: vec![1, 2],
        base_color: vec![[3; 4], [4; 4]],
        semantics: vec![400, 0],
        semantic_labels: labels,
        resolution: 512,
        aabb: [[0.; 3], [1.; 3]],
    });
    let dir = tempdir().unwrap();
    let path = save_chunk(
        &[sample.clone(), stereo(), sample.clone()],
        dir.path(),
        0,
        Compression::None,
        3,
        2,
        true,
    )
    .unwrap();
    let folder = save_sample_to_fs(&sample, dir.path(), 0, 3, 2, true).unwrap();
    let batch = load_chunk(&path).unwrap();
    assert!(batch[1].ovoxel.is_none());
    let folder = load_sample_dir(folder).unwrap();
    for item in [&batch[0], &batch[2], &folder] {
        let voxels = item.ovoxel.as_ref().unwrap();
        assert_eq!(voxels.coords, [[0, 0, 0], [300, 0, 0]]);
        assert_eq!(voxels.semantics, [0, 400]);
        assert_eq!(voxels.semantic_labels[400], "high_id");
        assert_eq!(voxels.intersected, [2, 1]);
        assert_eq!(voxels.dual_vertices, [[2; 3], [1; 3]]);
        assert_eq!(voxels.base_color, [[4; 4], [3; 4]]);
    }
    let bytes = fs::read(&path).unwrap();
    let original = SafeTensors::deserialize(&bytes).unwrap();
    for field in ["ovoxel_offsets", "ovoxel_semantic_label_offsets"] {
        let mut items = original.tensors();
        let (_, ranges) = items.iter_mut().find(|(k, _)| k == field).unwrap();
        let mut bad = ranges.data().to_vec();
        bad[32..40].fill(0);
        *ranges = TensorView::new(Dtype::I64, vec![3, 2], &bad).unwrap();
        fs::write(&path, serialize(items, None).unwrap()).unwrap();
        assert!(load_chunk(&path).is_err());
    }
}

/// Cross both language boundaries, including a non-square camera and the
/// second room of a packed archive. The Python fixtures require no GPU.
#[test]
#[ignore = "requires the Python dataloader dependencies and bevy_zeroverse_ffi"]
fn python_archive_interop() {
    let dir = tempdir().unwrap();
    let python = |mode: &str| {
        let status = std::process::Command::new(
            std::env::var_os("PYTHON").unwrap_or_else(|| "python".into()),
        )
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../ffi/python/check_archive_interop.py"
        ))
        .arg(mode)
        .arg(dir.path())
        .status()
        .unwrap();
        assert!(status.success(), "Python {mode} failed ({status})");
    };
    python("write");
    for kind in ["dense", "mixed"] {
        let root = dir.path().join(kind);
        let output = root.join("rust");
        for index in 0..2 {
            let room = load_sample_dir(root.join(format!("folders/{index:06}"))).unwrap();
            assert_eq!((room.views.len(), room.view_dim), (4, 2));
            save_sample_to_fs_with_codec(&room, &output, index, 7, 5, true, ColorCodec::Raw)
                .unwrap();
        }
        for (i, (name, codec, compression)) in [
            ("raw", ColorCodec::Raw, Compression::None),
            ("jpg", ColorCodec::Jpeg, Compression::None),
            ("lz4", ColorCodec::Raw, Compression::Lz4 { level: 0 }),
            ("zst", ColorCodec::Raw, Compression::Zstd { level: 1 }),
        ]
        .into_iter()
        .enumerate()
        {
            let path = root
                .join(name)
                .join(format!("000000.{}", compression.extension()));
            let rooms = load_chunk(path).unwrap();
            assert_eq!(rooms.len(), 2);
            assert_eq!(rooms[1].ovoxel.as_ref().unwrap().coords.len(), 3);
            save_chunk_with_codec(&rooms, &output, i, compression, 7, 5, true, codec).unwrap();
        }
    }
    python("check");
}
