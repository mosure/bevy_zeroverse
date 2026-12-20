use super::*;

fn map(seed: u8) -> Image {
    let mut image = Image {
        asset_usage: RenderAssetUsages::RENDER_WORLD,
        data: Some(
            (0..(64 * 7 + 32 * 3 + 16) * 4)
                .map(|i| (i as u8).wrapping_mul(71).wrapping_add(seed))
                .collect(),
        ),
        ..default()
    };
    let d = &mut image.texture_descriptor;
    d.format = TextureFormat::Rgba8Unorm;
    d.size.width = 64;
    d.size.height = 7;
    d.mip_level_count = 3;
    d.usage = TextureUsages::COPY_DST | TextureUsages::COPY_SRC | TextureUsages::TEXTURE_BINDING;
    image
}

#[test]
fn only_compatible_single_layer_maps_can_share_an_allocation() {
    let original = map(0);
    let key = Key::new(&original).unwrap();
    let mut changed = original.clone();
    changed.sampler = ImageSampler::linear();
    assert_eq!(Key::new(&changed), Some(key));
    changed.texture_descriptor.format = TextureFormat::Rgba8UnormSrgb;
    assert_ne!(Key::new(&changed), Some(key));
    let mut target = original.clone();
    target.data = None;
    assert_ne!(Key::new(&target).unwrap(), key);
    target.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING;
    assert!(Key::new(&target).is_none());
    for edit in [
        (|image: &mut Image| image.copy_on_resize = true) as fn(&mut Image),
        |image| image.asset_usage = RenderAssetUsages::all(),
        |image| image.texture_view_descriptor = Some(default()),
        |image| image.texture_descriptor.size.depth_or_array_layers = 2,
        |image| image.texture_descriptor.sample_count = 4,
        |image| image.texture_descriptor.usage |= TextureUsages::RENDER_ATTACHMENT,
    ] {
        let mut image = original.clone();
        edit(&mut image);
        assert!(Key::new(&image).is_none());
    }
}

#[test]
fn capacity_respects_each_device_and_batch_limit() {
    let mut limits = wgpu::Limits::default();
    assert_eq!(capacity(256, &limits), MAX_LAYERS);
    assert_eq!(capacity(MAX_BATCH_BYTES + 1, &limits), 0);
    assert_eq!(capacity(MAX_BATCH_BYTES / 4, &limits), 4);
    limits.max_texture_array_layers = 3;
    assert_eq!(capacity(256, &limits), 3);
    limits.max_buffer_size = 511;
    assert_eq!(capacity(256, &limits), 1);
}

#[test]
fn combined_mips_match_separate_uploads_including_every_padding_byte() {
    let maps = [map(1), map(2), map(3)];
    let (regions, stride) = plan(&maps[0]).unwrap();
    let mut actual = vec![179; stride as usize * maps.len()];
    pack_batch(
        actual.as_mut_slice().into(),
        maps.iter().map(|m| m.data.as_deref().unwrap()),
        &regions,
    );
    let separate = maps.each_ref().map(|image| {
        let mut dst = vec![13; stride as usize];
        pack(
            dst.as_mut_slice().into(),
            image.data.as_ref().unwrap(),
            &regions,
        );
        dst
    });
    let mut expected = Vec::new();
    for region in &regions {
        let offset = region.destination as usize;
        let size = region.size.height as usize * region.row_pitch as usize;
        for layer in &separate {
            expected.extend_from_slice(&layer[offset..offset + size]);
        }
    }
    assert_eq!(actual, expected);
}

#[test]
#[ignore = "requires a native GPU"]
fn material_layers_use_distinct_views_and_leave_other_assets_to_bevy() {
    let instance = wgpu::Instance::default();
    let adapter = futures_lite::future::block_on(instance.request_adapter(&default())).unwrap();
    let (device, queue) =
        futures_lite::future::block_on(adapter.request_device(&default())).unwrap();
    let device = RenderDevice::from(device);
    let queue = RenderQueue::new(queue);
    let sampler = device.create_sampler(&default());
    let mut uploads = Uploads {
        device: &device,
        queue: &queue,
        default_sampler: &sampler,
        encoder: None,
    };
    let mut candidates = Candidates::default();
    let mut extracted = ExtractedAssets::<GpuImage>::default();
    let mut assets = RenderAssets::<GpuImage>::default();
    let mut source = Assets::default();
    let handles = std::array::from_fn::<_, 7, _>(|i| {
        let mut image = map(i as u8);
        match i {
            1 => image.sampler = ImageSampler::linear(),
            2 | 3 => image.data = None,
            4 => image.data.as_mut().unwrap().clear(),
            _ => {}
        };
        let handle = source.add(image.clone());
        if i != 5 {
            candidates.0.insert(handle.id());
        }
        if i == 6 {
            extracted.removed.insert(handle.id());
        }
        extracted.extracted.push((handle.id(), image));
        handle
    });
    candidates.upload(&mut extracted, &mut assets, &mut uploads);
    let submission = queue.submit([uploads.encoder.take().unwrap().finish()]);
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(std::time::Duration::from_secs(10)),
        })
        .unwrap();
    assert_eq!(
        extracted
            .extracted
            .iter()
            .map(|pair| pair.0)
            .collect::<Vec<_>>(),
        handles[4..].iter().map(Handle::id).collect::<Vec<_>>()
    );
    let image = |i: usize| assets.get(&handles[i]).unwrap();
    for base in [0, 2] {
        assert_eq!(image(base).texture.id(), image(base + 1).texture.id());
        assert_ne!(
            image(base).texture_view.id(),
            image(base + 1).texture_view.id()
        );
        for layer in 0..2 {
            let gpu = image(base + layer);
            let view = gpu.texture_view_descriptor.as_ref().unwrap();
            assert_eq!(gpu.had_data, base == 0);
            assert_eq!(gpu.texture_descriptor.size.depth_or_array_layers, 2);
            assert_eq!(view.base_array_layer, layer as u32);
            assert_eq!(view.dimension, Some(TextureViewDimension::D2));
            assert_eq!(view.array_layer_count, Some(1));
        }
    }
    assert_ne!(image(0).texture.id(), image(2).texture.id());
    assert_eq!(image(0).sampler.id(), sampler.id());
    assert_ne!(image(0).sampler.id(), image(1).sampler.id());
    // A replacement for one ID cannot seize a layer of the original pair.
    extracted.extracted = (0..2).map(|i| (handles[i].id(), map(99))).collect();
    candidates.upload(&mut extracted, &mut assets, &mut uploads);
    assert_eq!(extracted.extracted.len(), 2);
    assert!(uploads.encoder.is_none());
}
