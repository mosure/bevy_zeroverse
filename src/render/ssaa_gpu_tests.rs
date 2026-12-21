use super::*;
use crate::render::sensor::{DepthOfFieldSettings, SensorArtifactSettings};
use crate::{app::BevyZeroverseConfig, io::image_copy::ImageCopier};
use std::time::{Duration, Instant};

// The flat color-chart fixtures have no optical depth attachment.
fn flat_chart_sensor() -> SensorArtifactSettings {
    SensorArtifactSettings {
        probability: 1.,
        depth_of_field: DepthOfFieldSettings {
            probability: 0.,
            ..default()
        },
        ..default()
    }
}

fn test_app() -> App {
    test_app_with(|_| {})
}

fn test_app_with(configure: impl FnOnce(&mut App)) -> App {
    // These synthetic color charts have no room or optical rig to admit.
    // Drive the same resolve and readback plugins independently of dataset
    // scene scheduling. The real-room tests exercise the production gate.
    let mut app = crate::app::viewer_app(
        None,
        Some(BevyZeroverseConfig {
            headless: true,
            editor: false,
            initialize_scene: false,
            image_copiers: true,
            num_cameras: 0,
            gizmos: false,
            ..default()
        }),
    );
    app.init_resource::<crate::sample::SamplerState>();
    configure(&mut app);
    app.finish();
    app.cleanup();
    app
}

fn fixture(
    app: &mut App,
    device: &RenderDevice,
    size: UVec2,
    factor: u32,
    values: &[f32],
    profile: Option<CameraSensorProfile>,
) -> ImageCopier {
    let high = size * factor;
    let mut images = app.world_mut().resource_mut::<Assets<Image>>();
    let mut source = Image::new_target_texture(high.x, high.y, TextureFormat::Rgba32Float, None);
    source.data = Some(bytemuck::cast_slice(values).to_vec());
    source.texture_descriptor.usage |= TextureUsages::COPY_DST;
    let source = images.add(source);
    let mut output = Image::new_target_texture(size.x, size.y, TextureFormat::Rgba32Float, None);
    output.data = None;
    output.copy_on_resize = false;
    output.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let output = images.add(output);
    let dummy = images.add(Image::new_target_texture(
        1,
        1,
        TextureFormat::Rgba8Unorm,
        None,
    ));
    let copier = ImageCopier::for_targets(
        vec![output.clone()],
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        TextureFormat::Rgba32Float,
        device,
    );
    copier.request(1);
    let mut entity = app.world_mut().spawn((
        Camera2d,
        bevy::camera::RenderTarget::Image(dummy.into()),
        SsaaCamera::new(source, output, size, factor),
        copier.clone(),
    ));
    if let Some(profile) = profile {
        entity.insert(profile);
    }
    copier
}

fn wait(app: &mut App, copiers: &[&ImageCopier]) {
    wait_for(app, copiers, 1);
}

fn wait_for(app: &mut App, copiers: &[&ImageCopier], request: u64) {
    let start = Instant::now();
    while copiers.iter().any(|c| !c.ready(request)) {
        app.update();
        for copier in copiers {
            assert!(copier.failure().is_none(), "{:?}", copier.failure());
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "RGB resolve stalled"
        );
    }
}

#[test]
#[ignore = "requires a native adapter; exercises optical depth at an occlusion edge"]
fn defocus_integrates_fine_detail_and_preserves_a_sharp_occluder() {
    for side in [256, 512] {
        check_defocus_chart(side);
    }
}

fn check_defocus_chart(side: u32) {
    use bevy::camera::{Hdr, RenderTarget};
    use bevy::core_pipeline::tonemapping::Tonemapping;

    let shift = (side as usize - 256) / 2;
    let mut app = test_app();
    let size = UVec2::splat(side);
    let focus_at = |distance| {
        SensorArtifactSettings {
            probability: 1.,
            blur: 0.,
            smudge: 0.,
            flare: 0.,
            noise: 0.,
            depth_of_field: DepthOfFieldSettings {
                probability: 1.,
                focus_distance_m: [distance; 2],
                f_number: [1.; 2],
                sensor_short_edge_mm: Some([36.; 2]),
                ..default()
            },
            ..default()
        }
        .profile(42, 0)
        .unwrap()
    };
    let world = app.world_mut();
    let mut images = world.resource_mut::<Assets<Image>>();
    let mut target = |extent| {
        let mut image = Image::new_target_texture(extent, extent, TextureFormat::Rgba32Float, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        images.add(image)
    };
    let source = target(side * 2);
    let output = target(side);
    let copy = ImageCopier::for_targets(
        vec![output.clone()],
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: 1,
        },
        TextureFormat::Rgba32Float,
        world.resource::<RenderDevice>(),
    );
    let camera = world
        .spawn((
            CameraSensorProfile::optical_camera(Some(&focus_at(2.))),
            Projection::Perspective(PerspectiveProjection {
                fov: 45_f32.to_radians(),
                ..default()
            }),
            Hdr,
            Msaa::Off,
            Tonemapping::None,
            RenderTarget::Image(source.clone().into()),
            SsaaCamera::new(source, output, size, 2),
            copy.clone(),
        ))
        .id();
    // The red slab ends at the optical axis. Its front surface is exactly two
    // metres away. A blue slab fills the field of view six metres away.
    for (x, z, width, color) in [
        (-1., -2.01, 2., Color::linear_rgb(1., 0., 0.)),
        (0., -6.01, 16., Color::linear_rgb(0., 0., 1.)),
    ] {
        let mesh = world
            .resource_mut::<Assets<Mesh>>()
            .add(Cuboid::new(width, 10., 0.02));
        let material = world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: color,
                unlit: true,
                ..default()
            });
        world.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(material),
            Transform::from_xyz(x, 0., z),
        ));
    }
    // One-pixel slats and an isolated highlight on the blue background expose
    // repeated edges and separated copies of point lights from a sparse kernel.
    let chart_depth = 5.98;
    let pixel_m = 2. * chart_depth * 22.5_f32.to_radians().tan() / side as f32;
    let mark = world.resource_mut::<Assets<Mesh>>().add(Cuboid::default());
    let ink = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(0., 1., 1.),
            unlit: true,
            ..default()
        });
    let mut stripe = |x: f32, y: f32, height: f32| {
        world.spawn((
            Mesh3d(mark.clone()),
            MeshMaterial3d(ink.clone()),
            Transform::from_xyz((x - 128.) * pixel_m, (128. - y) * pixel_m, -chart_depth)
                .with_scale(Vec3::new(pixel_m, height * pixel_m, 0.002)),
        ));
    };
    for x in (152..222).step_by(3) {
        stripe(x as f32 + 0.5, 130., 22.);
    }
    stripe(195.5, 92.5, 1.);

    // Half a pixel of in-focus foreground covers only the *first* horizontal
    // SSAA subpixel. Picking a single depth would blur away its red coverage.
    let pixel_m = 2. * 2. * 22.5_f32.to_radians().tan() / side as f32;
    let red = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: Color::linear_rgb(1., 0., 0.),
            unlit: true,
            ..default()
        });
    world.spawn((
        Mesh3d(mark),
        MeshMaterial3d(red),
        Transform::from_xyz((178.25 - 128.) * pixel_m, (128. - 64.5) * pixel_m, -2.001)
            .with_scale(Vec3::new(0.5 * pixel_m, 11. * pixel_m, 0.002)),
    ));
    let mut sharp_sliver = 0.;
    let mut sharp = Vec::new();
    let mut request = 0;
    for distance in [None, Some(0.4), Some(2.)] {
        if let Some(s) = distance {
            app.world_mut().entity_mut(camera).insert(focus_at(s));
        }
        let start = Instant::now();
        let (left, right, sliver, green) = loop {
            request += 1;
            copy.request(request);
            wait_for(&mut app, &[&copy], request);
            let packet = copy.take(request).unwrap();
            let rgba: &[f32] = bytemuck::cast_slice(&packet.planes[0]);
            let blue_fraction = |x: usize| {
                let i = 4 * ((side * side / 2) as usize + x + shift);
                rgba[i + 2] / (rgba[i] + rgba[i + 2])
            };
            if blue_fraction(64) < 0.01 && blue_fraction(192) > 0.99 {
                let green: Vec<_> = rgba
                    .as_chunks::<4>()
                    .0
                    .chunks_exact(side as usize)
                    .skip(shift)
                    .take(256)
                    .flat_map(|row| row[shift..shift + 256].iter().map(|c| c[1]))
                    .collect();
                if green[92 * 256 + 195] > 0.005 || distance.is_some() {
                    let i = 4 * ((shift + 64) * side as usize + shift + 178);
                    let sliver = rgba[i] / (rgba[i] + rgba[i + 2]);
                    break (blue_fraction(127), blue_fraction(128), sliver, green);
                }
            }
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "slabs did not draw"
            );
        };
        if distance.is_none() {
            sharp_sliver = sliver;
            assert!(
                (0.30..0.70).contains(&sharp_sliver),
                "foreground coverage {sharp_sliver}"
            );
            sharp.clone_from(&green);
        }
        if distance == Some(2.) {
            assert!(
                (sliver - sharp_sliver).abs() < 1e-5,
                "in-focus SSAA silhouette: {sliver} vs {sharp_sliver}"
            );
        }
        if distance == Some(0.4) {
            assert_aperture_chart(
                &sharp,
                &green,
                side as usize / 64,
                focus_at(0.4).depth_of_field.unwrap(),
            );
            assert!(
                left > 0.05 && right < 0.95,
                "both defocused: {left}, {right}"
            );
        } else {
            assert!(
                left < 0.01 && right > 0.98,
                "sharp foreground: {left}, {right}"
            );
        }
    }
}

/// Independent reference: integrate uniformly over a regular polygon in polar
/// half-planes, binning aperture area into the already resolved sharp pixels.
fn assert_aperture_chart(
    sharp: &[f32],
    blurred: &[f32],
    radius: usize,
    lens: crate::render::sensor::DepthOfFieldProfile,
) {
    let side = 256; // central crop at both image extents
    let diameter = 2 * radius + 1;
    const GRID: i32 = 512;
    let half = std::f64::consts::PI / lens.aperture_blades as f64;
    let mut weights = vec![vec![0_u32; diameter]; diameter];
    let mut total = 0;
    for j in 0..GRID {
        for i in 0..GRID {
            let unit = |v| 2. * (f64::from(v) + 0.5) / f64::from(GRID) - 1.;
            let (x, y) = (unit(i), unit(j));
            let angle = y.atan2(x) - f64::from(lens.aperture_rotation_rad);
            let local = (angle + half).rem_euclid(2. * half) - half;
            if x.hypot(y) * local.cos() <= half.cos() {
                let bin = |v: f64| ((v * radius as f64).round() as i32 + radius as i32) as usize;
                weights[bin(y)][bin(x)] += 1;
                total += 1;
            }
        }
    }
    let contrast = sharp[92 * side + 195] - sharp[92 * side + 183];
    assert!(contrast > 0.1);
    let mut worst = 0_f32;
    let mut point_error = 0.;
    for y in 84..145 {
        for x in 144..230 {
            let mut expected = 0.;
            for (j, row) in weights.iter().enumerate() {
                for (i, &weight) in row.iter().enumerate() {
                    expected += weight as f32 * sharp[(y + j - radius) * side + x + i - radius];
                }
            }
            let error = (blurred[y * side + x] - expected / total as f32).abs() / contrast;
            worst = worst.max(error);
            if y.abs_diff(92) <= radius && x.abs_diff(195) <= radius {
                point_error += error;
            }
        }
    }
    assert!(
        worst < 0.018 && point_error < 0.04,
        "peak error {worst}, highlight L1 error {point_error}"
    );
}

#[test]
#[ignore = "requires native GPU; exact integer-area filter oracle"]
fn gpu_box_matches_cpu_linear_area_average_at_all_factors() {
    let checked = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let observed = checked.clone();
    let mut app = test_app_with(|app| {
        app.sub_app_mut(RenderApp).add_systems(
            Render,
            (move |focus: Res<focus::State>| {
                assert!(!focus.allocated());
                observed.store(true, Ordering::Release);
            })
            .in_set(RenderSystems::Cleanup),
        );
    });
    let device = app.world().resource::<RenderDevice>().clone();
    let mut checks = Vec::new();
    for factor in 2..=4 {
        let size = UVec2::new(3, 5);
        let high = size * factor;
        let mut values = Vec::new();
        for y in 0..high.y {
            for x in 0..high.x {
                values.extend([
                    ((x + y) % 2) as f32,
                    x as f32 / 32.,
                    y as f32 / 32.,
                    ((x * 3 + y) % 8) as f32 / 8.,
                ]);
            }
        }
        let copier = fixture(&mut app, &device, size, factor, &values, None);
        checks.push((factor, size, high, values, copier));
    }
    wait(&mut app, &checks.iter().map(|c| &c.4).collect::<Vec<_>>());
    assert!(checked.load(Ordering::Acquire));
    for (factor, size, high, input, copier) in checks {
        let packet = copier.take(1).unwrap();
        let actual: &[f32] = bytemuck::cast_slice(&packet.planes[0]);
        assert_eq!(actual.len(), (size.x * size.y * 4) as usize);
        for y in 0..size.y {
            for x in 0..size.x {
                for channel in 0..4 {
                    let mut expected = 0.;
                    for dy in 0..factor {
                        for dx in 0..factor {
                            expected += input[(((y * factor + dy) * high.x + x * factor + dx) * 4
                                + channel) as usize];
                        }
                    }
                    expected /= (factor * factor) as f32;
                    let got = actual[((y * size.x + x) * 4 + channel) as usize];
                    assert!(
                        (got - expected).abs() < 1e-6,
                        "factor {factor}, ({x},{y}) channel {channel}: {got} != {expected}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires native GPU; sensor optics and signal-dependent noise oracle"]
fn gpu_sensor_preserves_masks_and_obeys_image_formation() {
    let mut app = test_app();
    let device = app.world().resource::<RenderDevice>().clone();
    let size = UVec2::splat(128);
    let mut clean = flat_chart_sensor().profile(99, 2).unwrap();
    clean.blur_axes_px512 = [0., 0.];
    clean.smudge_mix = 0.;
    clean.flare_gain = 0.;
    clean.read_std = 0.;
    clean.shot_std = 0.;
    let mut ghost = clean;
    ghost.flare_gain = 0.25;
    ghost.ghost_scale = 1.;
    ghost.ghost_radius_px512 = 2.;
    let mut smear = clean;
    smear.smudge_mix = 0.7;
    smear.smudge_center_uv = [0.25, 0.5];
    smear.smudge_radii = [0.22, 0.22];
    smear.smudge_direction = [1., 0.];
    smear.scatter_px512 = 6.;
    let mut blur = clean;
    blur.blur_direction = [1., 0.];
    blur.blur_axes_px512 = [5., 3.];
    let mut noise = clean;
    noise.read_std = 0.003;
    noise.shot_std = 0.028;
    let mut chart = Vec::new();
    let mut flat = Vec::new();
    for y in 0..size.y {
        for x in 0..size.x {
            let value = if (94..=106).contains(&x) && (57..=70).contains(&y) {
                1.
            } else {
                0.10 + ((x + y) % 2) as f32 * 0.08
            };
            let a = if x < 4 {
                0.
            } else if x == 4 {
                0.25
            } else {
                1.
            };
            chart.extend([value * a, value * a, value * a, a]);
            let v = if x < 64 { 0.1 } else { 0.55 };
            flat.extend([v * a, v * a, v * a, a]);
        }
    }
    let cases = [
        (&chart, ghost),
        (&chart, smear),
        (&chart, blur),
        (&flat, noise),
        (&flat, noise),
    ];
    let copiers: Vec<_> = cases
        .iter()
        .map(|(data, profile)| fixture(&mut app, &device, size, 1, data, Some(*profile)))
        .collect();
    wait(&mut app, &copiers.iter().collect::<Vec<_>>());
    let outputs: Vec<Vec<f32>> = copiers
        .iter()
        .map(|c| bytemuck::cast_slice::<u8, f32>(&c.take(1).unwrap().planes[0]).to_vec())
        .collect();
    for ((input, _), out) in cases.iter().zip(&outputs) {
        for (a, b) in input.as_chunks::<4>().0.iter().zip(out.as_chunks::<4>().0) {
            assert_eq!(a[3], b[3]);
            if a[3] == 0. {
                assert_eq!(a, b);
            }
        }
    }
    let index = |x, y| ((y * 128 + x) * 4) as usize;
    let delta = |case: usize, x, y| outputs[case][index(x, y)] - chart[index(x, y)];
    assert!(delta(0, 27, 64) > 0.1 && delta(0, 64, 82).abs() < 1e-6);
    assert!(delta(1, 32, 64).abs() > 0.01 && delta(1, 79, 64).abs() < 1e-6);
    assert!(delta(2, 78, 64).abs() > 0.01);
    assert_eq!(outputs[3], outputs[4]);
    for (range, signal) in [(8..64, 0.1_f32), (65..126, 0.55_f32)] {
        let errors: Vec<_> = (0..128)
            .flat_map(|y| range.clone().map(move |x| index(x, y)))
            .map(|i| outputs[3][i] - signal)
            .collect();
        let mean = errors.iter().sum::<f32>() / errors.len() as f32;
        let observed = errors.iter().map(|e| (e - mean).powi(2)).sum::<f32>() / errors.len() as f32;
        let expected = noise.read_std.powi(2) + noise.shot_std.powi(2) * signal;
        assert!(
            mean.abs() < 0.0009 && (observed / expected - 1.).abs() < 0.08,
            "{mean}, {observed}, {expected}"
        );
    }
}

#[test]
#[ignore = "requires native Vulkan: logical sensor eligibility switches on one live view"]
fn alternating_sensor_roles_reuse_one_binding_and_keep_clean_pixels_exact() {
    use std::sync::Mutex;
    let observed = Arc::new(Mutex::new(Vec::new()));
    let record = observed.clone();
    let mut app = test_app_with(|app| {
        app.sub_app_mut(RenderApp).add_systems(
            Render,
            (move |bindings: Res<Bindings>| {
                let mut seen = record.lock().unwrap();
                for b in bindings.0.values() {
                    let observation = (
                        b.group.id(),
                        matches!(b.params, Uniform::Sensor(_)),
                        b.flare_grid.is_some(),
                    );
                    if seen.last() != Some(&observation) {
                        seen.push(observation);
                    }
                }
            })
            .after(prepare)
            .in_set(RenderSystems::PrepareResources),
        );
    });
    // Exercise the shared highlight texture as the same logical camera switches
    // from clean to augmented and back to clean on a non-square target.
    let size = UVec2::new(279, 257);
    let chart = [0.25, 0.50, 0.75, 1.].repeat((size.x * size.y * 4) as usize);
    let expected = [0.25_f32, 0.50, 0.75, 1.].repeat((size.x * size.y) as usize);
    let device = app.world().resource::<RenderDevice>().clone();
    let mut sensor = flat_chart_sensor().profile(99, 2).unwrap();
    sensor.ghost_scale = 1.12;
    assert!(sensor.uniform(2, [0.5; 2], 0.).flare_grid(size).is_some());
    let copier = fixture(&mut app, &device, size, 2, &chart, Some(sensor));
    let camera = app
        .world_mut()
        .query_filtered::<Entity, With<SsaaCamera>>()
        .single(app.world())
        .unwrap();
    app.world_mut()
        .entity_mut(camera)
        .insert(crate::camera::CaptureCameraIndex(0));
    let mut state = app
        .world_mut()
        .resource_mut::<crate::sample::SamplerState>();
    state.rgb_artifact_eligible_cameras_by_timestep = Some(vec![vec![], vec![0], vec![]]);
    for (step, eligible) in [false, true, false].into_iter().enumerate() {
        app.world_mut()
            .resource_mut::<crate::sample::SamplerState>()
            .step = step as u32;
        let request = step as u64 + 1;
        copier.request(request);
        wait_for(&mut app, &[&copier], request);
        let pixels = copier.take(request).unwrap();
        assert_eq!(
            pixels.planes[0] != bytemuck::cast_slice::<_, u8>(&expected),
            eligible
        );
    }
    let seen = observed.lock().unwrap();
    assert_eq!(
        seen.iter().map(|x| (x.1, x.2)).collect::<Vec<_>>(),
        [(false, false), (true, true), (false, false)]
    );
    assert!(seen.iter().all(|x| x.0 == seen[0].0));
}

#[test]
#[ignore = "requires a native adapter to compare both RGB sensor paths"]
fn cached_flares_reuse_scratch_without_cross_camera_or_fisheye_contamination() {
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    let direct = Arc::new(AtomicBool::new(false));
    let observed = Arc::new(AtomicUsize::new(0));
    let mut app = test_app_with(|app| {
        let direct = direct.clone();
        let observed = observed.clone();
        app.sub_app_mut(RenderApp).add_systems(
            Render,
            (move |mut pipeline: ResMut<Pipeline>| {
                observed.store(
                    pipeline.flare.draws.load(Ordering::Relaxed),
                    Ordering::Relaxed,
                );
                if direct.load(Ordering::Relaxed) {
                    pipeline.flare.release_image();
                }
            })
            .after(prepare)
            .in_set(RenderSystems::PrepareResources),
        );
    });
    let device = app.world().resource::<RenderDevice>().clone();
    let mut copies = Vec::new();
    // With scale < 1 the ghost crosses the image edges. Exercise the
    // negative border cells as well as the test with partial lens coverage.
    let cameras = [
        (UVec2::new(275, 257), 1, 1.12),
        (UVec2::new(257, 321), 2, 1.12),
        (UVec2::new(385, 319), 3, 0.69),
    ];
    for (index, (size, factor, scale)) in cameras.into_iter().enumerate() {
        let high = size * factor;
        let mut values = Vec::new();
        for y in 0..high.y {
            for x in 0..high.x {
                let uv = (UVec2::new(x, y).as_vec2() + 0.5) / high.as_vec2();
                let a = if index != 1 {
                    1.
                } else {
                    ((0.5 - uv.distance(Vec2::splat(0.5))) * 256.).clamp(0., 1.)
                };
                let bright = if (x / 17 + y / 29) % 3 == 0 {
                    1.8
                } else {
                    0.12
                };
                values.extend([bright * a, uv.x * a, uv.y * a, a]);
            }
        }
        let mut profile = SensorArtifactSettings {
            noise: 0.,
            ..flat_chart_sensor()
        }
        .profile(97, index)
        .unwrap();
        profile.ghost_scale = scale;
        profile.flare_gain = 0.85;
        assert!(profile
            .uniform(factor, [0.5; 2], 0.)
            .flare_grid(size)
            .is_some());
        copies.push(fixture(
            &mut app,
            &device,
            size,
            factor,
            &values,
            Some(profile),
        ));
    }
    let refs: Vec<_> = copies.iter().collect();
    let mut request = 1;
    let started = Instant::now();
    let cached = loop {
        let previous = observed.load(Ordering::Relaxed);
        for copy in &copies {
            copy.request(request);
        }
        wait_for(&mut app, &refs, request);
        let packets: Vec<_> = copies
            .iter()
            .map(|c| c.take(request).unwrap().planes)
            .collect();
        app.update();
        if observed.load(Ordering::Relaxed) >= previous + copies.len() {
            break packets;
        }
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "flare pipelines did not execute"
        );
        request += 1;
    };
    direct.store(true, Ordering::Relaxed);
    request += 1;
    for copy in &copies {
        copy.request(request);
    }
    wait_for(&mut app, &refs, request);
    for (index, (copy, expected)) in copies.iter().zip(cached).enumerate() {
        let actual = copy.take(request).unwrap().planes;
        assert!(
            actual == expected,
            "camera {index}: coarse and direct RGB planes differ"
        );
    }
}
