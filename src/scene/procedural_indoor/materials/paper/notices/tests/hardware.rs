use super::*;

/// At normal incidence, intersect the printed texel centres with each real
/// tack footprint. Test the unfiltered top mip so we can identify handwriting
/// and text strokes independently of the camera response.
fn covered_ink(canvas: &Canvas, note: &Pinup, version: u32) -> bool {
    let texels = (TILE - 2 * GUTTER) as f32;
    let scale = Vec2::splat(texels) / note.size;
    note.pin_discs(version).any(|(pin, radius)| {
        let center = Vec2::splat(TILE as f32 * 0.5) + pin * Vec2::new(1., -1.) * scale;
        let lo = (center - radius * scale).floor().as_ivec2();
        let hi = (center + radius * scale).ceil().as_ivec2();
        (lo.y..hi.y).any(|y| {
            (lo.x..hi.x).any(|x| {
                let delta = (Vec2::new(x as f32, y as f32) + 0.5 - center) / scale;
                let i = (y * 256 + x) as usize * 4;
                delta.length_squared() <= radius * radius
                    && canvas.0[i..i + 3].iter().all(|&v| v < 144)
            })
        })
    })
}

#[test]
fn tack_heads_leave_handwriting_and_schedule_headings_readable() {
    let mut scene =
        IndoorManifest::generate_with_humans(42, IndoorLayout::OpenOffice, 0.65, 0, 0.).unwrap();
    let version = pinups::PIN_STRIP_VERSION;
    let mut hits = [0; 2];
    let mut sheets = 0;
    let mut tasks = 0;
    let mut c = Canvas::new([255; 3]);
    for seed in 0..144 {
        let mut board = audit::fixture(ObjectKind::NoticeBoard, seed);
        board.size = Vec3::new(1.36, 0.93, 0.044);
        let p = equipment::parameters_at(&board, version);
        let notes = pinups::placements_at(&board, &p, version);
        assert_eq!(
            notes.len(),
            pinups::placements_at(&board, &p, version - 1).len()
        );
        for (i, v) in [version - 1, version].into_iter().enumerate() {
            scene.generator_version = v;
            let print = editions(&scene, &board, p.note_count, &notes);
            for (n, item) in notes.iter().zip(print) {
                // A poster's illustration or a coloured rule can extend
                // behind a pin. These other formats start with text.
                if matches!(item.kind, Posting::EventPoster | Posting::Announcement) {
                    continue;
                }
                if i == 1 {
                    sheets += 1;
                    tasks += usize::from(item.task.is_some());
                }
                artwork::draw(
                    &mut c,
                    0,
                    n,
                    item,
                    scene.layout,
                    scene.material_seed(),
                    artwork::Month::for_room(scene.seed),
                );
                if covered_ink(&c, n, v) {
                    hits[i] += 1;
                    assert_eq!(i, 0, "seed={seed} {n:?} {item:?}");
                }
            }
        }
    }
    eprintln!("text sheets={sheets} task cards={tasks} occluded sheets before/after={hits:?}");
    assert!(hits[0] > 10 && sheets > 320 && tasks > 32);
    assert_eq!(hits[1], 0);
}
