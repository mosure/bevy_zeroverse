use super::*;
use crate::scene::procedural_indoor::{
    layout::equipment::services,
    objects::equipment::signals::exit::{self, ExitMount},
};
use bevy::prelude::{Vec2, Vec3Swizzles};

#[test]
fn open_floors_keep_real_entrances_without_importing_classroom_dressing() {
    for layout in [IndoorLayout::Gymnasium, IndoorLayout::Courtyard] {
        let mut counts = [0; 4];
        let mut pa_heights = BTreeSet::new();
        let mut alarms = 0;
        let mut suspended = 0;
        let mut controls = 0;
        for seed in 47_100..47_180 {
            let density = [0., 0.65, 1.][seed as usize % 3];
            let room =
                IndoorManifest::generate_with_humans(seed, layout, density, 0, 0.35).unwrap();
            validation::validate_layout(&room).unwrap_or_else(|e| panic!("{layout:?} {seed} {e}"));
            if seed % 11 == 0 {
                validation::validate_geometry(&room).unwrap();
            }
            let mut fitted = 0;
            let proposal = EntranceFittings::sample(&room);
            let roof = room.envelope.as_ref().and_then(|e| e.courtyard);
            for o in room.objects.iter().filter(|o| !o.neighbor) {
                match o.kind {
                    ObjectKind::ExitSign => {
                        assert!(proposal.sign && fitted & 1 == 0);
                        fitted |= 1;
                    }
                    ObjectKind::FirePullStation => {
                        assert!(proposal.pull && fitted & 2 == 0);
                        fitted |= 2;
                    }
                    ObjectKind::Speaker if !o.solid && o.support.is_none() => {
                        assert_eq!(layout, IndoorLayout::Gymnasium);
                        let above = o.position.y - room.floor_height(o.position.xz());
                        assert!((2.95..=5.35).contains(&above), "{seed} {above}");
                        pa_heights.insert((above * 10.).round() as i32);
                    }
                    ObjectKind::FireAlarm => {
                        assert_eq!(layout, IndoorLayout::Gymnasium);
                        alarms += 1;
                    }
                    ObjectKind::Whiteboard | ObjectKind::WallOutlet => {
                        panic!("indoor wall furniture in {layout:?} at {seed}")
                    }
                    _ => continue,
                }
                assert!(services::mounted_clear(&room, o), "{seed} {:?}", o.kind);
                let Some(roof) = roof else { continue };
                let (lo, hi) = o.bounds();
                assert!(!roof.overlaps(lo.xz(), hi.xz()));
                match o.kind {
                    ObjectKind::ExitSign if exit::mount(o) != ExitMount::Wall => suspended += 1,
                    ObjectKind::FirePullStation => controls += 1,
                    _ => continue,
                }
                // Keep the same room bounds and nominal height. Cutting a
                // skylight into even a corner of the mount must invalidate it.
                if suspended <= 1 || controls <= 1 {
                    let mut cut = room.clone();
                    let hole = cut.envelope.as_mut().unwrap().courtyard.as_mut().unwrap();
                    hole.min = lo.xz().min(hole.min);
                    hole.max = lo.xz().max(hole.max) + Vec2::splat(0.001);
                    assert!(!services::mounted_clear(&cut, o));
                }
            }
            counts[fitted] += 1;
        }
        let signed = counts[1] + counts[3];
        let pulls = counts[2] + counts[3];
        eprintln!("{layout:?} {counts:?} heights {pa_heights:?} alarms {alarms} suspended {suspended} pulls {controls}");
        assert!(signed > 7 && signed < 80 && pulls > 3 && pulls < 80);
        assert!(counts[1] > 0 && counts[3] > 0);
        if layout == IndoorLayout::Gymnasium {
            assert!(pa_heights.len() > 5 && alarms > 24);
        } else {
            assert!(suspended > 0 && controls > 0);
        }
    }
}
