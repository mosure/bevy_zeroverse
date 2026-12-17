use super::*;

#[derive(Default, Debug)]
struct Streets {
    buildings: usize,
    wide: usize,
    towers: usize,
    attached_wings: usize,
    storeys: [usize; 6],
    lots: [usize; 5],
}

impl Streets {
    fn measure(&mut self, room: &IndoorManifest) {
        let district = District::sample(room.seed);
        let limits = SiteLimits::new(room, &district);
        let plan = ExteriorPlan::new(room, &district);
        let repeat = ExteriorPlan::new(room, &district);
        assert_eq!(plan.sites, repeat.sites);
        assert!(plan.sites.len() <= MAX_PARCELS);
        let mut broad = 0;
        for (index, p) in plan.sites.iter().enumerate() {
            assert!(limits.fits(&plan.sites[..index], p.center, p.size.length() * 0.5));
            if p.kind != 0 {
                continue;
            }
            let b = Building::in_scene(room, p);
            self.buildings += 1;
            self.storeys[b.levels] += 1;
            self.attached_wings += usize::from(b.split < 1.);
            self.towers += usize::from(b.pitch * b.levels as f32 > p.size.min_element() * 2.5);
            self.wide += usize::from(p.size.x >= 7.);
            if p.size.x >= 7. {
                broad += 1;
            }
            if active(room) && room.seed < 8 {
                let mut block = Assembly::default();
                buildings::build(&mut block, p, &b, Some(0));
                qualification::check(&block);
                let radius = super::super::super::background::radius(room) * 0.965;
                assert!(block
                    .parts
                    .values()
                    .flat_map(|g| &g.positions)
                    .all(|v| Vec3::from_array(*v).length() < radius));
            }
        }
        self.lots[broad.min(4)] += 1;
    }
}

#[test]
fn courtyard_frontages_allow_broad_buildings_low_neighbors_and_open_horizons() {
    let mut before = Streets::default();
    let mut now = Streets::default();
    for seed in 0..128 {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        now.measure(&room);
        // Same openings and boundary in both arms. Change only how the
        // exterior plots are chosen and the adjacent buildings are fitted.
        room.generator_version = OPEN_EDGE_VERSION - 1;
        before.measure(&room);
    }
    eprintln!("128 courtyards, previous streets {before:?}, fitted streets {now:?}");
    assert!(now.towers * 3 < before.towers && now.towers > 0);
    assert!(now.wide > before.wide + 50 && now.attached_wings > before.attached_wings);
    assert!(now.lots[0] >= 8 && now.lots[2..].iter().sum::<usize>() >= 24);
    assert!(now.storeys[1..].iter().all(|v| *v > 3));
}
