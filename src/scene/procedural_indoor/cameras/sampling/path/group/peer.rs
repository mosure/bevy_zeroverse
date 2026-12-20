//! Pair prequalified endpoints and verify each full peer track against
//! the accepted prefix before extending the camera group.
use super::*;

impl Group<'_> {
    pub(super) fn peer(
        &mut self,
        group: &Prefix,
        slot: usize,
        match_fov: bool,
        rng: &mut ChaCha8Rng,
    ) -> Option<(IndoorCamera, Track, Vec<VisibilityView>)> {
        let search = Search::new(self.room, self.coverage, slot)?;
        let settings = &self.room.camera_settings;
        let reference = &group.cameras[0];
        let fov = if self.pass == Pass::WidePeers
            || (self.mixed.is_none() && matches!(self.pass, Pass::Wide | Pass::Follow))
        {
            settings.intrinsics.recovery(103.)
        } else if match_fov {
            reference.fov_degrees
        } else {
            settings
                .intrinsics
                .recovery([94., 105., 83.][rng.random_range(0..3)])
        };
        let mut camera = search.camera_at(reference.start, reference.target, fov);
        let rule = self.mixed.map_or_else(
            || EdgeRule::reference(self.policy, None),
            |mixed| {
                EdgeRule::mixed(
                    mixed,
                    self.policy,
                    reference,
                    &camera,
                    mixed.pair_overlap_floor(reference, &camera, self.room.camera_aspect_ratio),
                )
            },
        );
        let starts = self.stations(&search, group, &mut camera, rule, false, rng);
        if starts.is_empty() {
            return None;
        }
        let ends = self.stations(&search, group, &mut camera, rule, true, rng);
        let mut pairs = Vec::new();
        for a in starts {
            for &b in &ends {
                let chord = a.eye.distance(b.eye);
                if chord > search.distance * 0.5
                    && chord <= (search.distance * 1.2).min(settings.path_length_max)
                {
                    pairs.push((a, b, chord));
                }
            }
        }
        let error = |d: f32| (d - search.distance).abs();
        pairs.sort_unstable_by(|a, b| error(a.2).total_cmp(&error(b.2)));
        let limit = self.peer_sweeps + 200;
        for (a, b, chord) in pairs.into_iter().take(128) {
            let mut camera = search.camera_at(a.eye, a.aim, fov);
            camera.end = b.eye;
            let bends: &[Bend] = if chord < search.distance {
                &[Bend::SCurve, Bend::Bow]
            } else {
                &[Bend::Bow]
            };
            for &bend in bends {
                let mut motion = straight(a.eye, b.eye, b.aim, [0.; 2]);
                for control in search.controls(&mut camera, &mut motion, bend, 8) {
                    if self.exhausted() || self.peer_sweeps >= limit {
                        return None;
                    }
                    motion.control = control;
                    camera.motion = Some(motion.clone());
                    self.track_tests += 1;
                    let track = Track::new(&camera);
                    if !accepts_geometry(
                        self.policy,
                        self.mixed,
                        &group.cameras,
                        &group.tracks,
                        Some((&camera, &track)),
                        group.cameras.len() + 1 == self.count,
                    ) {
                        continue;
                    }
                    self.peer_sweeps += 1;
                    if search.prepare_track(&mut camera, rng)
                        && self.coverage.clearance.curve_clear(self.room, &camera)
                        && self.coverage.suitable(&camera, false)
                    {
                        if let Some(views) = qualifying_peer_views(
                            self.coverage,
                            reference,
                            &group.views,
                            &camera,
                            self.room.camera_aspect_ratio,
                            |_, x, y| rule.accepts(self.coverage, x, y),
                        ) {
                            return Some((camera, track, views));
                        }
                    }
                }
            }
        }
        None
    }
}
