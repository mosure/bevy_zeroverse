//! Stable random namespaces for unrelated placement decisions. A rejected
//! proposal consumes only its own stream, never the next fixture's choices.
//! Physical exclusion and deliberately coordinated assemblies still couple
//! accepted placements; seeded replay is a feature, not a training shortcut.
use super::{stream, ChaCha8Rng, IndoorLayout, IndoorManifest, ObjectKind};
use rand::{seq::SliceRandom, Rng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub(super) enum Domain {
    SurfaceDressing = 0x5a56_5350_0000_0001,
    PublicDressing = 0x5a56_5350_0000_0002,
    WallOrder = 0x5a56_5350_0000_0003,
    WallArt = 0x5a56_5350_0000_0004,
    Displays = 0x5a56_5350_0000_0005,
    Whiteboards = 0x5a56_5350_0000_0006,
    Clocks = 0x5a56_5350_0000_0007,
    Electrical = 0x5a56_5350_0000_0008,
    WallEquipment = 0x5a56_5350_0000_0009,
    Pendants = 0x5a56_5350_0000_000a,
    WallGroups = 0x5a56_5350_0000_000b,
    ExitSigns = 0x5a56_5350_0000_000c,
    Alarms = 0x5a56_5350_0000_000d,
    Speakers = 0x5a56_5350_0000_000e,
    Detectors = 0x5a56_5350_0000_000f,
    StringLights = 0x5a56_5350_0000_0010,
    PullStations = 0x5a56_5350_0000_0011,
    PowerStandard = 0x5a56_5350_0000_0012,
    ProjectionScreens = 0x5a56_5350_0000_0013,
    WorktopPower = 0x5a56_5350_0000_0014,
    EntranceFittings = 0x5a56_5350_0000_0015,
}

impl Domain {
    pub(super) fn rng(self, seed: u64) -> ChaCha8Rng {
        stream(seed, self as u64)
    }

    /// Fixed two-word keys: early exits, retry budgets and object IDs cannot
    /// shift a subsequent proposal. The child can draw arbitrarily many words.
    pub(super) fn proposal(self, seed: u64, ordinal: usize) -> ChaCha8Rng {
        let mut keys = stream(seed, self as u64 ^ (1 << 63));
        keys.set_word_pos(ordinal as u128 * 2);
        stream(keys.random(), 0)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WallPass {
    Groups,
    Art,
    Displays,
    Whiteboards,
    Clocks,
    Electrical,
    ExitSigns,
    Alarms,
    Speakers,
    Detectors,
    Strings,
    PullStations,
}

impl WallPass {
    /// The entrance remains a finished wall even without a conventional
    /// interior. Keep the court clear of desks, appliances and display groups.
    fn applies(self, layout: IndoorLayout) -> bool {
        match self {
            Self::ExitSigns | Self::PullStations => true,
            Self::Speakers | Self::Alarms => layout != IndoorLayout::Courtyard,
            _ => !matches!(layout, IndoorLayout::Gymnasium | IndoorLayout::Courtyard),
        }
    }
}

fn wall_order(seed: u64) -> [WallPass; 12] {
    let mut passes = [
        WallPass::Groups,
        WallPass::Art,
        WallPass::Displays,
        WallPass::Whiteboards,
        WallPass::Clocks,
        WallPass::Electrical,
        WallPass::ExitSigns,
        WallPass::Alarms,
        WallPass::Speakers,
        WallPass::Detectors,
        WallPass::Strings,
        WallPass::PullStations,
    ];
    passes.shuffle(&mut Domain::WallOrder.rng(seed));
    passes
}

/// Many thresholds lead to another room in the building. The sign is more
/// common on shared routes, while an alarm point can be on the far side.
/// Choose the two visible fittings independently of their mounting attempts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EntranceFittings {
    sign: bool,
    pull: bool,
}

impl EntranceFittings {
    fn sample(scene: &IndoorManifest) -> Self {
        let Some(door) = &scene.entry_door else {
            return Self::default();
        };
        if scene.generator_version < 521 {
            return Self {
                sign: true,
                pull: true,
            };
        }
        let area = super::super::architecture::fixture_floor_area(scene);
        let scale = ((area.sqrt() - 5.) / 10.).clamp(0., 1.);
        let span = ((door.width - 1.) / 0.9).clamp(0., 1.);
        let traffic = match scene.layout {
            IndoorLayout::Hallway
            | IndoorLayout::StairHall
            | IndoorLayout::ElevatorLanding
            | IndoorLayout::Reception => 1.,
            IndoorLayout::LectureHall | IndoorLayout::Cafeteria => 0.85,
            // A large sports hall can have other exits beyond this entrance.
            IndoorLayout::Gymnasium => 0.47,
            l if l.is_public() || l == IndoorLayout::Library => 0.55,
            _ => 0.,
        };
        // A separate pair of draws preserves the existing stock, mounting
        // order, wall proposals, and independence from the camera and crowd.
        let [sign, pull] = Domain::EntranceFittings
            .rng(scene.seed)
            .random::<[f32; 2]>();
        if let Some(roof) = scene.envelope.as_ref().and_then(|e| e.courtyard) {
            // A sheltered walk back into the building is more likely to be
            // marked than a doorway on a terrace with open sides.
            let shelter =
                (1. - roof.open_area_m2() / (scene.room_size.x * scene.room_size.z)).clamp(0., 1.);
            let enclosed = !roof.open_edges(scene.room_size).contains(&true);
            return Self {
                sign: sign < 0.07 + 0.34 * shelter + 0.10 * span + if enclosed { 0.19 } else { 0. },
                pull: pull < 0.03 + 0.21 * shelter + 0.06 * span + if enclosed { 0.09 } else { 0. },
            };
        }
        Self {
            sign: sign < (0.13 + 0.49 * scale + 0.13 * span + 0.42 * traffic).min(0.97),
            pull: pull < 0.075 + 0.34 * scale + 0.095 * span + 0.31 * traffic,
        }
    }
}

impl IndoorManifest {
    /// Functional furniture, projector/screen pairs, primary-room bounds and
    /// ceiling reservations already exist. Unrelated wall installations get a
    /// seedable priority; none is always a leftover of a different category.
    pub(super) fn furnish_wall_installations(&mut self) {
        let first = self.objects.len();
        let entrance = EntranceFittings::sample(self);
        if self.layout == IndoorLayout::Courtyard && !entrance.sign && !entrance.pull {
            return;
        }
        // Architecture and fixture positions are fixed throughout these passes.
        // Each proposal still checks the current furniture and service instances.
        let structure = self.camera_obstacles();
        let walls = super::wall_runs::installation_walls(self);
        for pass in wall_order(self.seed) {
            if !pass.applies(self.layout) {
                continue;
            }
            match pass {
                WallPass::Groups => self.compose_wall_groups(),
                WallPass::Art => self.wall_decoration_kind(ObjectKind::WallArt),
                WallPass::Displays => self.furnish_displays(),
                WallPass::Whiteboards => self.wall_decoration_kind(ObjectKind::Whiteboard),
                WallPass::Clocks => self.wall_decoration_kind(ObjectKind::Clock),
                WallPass::Electrical => self.wall_hardware(&walls),
                WallPass::ExitSigns if entrance.sign => self.furnish_exit_signs(&structure),
                WallPass::Alarms => {
                    self.furnish_wall_service(ObjectKind::FireAlarm, &walls, &structure)
                }
                WallPass::Speakers => {
                    self.furnish_wall_service(ObjectKind::Speaker, &walls, &structure)
                }
                WallPass::Detectors => self.furnish_detectors(&structure),
                WallPass::Strings => self.furnish_string_lights(&structure),
                WallPass::PullStations if entrance.pull => {
                    self.furnish_pull_station(&walls, &structure)
                }
                WallPass::ExitSigns | WallPass::PullStations => {}
            }
        }
        // Courtyards already fit outdoor commissions to their arcades. Clear-span
        // halls can use the remaining perimeter above the equipment for art.
        if self.layout == IndoorLayout::Courtyard {
            return;
        }
        // Fit broad works to the actual gaps between installed groups,
        // services and furnishings, reusing the existing placement bounds.
        self.furnish_wall_features(&walls, &structure);
        if self.layout == IndoorLayout::Gymnasium {
            self.finish_artwork(0);
        } else {
            self.furnish_partition_art(&structure);
            self.furnish_small_works(&structure);
            self.finish_artwork(first);
        }
    }

    pub(super) fn finish_artwork(&mut self, first: usize) {
        // Group styling and all wall reservations are final. Changing the
        // canvas format consumes no placement draws and adds no room searches.
        use super::super::objects::presentation::artwork;
        if self.generator_version >= 498 {
            for o in &mut self.objects[first..] {
                artwork::weaving::select(o);
            }
        }
        super::super::materials::art::sheets::choose_distinct_works(self);
        if self.generator_version >= artwork::INTRODUCED {
            for o in &mut self.objects[first..] {
                if o.kind == ObjectKind::WallArt {
                    artwork::select_installation(o);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
