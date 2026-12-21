//! A fitted run of interior glazing in wall coordinates. Posts replace the
//! glass, and each cross rail stops on the actual facing edge of the next post.
use super::{
    arch,
    junctions::{Junctions, MIN_PANE},
    Partition, JAMB_CUT, PANE_THICKNESS_M,
};
use crate::scene::procedural_indoor::{
    architecture::{doors::FRAME_WIDTH_M, interior_glazing::InteriorGlazing},
    geometry::stock::{GrainAxis, TimberCuts},
    layout::{stream, IndoorManifest},
    materials::Surface,
    objects::Assembly,
};
use bevy::prelude::*;
use rand::Rng;

mod bead;
use bead::Bead;

pub(in super::super) const INTRODUCED: u32 = 525;
pub(super) const PROFILED: u32 = 534;

pub(crate) enum Profile {
    Arch(arch::ArchCut),
    Bead(Bead),
}

impl Profile {
    pub(crate) fn first_surface(
        &self,
        eye: Vec3,
        ray: Vec3,
        half: Vec3,
        slab: (f32, f32),
    ) -> Option<f32> {
        match *self {
            Self::Arch(cut) => cut.first_surface(eye, ray, slab),
            Self::Bead(section) => section.first_surface(eye, ray, half, slab),
        }
    }
}

/// Fill the construction tolerance between the lining and the wall with a
/// recessed seal. The arch springs at the jamb centre, leaving a wider strip
/// of plaster to close above it. Square heads and overlights span the full cut.
pub(super) fn reveals(w: &Partition, height: f32, mut emit: impl FnMut(Surface, Vec3, Vec3)) {
    let half = FRAME_WIDTH_M * 0.5;
    let gap = JAMB_CUT - half;
    let spring = w.door_height - w.arch_rise;
    let top = if w.arch_rise > 0. {
        spring
    } else {
        w.door_height + half
    };
    for sign in [-1., 1.] {
        let x = w.door_center + sign * w.door_width * 0.5;
        emit(
            Surface::Rubber,
            w.position(x + sign * (half + gap * 0.5), top * 0.5),
            w.size(gap, top, w.thickness * 0.60),
        );
        if w.arch_rise > 0. {
            emit(
                Surface::Paint,
                w.position(x + sign * JAMB_CUT * 0.5, (spring + height) * 0.5),
                w.size(JAMB_CUT, height - spring, w.thickness),
            );
        }
    }
}

#[derive(Clone, Copy)]
enum Member {
    PerimeterRail,
    Post,
    Bearing,
    Profiled(Bead),
    Rail,
    Pane,
}

/// All intervals measure finished edges, including the wider outer jambs.
pub(in super::super) struct Band {
    clear: Rect,
    columns: usize,
    post: f32,
    pub(in super::super) frame: f32,
    cross: Option<Vec2>,
    offset: f32,
    staggered: bool,
    bearings: Vec<Vec2>,
    profiled: bool,
}

impl Band {
    pub(in super::super) fn fit(
        wall: &Partition,
        span: (f32, f32),
        height: f32,
        glazing: Option<&InteriorGlazing>,
        joints: &Junctions,
    ) -> Self {
        let (lo, hi) = span;
        let h = wall.glazing_height(height);
        let frame = glazing
            .map_or(0.035, |g| g.frame_width_m)
            .min((hi - lo) * 0.25)
            .min(h * 0.4);
        let post = frame * glazing.map_or(1., |g| g.joinery.mullion_fraction);
        let clear = Rect::new(
            lo + frame,
            wall.sill + frame * 0.5,
            hi - frame,
            wall.sill + h - frame * 0.5,
        );
        let columns = ((hi - lo) / wall.mullion_pitch).ceil().max(1.) as usize;
        let cross = wall.transom_fraction.and_then(|t| {
            let y = wall.sill + h * t;
            let half = frame * 0.385;
            (y - half > clear.min.y + 0.04 && y + half < clear.max.y - 0.04)
                .then_some(Vec2::new(y - half, y + half))
        });
        // Some installations are regular. Others alternate wide and narrow
        // panes, or gradually widen towards one end. Preserve usable glass
        // even when two adjacent mullions move towards one another.
        let (mut offset, mut staggered) = (0., false);
        if let Some(g) = glazing.filter(|_| columns > 1) {
            let mut rng = stream(
                g.joinery.identity,
                u64::from_le_bytes(*b"SideLite") ^ u64::from(wall.mullion_pitch.to_bits()),
            );
            if rng.random_bool(0.71) {
                let pitch = (clear.width() + post) / columns as f32;
                let limit = ((pitch - post - 0.17) * 0.5).max(0.);
                let shift = (g.joinery.column_spread * pitch * 0.42).min(limit);
                offset = if rng.random_bool(0.5) { shift } else { -shift };
                staggered = rng.random_bool(0.5);
            }
        }
        Self {
            clear,
            columns,
            post,
            frame,
            cross,
            offset,
            staggered,
            profiled: joints.version >= PROFILED,
            bearings: joints.bearings(Vec2::new(lo, hi), frame),
        }
    }

    fn post(&self, i: usize) -> Vec2 {
        if i == 0 {
            return Vec2::new(self.clear.min.x - self.frame, self.clear.min.x);
        }
        if i == self.columns {
            return Vec2::new(self.clear.max.x, self.clear.max.x + self.frame);
        }
        let t = i as f32 / self.columns as f32;
        let delta = if self.staggered {
            if i.is_multiple_of(2) {
                -1.
            } else {
                1.
            }
        } else {
            4. * t * (1. - t)
        };
        let x = self.clear.min.x + (self.clear.width() + self.post) * t + self.offset * delta;
        Vec2::new(x - self.post, x)
    }

    /// Insert each bearing into the existing run. Replace a nearby
    /// mullion rather than cutting a sliver of glass beside the post.
    /// Return jambs at either end join the post if they are that close.
    fn posts(&self, mut emit: impl FnMut(Member, Vec2)) {
        let mut i = 0;
        for &seat in &self.bearings {
            let mut bearing = seat;
            while i <= self.columns {
                let post = self.post(i);
                if post.y + MIN_PANE <= seat.x {
                    emit(Member::Post, post);
                } else if post.x >= seat.y + MIN_PANE {
                    break;
                } else if i == 0 || i == self.columns {
                    bearing.x = bearing.x.min(post.x);
                    bearing.y = bearing.y.max(post.y);
                }
                i += 1;
            }
            emit(Member::Bearing, bearing);
        }
        while i <= self.columns {
            emit(Member::Post, self.post(i));
            i += 1;
        }
    }

    fn parts(&self, mut emit: impl FnMut(Member, Rect)) {
        let (l, b, r, t) = (
            self.clear.min.x,
            self.clear.min.y,
            self.clear.max.x,
            self.clear.max.y,
        );
        for y in [b - self.frame, t] {
            emit(
                Member::PerimeterRail,
                Rect::new(l - self.frame, y, r + self.frame, y + self.frame),
            );
        }
        let mut previous = None;
        self.posts(|kind, post| {
            emit(kind, Rect::new(post.x, b, post.y, t));
            if let Some(start) = previous {
                if let Some(c) = self.cross {
                    emit(Member::Rail, Rect::new(start, c.x, post.x, c.y));
                    emit(Member::Pane, Rect::new(start, b, post.x, c.x));
                    emit(Member::Pane, Rect::new(start, c.y, post.x, t));
                } else {
                    emit(Member::Pane, Rect::new(start, b, post.x, t));
                }
            }
            previous = Some(post.y);
        });
    }

    pub(in super::super) fn supports(&self, plate: Rect) -> bool {
        let mut supported = false;
        self.parts(|member, r| {
            if matches!(member, Member::Pane) && r.contains(plate.min) && r.contains(plate.max) {
                supported = true;
            }
        });
        supported
    }

    /// The glass, structural extrusions and optional face beads have different
    /// depths. The first-surface index uses the same solids as the visible mesh.
    fn installed(
        &self,
        wall: &Partition,
        glazing: Option<&InteriorGlazing>,
        mut emit: impl FnMut(Member, Vec3, Vec3),
    ) {
        let depth = wall.thickness * glazing.map_or(1., |g| g.joinery.mullion_depth_fraction);
        self.parts(|kind, rect| {
            let center = wall.position(rect.center().x, rect.center().y);
            let width = rect.width();
            let height = rect.height();
            if matches!(kind, Member::Pane) {
                emit(kind, center, wall.size(width, height, PANE_THICKNESS_M));
                return;
            }
            let vertical = matches!(kind, Member::Post | Member::Bearing);
            let full = matches!(kind, Member::PerimeterRail | Member::Bearing);
            let gauge = if full { wall.thickness } else { depth };
            let stock = wall.size(width, height, gauge);
            // Thin applied covers stay inside the finished wall on both sides.
            if let Some(g) = glazing.filter(|g| !full && g.joinery.face_bead_fraction > 0.) {
                let cover = g
                    .joinery
                    .face_bead_depth_m
                    .min((wall.thickness - gauge) * 0.5);
                if cover >= 0.001 {
                    let f = g.joinery.face_bead_fraction;
                    if self.profiled {
                        let bar = Bead::fit(wall, vertical, stock, f, cover);
                        emit(Member::Profiled(bar), center, bar.size(stock));
                        return;
                    }
                    // Earlier rigs saw separate, square-edged cover strips.
                    emit(kind, center, stock);
                    let size = if vertical {
                        wall.size(width * f, height, cover)
                    } else {
                        wall.size(width, height * f, cover)
                    };
                    let offset = wall.size(0., 0., (gauge + cover) * 0.5);
                    emit(kind, center - offset, size);
                    emit(kind, center + offset, size);
                    return;
                }
            }
            emit(kind, center, stock);
        });
    }

    pub(super) fn build(
        &self,
        wall: &Partition,
        a: &mut Assembly,
        glazing: Option<&InteriorGlazing>,
        frame_label: &str,
    ) {
        let film = glazing.and_then(|g| g.divider_film);
        let pane_label = film.map(|f| f.label());
        let frame = glazing.map_or(Surface::Metal, |g| g.frame);
        let mut cuts = frame.is_cut_timber().then(|| {
            let id = (u64::from(wall.coordinate.to_bits()) << 32)
                | u64::from(self.clear.min.x.to_bits());
            TimberCuts::new(id, u64::from_le_bytes(*b"BayFrame"))
        });
        self.installed(wall, glazing, |kind, center, size| {
            if matches!(kind, Member::Pane) {
                let pane = a.part(
                    Surface::GlassInterior,
                    pane_label.as_deref().unwrap_or("window"),
                );
                let base = pane.positions.len();
                wall.framed_glass(pane, center, size, self.profiled);
                if let Some(film) = film {
                    // Register to finished floor height on both faces. The
                    // pattern continues through posts and across transoms.
                    for i in base..pane.positions.len() {
                        if pane.normals[i][1].abs() < 0.5 {
                            pane.uvs[i][1] = film.v(pane.positions[i][1]);
                        }
                    }
                }
                return;
            }
            if let Member::Profiled(bar) = kind {
                let origin = cuts.as_mut().map_or(Vec2::ZERO, TimberCuts::origin);
                bar.build(a.part(frame, frame_label), center, size, origin);
                return;
            }
            let vertical = matches!(kind, Member::Post | Member::Bearing);
            let grain = if vertical {
                GrainAxis::Y
            } else if wall.axis == 0 {
                GrainAxis::Z
            } else {
                GrainAxis::X
            };
            if let Some(cuts) = &mut cuts {
                cuts.cuboid(
                    a.part(frame, frame_label),
                    frame,
                    size,
                    0.,
                    Transform::from_translation(center),
                    grain,
                );
            } else {
                a.box_part(frame, frame_label, center, size, 0.);
            }
        });
    }
}

impl Partition {
    /// All four edges of these sheets sit against deeper opaque joinery.
    /// Keep both exposed faces in their calibrated planes and leave the
    /// contacting sides to the opaque member.
    pub(super) fn framed_glass(
        &self,
        geometry: &mut crate::scene::procedural_indoor::geometry::Geometry,
        center: Vec3,
        size: Vec3,
        seated: bool,
    ) {
        geometry.cuboid_faces(size, 0., Transform::from_translation(center), |normal| {
            !seated || normal[self.axis * 2].abs() > 0.5
        });
    }

    /// The current divider optics use the installed frame and glazing.
    /// Movement clearance still uses unbroken wall runs. Keeping the proxy
    /// on older manifests preserves replay of earlier camera searches.
    pub(crate) fn optical_frontage(
        &self,
        scene: &IndoorManifest,
        mut part: impl FnMut(Vec3, Vec3, &'static str, Option<Profile>),
    ) {
        let h = scene.room_size.y;
        let (w, joints) = self.fitted_to_junctions(
            &scene.program.as_ref().unwrap().partitions,
            scene.generator_version,
        );
        let glass = w.glazing_height(h);
        if glass > 0.01 {
            let glazing = InteriorGlazing::for_scene(scene);
            for (center, size) in w.end_seals(h) {
                part(center, size, "wall", None);
            }
            for span in w.panel_spans().into_iter().filter(|(lo, hi)| hi > lo) {
                let band = Band::fit(&w, span, h, glazing, &joints);
                for (lo, hi) in w.plaster(h, band.frame * 0.5) {
                    if hi - lo > 0.002 {
                        part(
                            w.position((span.0 + span.1) * 0.5, (lo + hi) * 0.5),
                            w.size(span.1 - span.0, hi - lo, w.thickness),
                            "wall",
                            None,
                        );
                    }
                }
                band.installed(&w, glazing, |kind, center, size| {
                    let profile = if let Member::Profiled(bar) = kind {
                        Some(Profile::Bead(bar))
                    } else {
                        None
                    };
                    part(center, size, "window", profile);
                });
            }
        } else {
            // Merge the flush end seals with the plaster in the index.
            for (lo, hi) in w.spans_beside_jambs() {
                if hi > lo {
                    part(
                        w.position((lo + hi) * 0.5, h * 0.5),
                        w.size(hi - lo, h, w.thickness),
                        "wall",
                        None,
                    );
                }
            }
        }
        if !w.has_portal() {
            return;
        }
        if let Some(arch) = w.fitted_arch(scene) {
            arch.optical_parts(&w, h, |center, size, cut, label| {
                part(center, size, label, Some(Profile::Arch(cut)))
            });
            return;
        }
        let mut emit = |center, size, label| part(center, size, label, None);
        reveals(&w, h, |_, center, size| emit(center, size, "wall"));
        if w.arch_rise > 0. {
            // Archived segmented trim used the stepped navigation bound.
            for (a, b) in w.portal_obstacles(h) {
                emit((a + b) * 0.5, b - a, "wall");
            }
            return;
        }
        if let Some(light) = w.door_overlight {
            light.optical_parts(&w, h, |a, b, label| emit((a + b) * 0.5, b - a, label));
        } else {
            let (center, size) = w.lintel(h);
            emit(center, size, "wall");
        }
        if w.door.is_none() {
            for (center, size) in w.casing() {
                emit(center, size, "door_frame");
            }
        }
    }

    /// Installed clear panes in wall coordinates. The nominal pitch alone
    /// does not describe the spacing after the jambs and cross rails are fitted.
    pub(crate) fn fitted_panes(&self, scene: &IndoorManifest) -> Vec<Rect> {
        let mut panes = Vec::new();
        if scene.generator_version < INTRODUCED || self.glazing_height(scene.room_size.y) <= 0.01 {
            return panes;
        }
        let Some(program) = &scene.program else {
            return panes;
        };
        let (wall, joints) = self.fitted_to_junctions(&program.partitions, scene.generator_version);
        let glazing = InteriorGlazing::for_scene(scene);
        for span in wall.panel_spans() {
            if span.1 > span.0 {
                Band::fit(&wall, span, scene.room_size.y, glazing, &joints).parts(
                    |member, rect| {
                        if matches!(member, Member::Pane) {
                            panes.push(rect);
                        }
                    },
                );
            }
        }
        panes
    }
}

#[cfg(test)]
mod tests;
