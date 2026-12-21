//! Sweeps on one joint share a contact policy. Traverse the static room once
//! for a small, contiguous group, then test each surviving triangle against
//! the original swept volumes. A group enclosure never decides a collision.
use super::*;

#[derive(Clone, Copy, Default)]
pub(super) struct Contacts<'a> {
    pub owner: Option<usize>,
    pub ids: &'a [usize],
    pub attachment: Option<&'a str>,
    pub floor: Option<f32>,
    pub support: Option<RestingContact>,
    pub carried: &'a [usize],
}

impl Contacts<'_> {
    fn exempts(self, part: &CollisionPart, face: &triangles::Face) -> bool {
        let Self {
            owner,
            ids,
            attachment,
            floor,
            support,
            carried,
        } = self;
        (!part.exercise_guard && part.owner.is_some_and(|o| carried.contains(&o)))
            || support.is_some_and(|contact| {
                // Slats have exposed edges under an object. A horizontal
                // slide can touch their bevels without crossing them.
                // Tray lips, posts and the tabletop still obstruct it.
                part.owner == Some(contact.support)
                    && face.p.iter().all(|p| {
                        (p.y - contact.height).abs() < 0.0002
                            || (contact.slides_on_lower_plane && p.y <= contact.height)
                    })
            })
            || (part.owner == owner && part.joint.is_some_and(|j| ids.contains(&j)))
            || (floor.is_some_and(|height| {
                part.floor && face.p.iter().all(|p| (p.y - height).abs() < 0.002)
            }))
            || (owner == part.owner
                && part.joint.is_none()
                && attachment.is_some()
                && part.attachment.as_deref() == attachment)
    }
}

// Retain grazing triangles for the inverse transform in the narrow phase.
fn padded((low, high): Bounds) -> Bounds {
    (low - 0.0001, high + 0.0001)
}

impl Tree {
    fn any_candidate(
        &mut self,
        world_bounds: Bounds,
        contact: Contacts,
        mut intersects: impl FnMut(Bounds, Bounds, [Vec3; 3]) -> bool,
    ) -> bool {
        // Test both siblings against the same packed query before pushing.
        // The padded triangle query is deliberately separate from this strict
        // node test so that grazing contacts keep their original semantics.
        let lo = Vec3A::from(world_bounds.0);
        let hi = Vec3A::from(world_bounds.1);
        let overlaps_query = |node: &Node| (lo.cmplt(node.hi) & hi.cmpgt(node.lo)).all();
        if !self.nodes.first().is_some_and(overlaps_query) {
            return false;
        }
        let triangle_query = padded(world_bounds);
        // Median-split BVH depth is bounded by the number of bits in usize.
        // Keep the traversal stack local: fallback searches visit this hot path
        // thousands of times and must not allocate once per swept block.
        let mut stack = [0usize; usize::BITS as usize];
        let mut pending = 1;
        while pending > 0 {
            pending -= 1;
            let id = stack[pending];
            if let Some(children) = self.children(id) {
                for child in children {
                    if overlaps_query(&self.nodes[child]) {
                        stack[pending] = child;
                        pending += 1;
                    }
                }
                continue;
            }

            let leaf = &self.nodes[id];
            for (face, bounds) in self
                .triangles
                .candidates(leaf.range.clone(), triangle_query)
            {
                if !contact.exempts(&self.parts[face.part as usize], face)
                    && intersects((leaf.lo.into(), leaf.hi.into()), bounds, face.p)
                {
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn hits_context(
        &mut self,
        sweep: Sweep,
        world_bounds: Bounds,
        contact: Contacts,
    ) -> bool {
        let local = sweep.frame.compute_affine().inverse();
        self.any_candidate(world_bounds, contact, |_, _, triangle| {
            sweep.intersects(triangle.map(|p| local.transform_point3(p)))
        })
    }

    pub(super) fn hits_group(
        &mut self,
        shapes: &[Sweep],
        bounds: &[Bounds],
        contact: Contacts,
    ) -> bool {
        const BATCH: usize = 16;
        debug_assert_eq!(shapes.len(), bounds.len());
        if shapes.len() < 4 {
            return shapes
                .iter()
                .zip(bounds)
                .any(|(&s, &b)| self.hits_context(s, b, contact));
        }
        shapes
            .chunks(BATCH)
            .zip(bounds.chunks(BATCH))
            .any(|(shapes, bounds)| {
                let region = bounds.iter().copied().fold(EMPTY_BOUNDS, union);
                let mut transforms = [None; BATCH];
                self.any_candidate(region, contact, |leaf, bb, triangle| {
                    // Every ancestor encloses its leaf. Checking the original
                    // strict leaf test plus the padded triangle test reproduces
                    // the independent traversal, even for touching faces.
                    bounds.iter().enumerate().any(|(i, &b)| {
                        if !overlaps(b, leaf) || !overlaps(padded(b), bb) {
                            return false;
                        }
                        let sweep = &shapes[i];
                        let local = transforms[i]
                            .get_or_insert_with(|| sweep.frame.compute_affine().inverse());
                        sweep.intersects(triangle.map(|p| local.transform_point3(p)))
                    })
                })
            })
    }

    #[cfg(test)]
    pub(super) fn hits(
        &mut self,
        sweep: Sweep,
        owner: Option<usize>,
        ids: &[usize],
        attachment: Option<&str>,
        floor: Option<f32>,
    ) -> bool {
        self.hits_context(
            sweep,
            sweep.world(),
            Contacts {
                owner,
                ids,
                attachment,
                floor,
                ..default()
            },
        )
    }
}
