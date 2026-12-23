//! Explicit, versioned CPU/WGSL recipe ABI. Unsupported programs keep their CPU implementation.
use super::super::{program::MaterialRecipe, Surface};

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Recipe {
    pub meta: [u32; 4],
    pub surface: [u32; 4],
    pub metric: [f32; 4],
    pub phase: [f32; 4],
    pub topology: [u32; 4],
    pub cloth0: [f32; 4],
    pub cloth1: [f32; 4],
    pub cloth2: [f32; 4],
    pub tint0: [f32; 4],
    pub tint1: [f32; 4],
    pub dye_runs: [f32; 4],
    pub dye_phase: [f32; 4],
    pub dye_tint: [f32; 4],
    pub leather0: [f32; 4],
    pub leather1: [f32; 4],
    pub carpet: [f32; 4],
    pub carpet_meta: [u32; 4],
    pub carpet0: [f32; 4],
    pub carpet1: [f32; 4],
    pub carpet2: [f32; 4],
    pub floor_meta: [u32; 4],
    pub floor0: [f32; 4],
    pub floor1: [f32; 4],
    pub floor_tint: [f32; 4],
    pub paint_counts: [u32; 4],
    pub paint_frequencies: [u32; 4],
    pub paint0: [f32; 4],
    pub paint1: [f32; 4],
    pub paint2: [f32; 4],
    pub paint_color: [f32; 4],
    pub rug_weights: [f32; 4],
    pub rug0: [f32; 4],
    pub rug1: [f32; 4],
    pub rug2: [f32; 4],
    pub rug3: [f32; 4],
    pub rug_row: [f32; 4],
    pub rug_shape: [f32; 4],
    pub rug_guards: [f32; 4],
    pub wall_weights: [f32; 4],
    pub wall_counts: [u32; 4],
    pub wall0: [f32; 4],
    pub wall1: [f32; 4],
    pub wall_tint: [f32; 4],
    pub manufactured_counts: [u32; 4],
    pub manufactured: [f32; 4],
    pub floor_stock: [u32; 4],
    pub floor_cut: [f32; 4],
    pub carpet_dye: [u32; 4],
    pub carpet_weights: [f32; 4],
    pub carpet_mix: [f32; 4],
    pub carpet_grain0: [u32; 4],
    pub carpet_grain1: [u32; 4],
    pub wood_counts: [u32; 4],
    pub wood_cut: [f32; 4],
    pub wood_center: [f32; 4],
    pub wood_pores: [f32; 4],
    pub wood_finish: [f32; 4],
    pub wood_base: [f32; 4],
    pub wood_stain: [f32; 4],
}

impl Recipe {
    pub(super) fn new(r: &MaterialRecipe, floor: u32) -> Option<Self> {
        let furniture = r.wood.as_ref().and_then(|w| w.figure.map(|f| (w, f)));
        // Match texel_prepared's precedence. Never silently bypass an authored program.
        if !matches!(r.map_size(floor), 256 | 512)
            || r.validate().is_err()
            || r.leaf.is_some()
            || r.cuticle.is_some()
            || r.coating
                .as_ref()
                .is_some_and(|c| c.glaze.is_some() || c.application.is_none())
            || r.carpet.is_none()
                && r.mineral.is_some()
                && (r.surface != Surface::Floor || floor == 2)
            || r.carpet.is_none()
                && r.wood.is_some()
                && furniture.is_none()
                && (r.surface != Surface::Floor || floor == 0)
        {
            return None;
        }
        let cloth = matches!(r.surface, Surface::Fabric | Surface::FabricAlt)
            || r.surface == Surface::Floor && floor == 1;
        let generic = matches!(
            r.surface,
            Surface::Metal | Surface::Chrome | Surface::Plastic | Surface::Rubber | Surface::Paper
        );
        if !cloth
            && r.surface != Surface::Leather
            && !generic
            && r.coating.is_none()
            && furniture.is_none()
        {
            return None;
        }
        let period = r.period_uv();
        let mut p = Self {
            meta: [3, r.map_size(floor), r.seed as u32, (r.seed >> 32) as u32],
            surface: [
                r.surface as u32,
                r.layers.as_ref().map_or(0, |l| u32::from(l.quarter_turn)),
                0,
                0,
            ],
            metric: [period.x, period.y, r.relief_m, r.roughness],
            phase: [r.phase[0], r.phase[1], r.weathering, r.contrast],
            ..bytemuck::Zeroable::zeroed()
        };
        if let Some(m) = &r.manufactured {
            p.manufactured_counts = [m.cells[0], m.cells[1], 1, 0];
            p.manufactured = [m.structure, m.peening, 0., 0.];
        }
        if let Some(c) = &r.coating {
            let a = c.application.as_ref()?;
            let frequency = |spacing| super::super::field::frequency(r.period_m, spacing);
            let spray = frequency(a.spray_spacing_m);
            let roller = frequency(a.roller_spacing_m);
            let brush = frequency(a.brush_spacing_m);
            p.meta[0] = 5;
            p.paint_counts = [
                spray,
                roller,
                (roller as f32 / a.roller_stretch).round().max(1.) as u32,
                frequency(a.orange_peel_m),
            ];
            p.paint_frequencies = [brush, frequency(a.trowel_scale_m), 0, 0];
            p.paint0 = [c.texture_mix, c.knockdown, c.roller, c.trowel];
            p.paint1 = [c.pinholes, c.pigment_variation, c.gloss, a.orange_peel];
            p.paint2 = [
                a.brush * (r.map_size(0) as f32 / brush as f32 * 0.30).min(1.),
                a.lap_variation,
                a.repair_mix,
                r.detail_scale.unwrap_or(1.),
            ];
            p.paint_color[..3].copy_from_slice(&r.color.map(super::super::srgb_to_linear));
            p.paint_color[3] = spray as f32 / r.map_size(0) as f32;
            if let Some(w) = &c.wall {
                p.wall_weights = w.weights;
                p.wall_counts = [
                    w.fiber_cells[0],
                    w.fiber_cells[1],
                    w.bands,
                    w.print_style + 1,
                ];
                p.wall0 = [w.warp, w.pigment, w.relief_m, w.roughness_variation];
                p.wall1 = [w.band_duty, w.burnish, w.rubbed_finish, 0.];
                p.wall_tint[..3].copy_from_slice(&w.secondary_tint);
            }
        } else if let Some(c) = &r.carpet {
            p.meta[0] = 4;
            p.carpet = [c.contrast, c.heather, c.pile, c.line_width];
            p.carpet_meta = [c.pattern, c.repeats[0], c.repeats[1], 0];
            p.carpet0[..3].copy_from_slice(&c.palette[0]);
            p.carpet0[3] = c.edge_variation;
            p.carpet1[..3].copy_from_slice(&c.palette[1]);
            p.carpet2[..3].copy_from_slice(&c.palette[2]);
            if let Some(d) = &c.rug {
                p.carpet_meta[3] = 1;
                p.rug_weights = d.weights;
                p.rug0 = [d.scale[0], d.scale[1], d.warp, d.center];
                p.rug1 = [
                    d.border_width,
                    d.border_strength,
                    d.center_roundness,
                    d.wear,
                ];
                p.rug2 = [d.abrash, d.quiet, d.phase[0], d.phase[1]];
                p.rug3 = [d.direction[0], d.direction[1], d.patchwork, 0.];
                if let Some(w) = &d.weave {
                    p.carpet_meta[3] = 2;
                    p.rug3[3] = w.pile_contrast;
                    p.rug_row = [
                        w.first_center[0],
                        w.first_center[1],
                        w.pitch,
                        f32::from(w.count),
                    ];
                    p.rug_shape = [w.inverse_radii[0], w.inverse_radii[1], w.fill, w.outline];
                    p.rug_guards = [
                        w.guard_offsets[0],
                        w.guard_half_widths[0],
                        w.guard_offsets[1],
                        w.guard_half_widths[1],
                    ];
                }
            }
            if let Some(f) = &r.flooring {
                if let Some(stock) = &f.stock {
                    p.floor_stock = [stock.mottle_cells[0], stock.mottle_cells[1], 1, 0];
                    p.floor_cut[..2].copy_from_slice(&stock.cut_jitter);
                }
                if let Some(tiles) = f.carpet_tiles {
                    p.floor_stock[3] = tiles.direction.gpu_code();
                    p.floor_cut[2] = tiles.registration;
                }
                use super::super::flooring::FloorLayout;
                p.floor_meta = [
                    u32::from(f.tile_definition != 0. || f.piece_roughness != 0.),
                    u32::from(f.layout == FloorLayout::BrokenBond),
                    f.cells[0],
                    f.cells[1],
                ];
                p.floor0 = [f.piece_tone, f.piece_warmth, f.piece_roughness, f.mottling];
                p.floor1 = [
                    f.accent_fraction,
                    f.tile_definition,
                    r.joint_width,
                    r.detail_scale.unwrap_or(1.),
                ];
                p.floor_tint[..3].copy_from_slice(&f.accent_tint);
                // Basket is a timber installation, never a carpet bake.
                if !matches!(f.layout, FloorLayout::Straight | FloorLayout::BrokenBond) {
                    return None;
                }
            }
            if let Some(d) = r.carpet.as_ref().and_then(|c| c.dye.as_ref()) {
                p.carpet_dye = [
                    d.weave.map_or(1, |w| w as u32),
                    d.dye_cells[0],
                    d.dye_cells[1],
                    (d.shear + 1) as u32,
                ];
                p.carpet_weights.copy_from_slice(&d.weights[..4]);
                p.carpet_mix = [d.weights[4], d.weights[5], d.warp, d.brokenness];
                p.carpet_grain0.copy_from_slice(&d.grain_cells[..4]);
                p.carpet_grain1[..2].copy_from_slice(&d.grain_cells[4..]);
            }
        } else if let Some((w, f)) = furniture {
            p.meta[0] = 6;
            let stock = super::super::program::PreparedWood::new(w, r);
            p.wood_counts = [stock.rings, f.vessel_cells[0], f.vessel_cells[1], 0];
            p.wood_cut = [f.crown, f.crown_width, stock.wander, f.latewood_width];
            p.wood_center = [f.center[0], f.center[1], f.knot_center[0], f.knot_center[1]];
            p.wood_pores = [f.vessel_strength, f.ring_porosity, f.knot, f.ray_strength];
            p.wood_finish = [
                w.pore_fill,
                w.ring_contrast,
                w.clearcoat,
                r.detail_scale.unwrap_or(1.),
            ];
            let [base, stain] = stock.pigment;
            p.wood_base[..3].copy_from_slice(&base);
            p.wood_base[3] = w.stain_strength;
            p.wood_stain[..3].copy_from_slice(&stain);
        } else if cloth {
            let mut t = r
                .textile
                .clone()
                .unwrap_or_else(|| super::super::textile::TextileRecipe::sample(r.seed));
            if r.surface == Surface::Floor && t.pile == 0. {
                t.pile = 0.85;
            }
            p.meta[0] = if t.knit { 2 } else { 0 };
            p.surface[2..].copy_from_slice(&t.yarns);
            p.topology = [
                t.repeat,
                t.float_length,
                t.bundle,
                t.advance | (u32::from(t.herringbone) << 16),
            ];
            p.cloth0 = [t.width[0], t.width[1], t.slub, t.crimp];
            p.cloth1 = [t.twist, t.fuzz, t.lustre, t.dye_variation];
            p.cloth2 = [t.pile, 0., 0., 0.];
            if let Some(l) = &r.layers {
                p.cloth2[1..].copy_from_slice(&[
                    l.stripe_strength,
                    l.bands[0] as f32,
                    l.bands[1] as f32,
                ]);
            }
            p.tint0[..3].copy_from_slice(&t.yarn_tint[0]);
            p.tint1[..3].copy_from_slice(&t.yarn_tint[1]);
            if let Some(d) = &t.dye_program {
                p.dye_runs = [d.runs[0] as f32, d.runs[1] as f32, d.duty[0], d.duty[1]];
                p.dye_phase = [d.phase[0], d.phase[1], d.strength[0], d.strength[1]];
                p.dye_tint[..3].copy_from_slice(&d.secondary_tint);
                p.dye_tint[3] = 1.;
            }
        } else if r.surface == Surface::Leather {
            let l = r
                .leather
                .clone()
                .unwrap_or_else(|| super::super::leather::LeatherRecipe::sample(r.seed));
            p.meta[0] = 1;
            p.metric[0] = r.period_m * l.stretch;
            p.surface[2..].copy_from_slice(&l.stretched_cells());
            p.leather0 = [l.roundness, l.pore_depth, l.crease_strength, l.mottling];
            p.leather1 = [l.nap, 0., 0., 0.];
        }
        Some(p)
    }
}
