use super::*;
use crate::scene::procedural_indoor::envelope::{guardrail::GuardSection, Mezzanine};

pub(super) fn record(
    m: &Mezzanine,
    report: &mut CoverageReport,
    numeric: &mut NumericCollector,
) -> io::Result<()> {
    for (key, value) in [
        ("mezzanine_slab_thickness_m", m.thickness),
        ("mezzanine_deck_width_m", m.deck.max.x - m.deck.min.x),
        ("mezzanine_deck_depth_m", m.deck.max.y - m.deck.min.y),
        ("mezzanine_guard_height_m", m.rail_height),
        ("mezzanine_support_count", m.columns().len() as f32),
    ] {
        numeric.push(key, value as f64)?;
    }
    category(
        report,
        "mezzanine_stair_axis",
        if m.stair_axis == 0 { "X" } else { "Z" },
    );
    category(
        report,
        "mezzanine_stair_direction",
        if m.ascending_positive() {
            "Positive"
        } else {
            "Negative"
        },
    );
    if let Some(c) = &m.construction {
        numeric.push(
            "mezzanine_landing_support_count",
            if c.landing.is_some()
                && c.stair_structure
                    != crate::scene::procedural_indoor::envelope::mezzanine::StairStructure::Solid
            {
                2.
            } else {
                0.
            },
        )?;
        for (key, value) in [
            ("mezzanine_tread_thickness_m", c.tread_thickness),
            ("mezzanine_nosing_depth_m", c.nosing_depth),
            ("mezzanine_support_width_m", c.support_width),
            ("mezzanine_support_depth_m", c.support_depth),
            ("mezzanine_support_pitch_m", c.support_pitch),
            ("mezzanine_beam_depth_m", c.beam_depth),
            (
                "mezzanine_landing_extra_run_m",
                c.landing.as_ref().map_or(0., |l| l.extra_run),
            ),
        ] {
            numeric.push(key, value as f64)?;
        }
        if let Some(edge) = c.tread_edge {
            category(report, "mezzanine_tread_edge", &format!("{:?}", edge.kind));
            numeric.push(
                "mezzanine_edged_treads",
                (0..m.steps).filter(|&i| edge.on_tread(i, m)).count() as f64,
            )?;
        }
        for (key, value) in [
            (
                "mezzanine_stair_structure",
                format!("{:?}", c.stair_structure),
            ),
            (
                "mezzanine_support_section",
                format!("{:?}", c.support_section),
            ),
            ("mezzanine_frame_material", format!("{:?}", c.frame_surface)),
            ("mezzanine_deck_material", format!("{:?}", c.deck_surface)),
            ("mezzanine_tread_material", format!("{:?}", c.tread_surface)),
            ("mezzanine_landing", c.landing.is_some().to_string()),
        ] {
            category(report, key, &value);
        }
        guard("mezzanine_guard", &c.guard, report, numeric)?;
    }
    Ok(())
}

fn category(report: &mut CoverageReport, key: &str, value: &str) {
    *report
        .categories
        .entry(key.into())
        .or_default()
        .entry(value.into())
        .or_default() += 1;
}

pub(super) fn guard(
    prefix: &str,
    g: &GuardSection,
    report: &mut CoverageReport,
    numeric: &mut NumericCollector,
) -> io::Result<()> {
    for (key, value) in [
        ("post_width_m", g.post_width),
        ("post_pitch_m", g.post_pitch),
        ("bay_jitter", g.bay_jitter),
        ("infill_width_m", g.infill_width),
        ("infill_gap_m", g.infill_gap),
        ("panel_thickness_m", g.panel_thickness),
        ("handrail_width_m", g.handrail_width),
        ("handrail_depth_m", g.handrail_depth),
    ] {
        numeric.push(&format!("{prefix}_{key}"), value as f64)?;
    }
    for (key, value) in [
        ("infill", format!("{:?}", g.infill)),
        ("frame_material", format!("{:?}", g.frame)),
        ("handrail_material", format!("{:?}", g.handrail)),
        ("panel_material", format!("{:?}", g.panel)),
        ("round_posts", g.round_posts.to_string()),
        ("round_handrail", g.round_handrail.to_string()),
    ] {
        category(report, &format!("{prefix}_{key}"), &value);
    }
    if let Some(stock) = g.balusters {
        use crate::scene::procedural_indoor::envelope::guardrail::BalusterProfile;
        let profile = match stock.profile {
            BalusterProfile::Square => "Square",
            BalusterProfile::Round => "Round",
            BalusterProfile::Blade { yaw_radians: 0. } => "FlatBlade",
            BalusterProfile::Blade { .. } => "CantedBlade",
        };
        category(report, &format!("{prefix}_baluster_profile"), profile);
        category(
            report,
            &format!("{prefix}_baluster_layout"),
            if stock.pair_gap_m.is_some() {
                "Paired"
            } else {
                "Single"
            },
        );
        for (key, value) in [
            ("width_m", stock.width_m),
            ("depth_m", stock.depth_m),
            ("yaw_radians", stock.yaw_radians()),
            ("shoe_width_m", stock.shoe_width_m),
            ("shoe_depth_m", stock.shoe_depth_m),
        ] {
            numeric.push(&format!("{prefix}_baluster_{key}"), value.into())?;
        }
        if let Some(gap) = stock.pair_gap_m {
            numeric.push(&format!("{prefix}_baluster_pair_gap_m"), gap.into())?;
        }
    }
    if let Some(mount) = g.panel_mount {
        use crate::scene::procedural_indoor::envelope::guardrail::Retainer;
        let style = match mount.retainer {
            Retainer::EdgeClips {
                height_m,
                lower_fraction,
                upper_fraction,
            } => {
                for (key, value) in [
                    ("clip_height_m", height_m),
                    ("lower_clip_fraction", lower_fraction),
                    ("upper_clip_fraction", upper_fraction),
                ] {
                    numeric.push(&format!("{prefix}_{key}"), value.into())?;
                }
                "EdgeClips"
            }
            Retainer::PostChannel { end_setback_m } => {
                numeric.push(
                    &format!("{prefix}_channel_end_setback_m"),
                    end_setback_m.into(),
                )?;
                "PostChannel"
            }
        };
        category(report, &format!("{prefix}_panel_mount"), style);
        category(
            report,
            &format!("{prefix}_mount_finish"),
            &format!("{:?}", mount.finish),
        );
        for (key, v) in [
            ("panel_edge_clearance_m", mount.edge_clearance_m),
            ("nominal_panel_bite_m", mount.bite_m),
            ("jaw_wall_m", mount.jaw_wall_m),
            ("gasket_m", mount.gasket_m),
        ] {
            numeric.push(&format!("{prefix}_{key}"), v.into())?;
        }
    }
    Ok(())
}
