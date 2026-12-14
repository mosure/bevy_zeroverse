//! Built beverage equipment fields; omit controls that a construction does not use.
use super::*;
use crate::scene::procedural_indoor::objects::{
    hospitality::{coffee, kettle},
    public::{cooler, dispenser, espresso, fountain, washbasin},
};

pub(super) fn record(
    o: &IndoorObject,
    version: u32,
    categories: &mut Categories,
    numeric: &mut NumericCollector,
) -> io::Result<()> {
    if o.kind == ObjectKind::HandwashBasin {
        let p = washbasin::Washbasin::for_object(o);
        category(categories, "handwash_basin_form", format!("{:?}", p.form));
        category(
            categories,
            "handwash_tap_control",
            format!("{:?}", p.control),
        );
        category(categories, "handwash_soap_pump", p.soap_x_m.is_some());
        numeric.push("handwash_taps", p.taps as f64)?;
        numeric.push(
            "handwash_rim_above_floor_m",
            (p.deck_m + washbasin::mount_height_m(o.seed)).into(),
        )?;
    } else if o.kind == ObjectKind::DrinkingFountain {
        let p = fountain::Fountain::for_object(o);
        category(
            categories,
            "drinking_fountain_form",
            format!("{:?}", p.form),
        );
        category(
            categories,
            "drinking_fountain_bowl",
            format!("{:?}", p.bowl),
        );
        numeric.push(
            "drinking_fountain_rim_above_floor_m",
            (p.deck_m + fountain::mount_height_m(o.seed)).into(),
        )?;
        numeric.push("drinking_fountain_basin_depth_m", p.basin_depth_m.into())?;
    } else if o.kind == ObjectKind::WaterCooler {
        let p = cooler::Cooler::for_object(o);
        category(
            categories,
            "water_cooler_loading",
            format!("{:?}", p.loading),
        );
        category(categories, "water_cooler_finish", format!("{:?}", p.body));
        category(categories, "water_cooler_push_buttons", p.buttons);
        numeric.push("water_cooler_outlets", p.taps as f64)?;
        numeric.push("water_cooler_cup_clearance_m", p.cup_clearance_m.into())?;
        numeric.push("water_cooler_approach_m", cooler::approach_m(o.seed).into())?;
        if let Some(b) = p.bottle {
            numeric.push("water_cooler_bottle_capacity_l", b.capacity_l.into())?;
            numeric.push(
                "water_cooler_water_l",
                (b.capacity_l * b.fill_fraction).into(),
            )?;
        }
    } else if o.kind == ObjectKind::EspressoMachine {
        let p = espresso::Machine::for_object(o);
        numeric.push("espresso_groups", p.groups as f64)?;
        numeric.push("espresso_group_pitch_m", p.group_pitch_m.into())?;
        numeric.push("espresso_cup_clearance_m", p.cup_clearance_m.into())?;
        category(categories, "espresso_manual_paddles", p.manual_paddles);
        category(categories, "espresso_casing", format!("{:?}", p.body));
    } else if o.kind == ObjectKind::CoffeeGrinder {
        let p = espresso::Grinder::for_object(o);
        numeric.push("grinder_fill_fraction", p.fill_fraction.into())?;
        numeric.push("grinder_hopper_radius_m", p.hopper_radius_m.into())?;
    } else if o.kind == ObjectKind::CoffeeMaker {
        let p = coffee::parameters(o);
        category(categories, "brewer_construction", format!("{:?}", p.brewer));
        category(categories, "brewer_finish", format!("{:?}", p.finish));
        category(categories, "brewer_trim", format!("{:?}", p.trim));
        numeric.push("brewer_base_height_m", (p.base_fraction * o.size.y) as f64)?;
        if matches!(
            p.brewer,
            coffee::Brewer::Espresso | coffee::Brewer::Automatic
        ) {
            category(categories, "brewer_control_layout", p.control_layout);
            numeric.push("brewer_control_count", p.controls as f64)?;
            numeric.push("brewer_head_height_m", (p.head_height * o.size.y) as f64)?;
            numeric.push("brewer_front_m", (p.front * o.size.z) as f64)?;
        }
        if p.brewer == coffee::Brewer::Filter {
            category(categories, "brewer_thermal_carafe", p.thermal_carafe);
            category(categories, "brewer_handle_side", p.handle_side);
            numeric.push(
                "brewer_carafe_radius_m",
                (o.size.x * p.carafe_radius).min(o.size.z * 0.30) as f64,
            )?;
            numeric.push(
                "brewer_carafe_height_m",
                (o.size.y * p.carafe_height) as f64,
            )?;
        } else {
            category(categories, "brewer_grille_crosswise", p.grille_crosswise);
            numeric.push("brewer_grille_count", p.grille_count as f64)?;
            numeric.push("brewer_tray_width_m", (o.size.x * p.tray_fraction) as f64)?;
            numeric.push("brewer_tray_depth_m", (o.size.z * p.tray_depth) as f64)?;
        }
    } else if o.kind == ObjectKind::Kettle && version >= kettle::FORMED_KETTLE_VERSION {
        let p = kettle::parameters_at(o, version);
        if let Some(hw) = p.hardware {
            category(categories, "kettle_outlet", format!("{:?}", hw.outlet));
            category(categories, "kettle_lid_grip", format!("{:?}", hw.lid_grip));
            numeric.push("kettle_lid_rise_m", f64::from(hw.lid_rise_m))?;
            numeric.push("kettle_wall_m", f64::from(hw.wall_m))?;
        }
    } else if o.kind == ObjectKind::HotFoodWell {
        let plan =
            crate::scene::procedural_indoor::objects::public::hot_food::HotFoodWell::for_object(o);
        numeric.push("hot_food_well_count", plan.wells as f64)?;
        numeric.push("hot_food_pan_count", plan.pans.len() as f64)?;
        category(categories, "hot_food_glass_guard", plan.guard.is_some());
        for pan in plan.pans {
            category(
                categories,
                "hot_food_pan_contents",
                format!("{:?}", pan.contents),
            );
            numeric.push("hot_food_pan_depth_m", pan.depth.into())?;
        }
    } else if o.kind == ObjectKind::DrinkDispenser {
        let p = dispenser::parameters_at(o, version);
        category(categories, "dispenser_construction", p.construction);
        category(categories, "dispenser_finish", format!("{:?}", p.finish));
        category(categories, "dispenser_trim", format!("{:?}", p.trim));
        category(categories, "dispenser_grille_crosswise", p.grille_crosswise);
        numeric.push("dispenser_grille_count", p.grille_count as f64)?;
        numeric.push(
            "dispenser_tap_count",
            if p.construction == 3 {
                p.tap_count
            } else {
                p.tanks
            } as f64,
        )?;
        numeric.push("dispenser_tray_width_m", (o.size.x * p.tray_width) as f64)?;
        numeric.push("dispenser_tray_depth_m", (o.size.z * p.tray_depth) as f64)?;
        if p.construction == 3 {
            numeric.push("dispenser_bay_top_m", (o.size.y * p.bay_top) as f64)?;
            numeric.push("dispenser_body_width_m", (o.size.x * p.body_width) as f64)?;
        } else {
            numeric.push("dispenser_tank_count", p.tanks as f64)?;
            if p.construction < 2 {
                for tank in 0..p.tanks {
                    numeric.push(
                        "dispenser_fill_fraction",
                        p.fill_at(o, tank, version) as f64,
                    )?;
                }
            }
        }
    }
    Ok(())
}
