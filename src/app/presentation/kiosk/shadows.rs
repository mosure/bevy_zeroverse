//! Limit the size of a single shared depth array in dense native presentations.
//! Each active light keeps its own shadow. Dataset cameras and ordinary Studio
//! views keep the resolution selected by the capture profile.
use super::*;
use bevy::light::{CascadeShadowConfig, DirectionalLightShadowMap, SimulationLightSystems};

pub(super) fn install(app: &mut App) {
    app.add_systems(
        PostUpdate,
        fit.before(SimulationLightSystems::UpdateDirectionalLightCascades),
    );
}

// A change in the set of visible spotlights can leave the previous arrays
// in Bevy's texture cache for two more updates. One 2048² Depth32Float
// layer costs 16 MiB. Budget for three live descriptors during a turn.
const ARRAY_BYTES: usize = 384 * 1024 * 1024;

fn side(mut requested: usize, layers: usize) -> usize {
    // Bevy's cascades snap to a power-of-two grid. Keep ordinary rooms
    // at full resolution and halve both axes together in dense rooms.
    let max_side = (ARRAY_BYTES / 4 / layers.max(1)).isqrt();
    while requested > 1 && requested > max_side {
        requested /= 2;
    }
    requested
}

fn fit(
    roots: Query<(), Added<ZeroverseSceneRoot>>,
    config: Res<BevyZeroverseConfig>,
    spots: Query<&SpotLight>,
    suns: Query<(&DirectionalLight, &CascadeShadowConfig)>,
    mut map: ResMut<DirectionalLightShadowMap>,
) {
    if roots.is_empty()
        || config.scene_type != ZeroverseSceneType::ProceduralIndoor
        || !config.indoor_quality.shadows()
    {
        return;
    }
    // Use the installed inventory once at handoff. A change of view,
    // visibility or dimmer must never change the texel scale mid-flight.
    let layers = spots.iter().filter(|s| s.shadow_maps_enabled).count()
        + suns
            .iter()
            .filter(|(s, _)| s.shadow_maps_enabled)
            .map(|(_, c)| c.bounds.len())
            .sum::<usize>();
    // The room generator supplies its requested size at each regeneration.
    let requested = map.size;
    let size = side(requested, layers);
    if size < requested {
        debug!(layers, requested, size, "Fitted kiosk shadow array");
        map.size = size;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_depth_array_fits_the_budget_at_the_largest_supported_power_of_two() {
        for layers in 1..=2048 {
            let px = side(2048, layers);
            let size = 4 * px * px * layers;
            assert!(px.is_power_of_two() && size <= ARRAY_BYTES);
            assert!(px == 2048 || size * 4 > ARRAY_BYTES);
        }
        assert_eq!(side(2048, 24), 2048);
        assert_eq!(side(2048, 41), 1024);
        assert_eq!(side(1024, 4), 1024);
    }

    #[test]
    fn a_dense_kiosk_keeps_its_lamps_and_does_not_resize_on_a_dimmer_or_view_change() {
        let mut app = App::new();
        install(&mut app);
        app.insert_resource(BevyZeroverseConfig {
            scene_type: ZeroverseSceneType::ProceduralIndoor,
            kiosk: true,
            ..default()
        })
        .init_resource::<DirectionalLightShadowMap>();
        let world = app.world_mut();
        let root = world.spawn(ZeroverseSceneRoot).id();
        world.spawn((
            DirectionalLight {
                shadow_maps_enabled: true,
                ..default()
            },
            bevy::light::CascadeShadowConfigBuilder {
                num_cascades: 4,
                ..default()
            }
            .build(),
            ChildOf(root),
        ));
        let spots: Vec<_> = (0..37)
            .map(|_| {
                world
                    .spawn((
                        SpotLight {
                            shadow_maps_enabled: true,
                            ..default()
                        },
                        ChildOf(root),
                    ))
                    .id()
            })
            .collect();
        app.update();
        let size = |app: &App| app.world().resource::<DirectionalLightShadowMap>().size;
        assert_eq!(size(&app), 1024);
        for &id in &spots {
            let mut light = app.world_mut().get_mut::<SpotLight>(id).unwrap();
            assert!(light.shadow_maps_enabled);
            light.intensity *= 0.3;
            app.world_mut().entity_mut(id).insert(Visibility::Hidden);
        }
        app.update();
        assert_eq!(size(&app), 1024);
        let world = app.world_mut();
        world.despawn(root);
        world.insert_resource(DirectionalLightShadowMap { size: 2048 });
        let root = world.spawn(ZeroverseSceneRoot).id();
        for _ in 0..50 {
            world.spawn((
                SpotLight {
                    shadow_maps_enabled: false,
                    ..default()
                },
                ChildOf(root),
            ));
        }
        app.update();
        assert_eq!(size(&app), 2048);
    }
}
