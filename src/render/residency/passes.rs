//! In Bevy 0.20 these systems open a compute pass per view before looking
//! up any work. Direct drawing leaves both maps empty. With many point lights
//! the resulting empty passes occupy much of wgpu's retained encoder pool.
//! Keep Bevy's schedule, command ordering and all nonempty work intact.
use bevy::{
    ecs::{
        schedule::{BoxedCondition, ConditionWithAccess, Schedule},
        system::IntoSystem,
    },
    pbr::{allocate_uniforms, unpack_bins, BinUnpackingBindGroups, UniformAllocationBindGroups},
    prelude::*,
};

fn allocate(groups: Res<UniformAllocationBindGroups>) -> bool {
    !groups.is_empty()
}

fn unpack(groups: Res<BinUnpackingBindGroups>) -> bool {
    !groups.is_empty()
}

pub(super) fn guard_empty_passes(schedule: &mut Schedule) {
    // Plugin finish runs after Bevy installs GPU preprocessing and before
    // Core3d initializes systems and their access sets. A CPU renderer or
    // a host with a different schedule can omit either pass entirely.
    let systems = &mut schedule.graph_mut().systems;
    if systems.is_initialized() {
        return;
    }
    let mut guards = Vec::new();
    for (id, system, conditions) in systems.iter() {
        if !conditions.is_empty() {
            continue;
        }
        let guard: BoxedCondition = if system.system_type() == allocate_uniforms.system_type_id() {
            Box::new(IntoSystem::into_system(allocate))
        } else if system.system_type() == unpack_bins.system_type_id() {
            Box::new(IntoSystem::into_system(unpack))
        } else {
            continue;
        };
        guards.push((id, ConditionWithAccess::new(guard)));
    }
    for (id, guard) in guards {
        if let Some(conditions) = systems.get_conditions_mut(id) {
            conditions.push(guard);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_preprocessing_preserves_the_surrounding_schedule() {
        #[derive(Resource, Default)]
        struct Calls(Vec<u8>);
        let mut world = World::new();
        world.init_resource::<Calls>();
        world.init_resource::<UniformAllocationBindGroups>();
        world.init_resource::<BinUnpackingBindGroups>();
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                |mut calls: ResMut<Calls>| calls.0.push(1),
                allocate_uniforms,
                unpack_bins,
                |mut calls: ResMut<Calls>| calls.0.push(2),
            )
                .chain(),
        );
        guard_empty_passes(&mut schedule);
        guard_empty_passes(&mut schedule);
        let guarded: Vec<_> = schedule
            .graph()
            .systems
            .iter()
            .filter(|(_, _, c)| !c.is_empty())
            .map(|(_, s, c)| (s.system_type(), c.len()))
            .collect();
        assert_eq!(guarded.len(), 2);
        assert!(guarded.contains(&(allocate_uniforms.system_type_id(), 1)));
        assert!(guarded.contains(&(unpack_bins.system_type_id(), 1)));
        // No renderer, camera or GPU is present. Invoking either pass would
        // fail system parameter validation.
        schedule.run(&mut world);
        guard_empty_passes(&mut schedule);
        schedule.run(&mut world);
        assert_eq!(world.resource::<Calls>().0, [1, 2, 1, 2]);
    }
}
