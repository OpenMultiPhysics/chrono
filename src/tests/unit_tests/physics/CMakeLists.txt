set(TESTS
    utest_CH_slider_pend
    utest_CH_double_pend
    utest_CH_shafts
    utest_CH_shafts_clutch
    utest_CH_admm_boxed_clutch
    utest_CH_speed_motor_hht_startup
    utest_CH_motor_linear_driveline
    utest_CH_link_mate_orthogonal_hht
    utest_CH_smc_jacobian
    utest_CH_compute_contact
    utest_CH_contact_point_speed
    utest_CH_assembly
    utest_CH_assembly_contact
    utest_CH_composite_inertia
    utest_CH_prismatic_spring
    utest_CH_remove_items
    utest_CH_body_auxref
    utest_CH_added_mass_update
    utest_CH_applied_loads
    utest_CH_item_lifecycle
    utest_CH_checkpoint
    utest_CH_spring_jacobians
    utest_CH_nsc_rolling_friction
    utest_CH_solver_apgd
    utest_CH_solver_vi
    utest_CH_solver_admm
    utest_CH_constraint_tuple
    utest_CH_euler_linearized_damping
    utest_CH_newton_velocity_constraints
    utest_CH_hht_iterative_solver
    utest_CH_newton_stiff_radiation
    utest_CH_gyroscopic_torque
    utest_CH_elastic_gear
    utest_CH_pulley
    utest_CH_link_lock_gear
    utest_CH_link_lock_limit
    utest_CH_link_lock_clearance
    utest_CH_external_dynamics
    utest_CH_hydraulic_actuator
    utest_CH_feeder
    utest_CH_nsc_restitution
    utest_CH_smc_restitution
    utest_CH_smc_stiff_contact
    utest_CH_smc_iterating_integrator
    utest_CH_smc_flores_perko
    utest_CH_bushing_plastic
    utest_CH_link_lock_brake
    utest_CH_modal_mass
    utest_CH_apgd_restart_line_search
    utest_CH_admm_reuse_and_stepadjust
    utest_CH_euler_implicit_jacobian
    utest_CH_hht_modified_newton_divergence
    utest_CH_hht_initial_acceleration_order
    utest_CH_newmark_initial_acceleration
    utest_CH_implicit_step_control
    utest_CH_schur_mass_factor
    utest_CH_link_motors
)

if(CH_ENABLE_MODULE_PARDISO_MKL)
  set(TESTS ${TESTS}
    utest_CH_gears
  )
endif()

set(LIBS Chrono_core)
if(CH_ENABLE_MODULE_PARDISO_MKL)
    list(APPEND LIBS Chrono_pardisomkl)
endif()


message(STATUS "Add unit test programs for PHYSICS module")
build_utests(YES "${TESTS}" "physics" "${LIBS}")
