set(TESTS
    utest_FEA_ANCFCable
    utest_FEA_ANCFbeam_3333
    utest_FEA_ANCFbeam_Twist
    utest_FEA_IGABeam
    utest_FEA_beam_iga_jacobian
    utest_FEA_beam_iga_frame
    utest_FEA_ANCFShell_Iso
    utest_FEA_ANCFShell_Ort
    utest_FEA_ANCFShell_OrtGrav
    utest_FEA_EASBrickIso
    utest_FEA_EASBrickIso_Grav
    utest_FEA_EASBrickMooneyR_Grav
    utest_FEA_ANCFConstraints
    utest_FEA_ANCFContact
    utest_FEA_compute_contact_mesh
    utest_FEA_beams_static
	utest_FEA_ANCFbeam_3243_Formulation
	utest_FEA_ANCFbeam_3333_Formulation
	utest_FEA_ANCFshell_3423_Formulation
	utest_FEA_ANCFshell_3443_Formulation
	utest_FEA_ANCFshell_3833_Formulation
	utest_FEA_ANCFhexa_3843_Formulation
    utest_FEA_ANCFhexa_3813_9
    utest_FEA_ANCFhexa_3813_9_DP_defaults
    utest_FEA_node_accumulators
    utest_FEA_implicit_prediction
    utest_FEA_smc_contact_mesh
    utest_FEA_contact_mesh_vertex
    utest_FEA_shellBST
    utest_FEA_smc_contact_energy
    utest_FEA_mesh_mass_properties
    utest_FEA_contact_fixed_nodes
    utest_FEA_loads_fixed_nodes
    utest_FEA_bushing_plastic
    utest_FEA_ANCFshell_3423_jacobian
    utest_FEA_hexa20_patch
    utest_FEA_tetra_poisson_transient
    utest_FEA_tetra_poisson_dielectric
    utest_FEA_corot_rayleigh_damping
    utest_FEA_bar_spring_tangent
    utest_FEA_lumped_mass
    utest_FEA_explicit_lumping
    utest_FEA_rbe3
    utest_FEA_rbe2
    utest_FEA_buckling_column
    utest_FEA_arclength_truss
    utest_FEA_link_node_frame_generic_violation
    utest_FEA_tetra10_patch
    utest_FEA_shell_reissner4_tangent
    utest_FEA_beam_iga_mass
    utest_FEA_beam_consistent_mass
    utest_FEA_quad_lumped_inertia
    utest_FEA_ANCFhexa_3813_9_plastic_step
    utest_FEA_krm_assembly_and_mass_cache
    utest_FEA_stiffness_matrix
    utest_FEA_ffrf
)

if(CH_ENABLE_MODULE_FEA_MULTIPHYSICS)
  set(TESTS ${TESTS}
    utest_FEA_domain_deformation
    utest_FEA_field_data_acceleration
    utest_FEA_thermal_convection
    utest_FEA_multiphysics_elements
    utest_FEA_field_face_elements
    utest_FEA_thermo_deformation
    utest_FEA_plastic_j2
    utest_FEA_plastic_j2_hencky
    utest_FEA_deformation_tangent
    utest_FEA_geometric_stiffness
    utest_FEA_hyperelastic_mooney_rivlin
    utest_FEA_contact_triangle_barycentric
    utest_FEA_deterministic_iteration
    utest_FEA_hexa8_mean_dilatation
    utest_FEA_smc_cylinder_mesh
    utest_FEA_moving_heat_source
    utest_FEA_parallel_reproducible
    utest_FEA_thermo_plastic_j2
    utest_FEA_creep_signorini
  )
endif()

if(CH_ENABLE_MODULE_PARDISO_MKL)
  set(TESTS ${TESTS}
    utest_FEA_constraints
  )
endif()

set(LIBS Chrono_core)
if(CH_ENABLE_MODULE_PARDISO_MKL)
    list(APPEND LIBS Chrono_pardisomkl)
endif()

message(STATUS "Add unit test programs for FEA module")
build_utests(YES "${TESTS}" "fea" "${LIBS}")
