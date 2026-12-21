set(TESTS
    utest_CH_archive
    utest_CH_archive_precision
    utest_CH_ChFunctions
    utest_CH_ChVector
    utest_CH_ChQuaternion
    utest_CH_ChTensors
    utest_CH_ChState
    utest_CH_assembly_acceleration
    utest_CH_assembly_acceleration_coupled
    utest_CH_coords
    utest_CH_linalg
    utest_CH_math
    utest_CH_sparsematrix
    utest_CH_ISO2631
    utest_CH_default_vismat
    utest_CH_default_vismat_firstaccess
    utest_CH_output_directory
    utest_CH_timestepper_explicit
    utest_CH_timestepper_implicit
    utest_CH_openmp
    utest_CH_integrable_implicit
    utest_CH_direct_solver_empty
    utest_CH_newmark_default_beta
    utest_CH_implicit_solver_failure
    utest_CH_modal_damped_scaling
    utest_CH_leapfrog
    utest_CH_profiler_multithread
    utest_CH_descriptor_constraints_project
    utest_CH_krmblock_paste
    utest_CH_vi_solver_stagnation
)

# The eigensolver, solver analyze and timestepper predictor tests build their models with FEA beams and cables
if(CH_ENABLE_MODULE_FEA)
    list(APPEND TESTS utest_CH_eigensolver utest_CH_solver_analyze utest_CH_timestepper_predictor)
endif()

set(LIBS Chrono_core)

message(STATUS "Add unit test programs for CORE module")
build_utests(YES "${TESTS}" "core" "${LIBS}")
