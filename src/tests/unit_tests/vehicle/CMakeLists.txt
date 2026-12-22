set(TESTS
    utest_VEH_destructors
    utest_VEH_tire_contact
    utest_VEH_tire_dahl_stepsize
    utest_VEH_scm_backend
    utest_VEH_scm
    utest_VEH_scm_gpu_fallback
    utest_VEH_track_contact_hertz
    utest_VEH_transmission_shafts
    utest_VEH_steering
    utest_VEH_solid_axle_json
    utest_VEH_engine_map_json
)

set(UTILS
   ../ut_utils.h)

list(APPEND LIBS Chrono_core)
list(APPEND LIBS Chrono_vehicle)

message(STATUS "Add unit test programs for VEHICLE module")
build_utests(YES "${TESTS}" "vehicle" "${LIBS}" "${UTILS}")

if(CH_ENABLE_MODULE_FEA)
  set(FEA_TESTS
      utest_VEH_ancf8_tire
  )
  build_utests(YES "${FEA_TESTS}" "vehicle" "${LIBS}" "${UTILS}")
endif()

# Tests that use the vehicle models
if(CH_ENABLE_MODULE_VEHICLE_MODELS)
  set(MODEL_TESTS
      utest_VEH_initial_speed
      utest_VEH_mrole_wheel_spin
      utest_VEH_simple_driveline
      utest_VEH_differential_lock
      utest_VEH_m113_powertrain
      utest_VEH_track_brake_shafts
      utest_VEH_8wd_spindle_torque
      utest_VEH_xwd_spindle_torque
  )
  build_utests(YES "${MODEL_TESTS}" "vehicle" "${LIBS};ChronoModels_vehicle" "${UTILS}")
endif()

# Tests that use the vehicle models
if(CH_ENABLE_MODULE_VEHICLE_MODELS)
  set(MODEL_TESTS
      utest_VEH_marder_mesh_vis
  )
  build_utests(YES "${MODEL_TESTS}" "vehicle" "${LIBS};ChronoModels_vehicle" "${UTILS}")
endif()

# Tests that use the vehicle models
if(CH_ENABLE_MODULE_VEHICLE_MODELS)
  set(MODEL_TESTS
      utest_VEH_deformable_tire_force
  )
  build_utests(YES "${MODEL_TESTS}" "vehicle" "${LIBS};ChronoModels_vehicle" "${UTILS}")
endif()

# Tests that use the vehicle models
if(CH_ENABLE_MODULE_VEHICLE_MODELS)
  set(MODEL_TESTS
      utest_VEH_dedion_duro
      utest_VEH_model_defaults
  )
  build_utests(YES "${MODEL_TESTS}" "vehicle" "${LIBS};ChronoModels_vehicle" "${UTILS}")
endif()

# Run the SCM backend tests a second time with every GPU hidden. A library built with GPU support must then
# select the CPU at run time, including when the GPU backend is requested explicitly. SCM_UTEST_EXPECT_NO_GPU=1
# makes the test fail if a GPU is still visible.
add_test(NAME utest_VEH_scm_backend_without_device
    COMMAND utest_VEH_scm_backend
    WORKING_DIRECTORY $<TARGET_FILE_DIR:utest_VEH_scm_backend>)
set_tests_properties(utest_VEH_scm_backend_without_device PROPERTIES
    LABELS "vehicle"
    ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HIP_VISIBLE_DEVICES=-1;SCM_UTEST_EXPECT_NO_GPU=1")

# Run the SCM GPU fallback test a second time with every GPU hidden. A build with the SCM GPU backend
# must then run SCM on the CPU instead of aborting. In a build without that backend this is a plain
# CPU run.
add_test(NAME utest_VEH_scm_gpu_fallback_nodevice
         COMMAND utest_VEH_scm_gpu_fallback
         WORKING_DIRECTORY $<TARGET_FILE_DIR:utest_VEH_scm_gpu_fallback>)
set_tests_properties(utest_VEH_scm_gpu_fallback_nodevice PROPERTIES
                     LABELS "vehicle"
                     ENVIRONMENT "CUDA_VISIBLE_DEVICES=-1;HIP_VISIBLE_DEVICES=-1;SCM_UTEST_EXPECT_NO_GPU=1")
