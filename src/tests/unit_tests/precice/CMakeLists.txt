set(TESTS
    utest_PRECICE_added_mass
)

list(APPEND LIBS Chrono_core)
list(APPEND LIBS Chrono_precice)

if(CH_ENABLE_MODULE_FSI_TDPF)
  list(APPEND TESTS utest_PRECICE_tdpf_gravity)
  list(APPEND LIBS Chrono_fsitdpf)
endif()

message(STATUS "Add unit test programs for PRECICE module")
build_utests(YES "${TESTS}" "precice" "${LIBS}")
