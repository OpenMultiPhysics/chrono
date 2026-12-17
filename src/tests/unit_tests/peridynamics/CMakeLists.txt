set(TESTS
    utest_PERI_nodes_and_bonds
    utest_PERI_bb_cache_and_fracture
    utest_PERI_bb_parallel_fracture
)

set(LIBS
    Chrono_core
    Chrono_peridynamics
)

message(STATUS "Add unit test programs for PERIDYNAMICS module")
build_utests(YES "${TESTS}" "peridynamics" "${LIBS}")
