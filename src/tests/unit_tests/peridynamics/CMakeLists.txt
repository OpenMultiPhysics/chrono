set(TESTS
    utest_PERI_nodes_and_bonds
)

set(LIBS
    Chrono_core
    Chrono_peridynamics
)

message(STATUS "Add unit test programs for PERIDYNAMICS module")
build_utests(YES "${TESTS}" "peridynamics" "${LIBS}")
