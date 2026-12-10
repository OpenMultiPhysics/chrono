// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2026 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
//
// Tests for ChTimestepperLeapfrog:
// - Initial acceleration a(t_0) is solved at step 0 when a(t_0) != 0, preserving
//   global 2nd-order convergence O(dt^2) and bounded symplectic energy drift.
// - Post-position acceleration is evaluated at T + dt for time-dependent forces F(t),
//   achieving 2nd-order accuracy O(dt^2).
// - Resetting time or integrable and archive/checkpoint round-trips preserve accuracy.
//
// =============================================================================

#include <cmath>
#include <sstream>
#include <string>

#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChLinkTSDA.h"
#include "chrono/physics/ChSystemSMC.h"
#include "chrono/serialization/ChArchiveBinary.h"
#include "chrono/timestepper/ChIntegrable.h"
#include "chrono/timestepper/ChTimestepperExplicit.h"
#include "chrono/utils/ChConstants.h"

#include "gtest/gtest.h"

using namespace chrono;

namespace {

// Harmonic oscillator x'' = -w^2 x with x(0) = x0, v(0) = 0 -> a(0) = -w^2 x0 != 0
class HarmonicOscillator : public ChIntegrableIIorder {
  public:
    HarmonicOscillator(double w, double x0 = 1.0, double v0 = 0.0, double t0 = 0.0) : m_w(w), m_x(x0), m_v(v0), m_T(t0) {}

    virtual unsigned int GetNumCoordsPosLevel() override { return 1; }
    virtual unsigned int GetNumCoordsVelLevel() override { return 1; }

    virtual void StateGather(ChState& x, ChStateDelta& v, double& T) override {
        x(0) = m_x;
        v(0) = m_v;
        T = m_T;
    }

    virtual void StateScatter(const ChState& x, const ChStateDelta& v, const double T, UpdateFlags update_flags) override {
        m_x = x(0);
        m_v = v(0);
        m_T = T;
    }

    virtual bool StateSolveA(ChStateDelta& Dvdt,
                             ChVectorDynamic<>& L,
                             const ChState& x,
                             const ChStateDelta& v,
                             const double T,
                             const double dt,
                             bool force_state_scatter,
                             UpdateFlags update_flags,
                             ChLumpingParms* lumping = nullptr) override {
        if (force_state_scatter)
            StateScatter(x, v, T, update_flags);
        Dvdt(0) = -m_w * m_w * m_x;
        return true;
    }

    double m_w;
    double m_x;
    double m_v;
    double m_T;
};

// Time-dependent forced particle x'' = cos(w * t), x(t0) = 0, v(t0) = 0
class TimeForcedParticle : public ChIntegrableIIorder {
  public:
    TimeForcedParticle(double w, double t0 = 0.0) : m_w(w), m_x(0.0), m_v(0.0), m_T(t0) {}

    virtual unsigned int GetNumCoordsPosLevel() override { return 1; }
    virtual unsigned int GetNumCoordsVelLevel() override { return 1; }

    virtual void StateGather(ChState& x, ChStateDelta& v, double& T) override {
        x(0) = m_x;
        v(0) = m_v;
        T = m_T;
    }

    virtual void StateScatter(const ChState& x, const ChStateDelta& v, const double T, UpdateFlags update_flags) override {
        m_x = x(0);
        m_v = v(0);
        m_T = T;
    }

    virtual bool StateSolveA(ChStateDelta& Dvdt,
                             ChVectorDynamic<>& L,
                             const ChState& x,
                             const ChStateDelta& v,
                             const double T,
                             const double dt,
                             bool force_state_scatter,
                             UpdateFlags update_flags,
                             ChLumpingParms* lumping = nullptr) override {
        if (force_state_scatter)
            StateScatter(x, v, T, update_flags);
        Dvdt(0) = std::cos(m_w * m_T);
        return true;
    }

    double m_w;
    double m_x;
    double m_v;
    double m_T;
};

}  // namespace

TEST(ChTimestepperLeapfrog, harmonic_oscillator_second_order_and_symplectic) {
    const double w = CH_2PI;
    const double t_end = 1.3;  // non-integer periods so both x(t_end) and v(t_end) are nonzero
    const double x_exact = std::cos(w * t_end);
    const double v_exact = -w * std::sin(w * t_end);

    auto run = [&](int n_steps) {
        HarmonicOscillator osc(w, 1.0, 0.0);
        ChTimestepperLeapfrog stepper(&osc);
        const double dt = t_end / n_steps;
        for (int i = 0; i < n_steps; ++i)
            stepper.Advance(dt);
        const double ex = osc.m_x - x_exact;
        const double ev = (osc.m_v - v_exact) / w;
        return std::sqrt(ex * ex + ev * ev);
    };

    const double err1 = run(65);   // dt = 0.02
    const double err2 = run(130);  // dt = 0.01
    const double err4 = run(260);  // dt = 0.005

    // Global 2nd-order convergence: halving dt reduces error by ~4x
    // Exact Velocity Verlet dispersion error at w=2*pi, dt=0.005, t=1.3 is ~3.89e-4
    EXPECT_GT(err1 / err2, 3.8);
    EXPECT_GT(err2 / err4, 3.8);
    EXPECT_LT(err4, 5e-4);

    // Symplectic energy bounded over 20 periods (no secular drift)
    HarmonicOscillator osc(w, 1.0, 0.0);
    ChTimestepperLeapfrog stepper(&osc);
    const double E0 = 0.5 * w * w;
    const double dt = 0.005;
    double max_rel_drift = 0.0;
    for (int i = 0; i < 4000; ++i) {
        stepper.Advance(dt);
        const double E = 0.5 * osc.m_v * osc.m_v + 0.5 * w * w * osc.m_x * osc.m_x;
        max_rel_drift = std::max(max_rel_drift, std::abs(E - E0) / E0);
    }
    EXPECT_LT(max_rel_drift, 1e-3);
}

TEST(ChTimestepperLeapfrog, time_dependent_forcing_second_order) {
    const double w = CH_2PI;
    const double t0 = 0.25;
    const double duration = 0.7;
    const double t1 = t0 + duration;

    // Exact integral of x'' = cos(w*t) with x(t0) = 0, v(t0) = 0
    const double v_exact = (std::sin(w * t1) - std::sin(w * t0)) / w;
    const double x_exact = -(std::cos(w * t1) - std::cos(w * t0)) / (w * w) - std::sin(w * t0) / w * duration;

    auto run = [&](int n_steps) {
        TimeForcedParticle particle(w, t0);
        ChTimestepperLeapfrog stepper(&particle);
        const double dt = duration / n_steps;
        for (int i = 0; i < n_steps; ++i)
            stepper.Advance(dt);
        EXPECT_NEAR(particle.m_T, t1, 1e-12);
        const double ex = particle.m_x - x_exact;
        const double ev = (particle.m_v - v_exact) / w;
        return std::sqrt(ex * ex + ev * ev);
    };

    const double err1 = run(35);   // dt = 0.02
    const double err2 = run(70);   // dt = 0.01
    const double err4 = run(140);  // dt = 0.005

    EXPECT_GT(err1 / err2, 3.8);
    EXPECT_GT(err2 / err4, 3.8);
    EXPECT_LT(err4, 2e-4);
}

TEST(ChTimestepperLeapfrog, chsystem_spring_mass_and_reset) {
    const double w = CH_2PI;
    const double k = w * w;
    const double rest_len = 2.0;
    const double x0_disp = 1.0;
    const double t_end = 1.3;
    const double x_exact = std::cos(w * t_end);
    const double v_exact = -w * std::sin(w * t_end);

    auto run_system = [&](int n_steps) {
        ChSystemSMC sys;
        sys.SetGravitationalAcceleration(VNULL);
        sys.SetTimestepperType(ChTimestepper::Type::LEAPFROG);

        auto ground = chrono_types::make_shared<ChBody>();
        ground->SetFixed(true);
        sys.AddBody(ground);

        auto body = chrono_types::make_shared<ChBody>();
        body->SetMass(1.0);
        body->SetPos(ChVector3d(rest_len + x0_disp, 0, 0));
        sys.AddBody(body);

        auto spring = chrono_types::make_shared<ChLinkTSDA>();
        spring->Initialize(ground, body, false, ChVector3d(0, 0, 0), ChVector3d(rest_len + x0_disp, 0, 0));
        spring->SetRestLength(rest_len);
        spring->SetSpringCoefficient(k);
        sys.AddLink(spring);

        const double dt = t_end / n_steps;
        for (int i = 0; i < n_steps; ++i)
            sys.DoStepDynamics(dt);

        const double ex = (body->GetPos().x() - rest_len) - x_exact;
        const double ev = (body->GetPosDt().x() - v_exact) / w;
        return std::sqrt(ex * ex + ev * ev);
    };

    const double err1 = run_system(65);
    const double err2 = run_system(130);
    const double err4 = run_system(260);
    EXPECT_GT(err1 / err2, 3.8);
    EXPECT_GT(err2 / err4, 3.8);
    EXPECT_LT(err4, 5e-4);

    // Verify SetTime / time jump resets cached acceleration and matches fresh run
    HarmonicOscillator osc(w, 1.0, 0.0);
    ChTimestepperLeapfrog stepper(&osc);
    const double dt = 0.01;
    for (int i = 0; i < 10; ++i)
        stepper.Advance(dt);

    osc.m_x = 1.0;
    osc.m_v = 0.0;
    osc.m_T = 0.0;
    for (int i = 0; i < 130; ++i)
        stepper.Advance(dt);
    // Exact Velocity Verlet dispersion error at dt=0.01, t=1.3 is ~1.28e-3 in x and ~5.56e-3 in v
    EXPECT_NEAR(osc.m_x, x_exact, 2e-3);
    EXPECT_NEAR(osc.m_v, v_exact, 8e-3);

    // Verify uninterrupted reference matches reset run to machine precision
    HarmonicOscillator osc_ref(w, 1.0, 0.0);
    ChTimestepperLeapfrog stepper_ref(&osc_ref);
    for (int i = 0; i < 130; ++i)
        stepper_ref.Advance(dt);
    EXPECT_NEAR(osc.m_x, osc_ref.m_x, 1e-14);
    EXPECT_NEAR(osc.m_v, osc_ref.m_v, 1e-14);

    // Verify ArchiveOut / ArchiveIn round-trip mid-trajectory preserves state and matches uninterrupted run
    HarmonicOscillator osc_split(w, 1.0, 0.0);
    ChTimestepperLeapfrog stepper_split(&osc_split);
    for (int i = 0; i < 50; ++i)
        stepper_split.Advance(dt);

    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    {
        ChArchiveOutBinary archive_out(ss);
        archive_out << CHNVP(stepper_split);
    }

    ChTimestepperLeapfrog stepper_restored(&osc_split);
    {
        ChArchiveInBinary archive_in(ss);
        archive_in >> CHNVP(stepper_restored);
    }

    for (int i = 50; i < 130; ++i)
        stepper_restored.Advance(dt);
    EXPECT_NEAR(osc_split.m_x, osc_ref.m_x, 1e-14);
    EXPECT_NEAR(osc_split.m_v, osc_ref.m_v, 1e-14);
}
