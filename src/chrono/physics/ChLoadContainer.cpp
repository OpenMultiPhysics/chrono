// =============================================================================
// PROJECT CHRONO - http://projectchrono.org
//
// Copyright (c) 2014 projectchrono.org
// All rights reserved.
//
// Use of this source code is governed by a BSD-style license that can be found
// in the LICENSE file at the top level of the distribution and at
// http://projectchrono.org/license-chrono.txt.
//
// =============================================================================
// Authors: Alessandro Tasora, Radu Serban
// =============================================================================

#include <algorithm>
#include <typeinfo>
#include <vector>

#include "chrono/physics/ChLoadContainer.h"
#include "chrono/physics/ChSystem.h"
#include "chrono/utils/ChOpenMP.h"

namespace chrono {

namespace {

constexpr int kLoadParallelThreshold = 32;

bool AllStiffLoadsAreChLoad(const std::vector<std::shared_ptr<ChLoadBase>>& loads) {
    for (const auto& load : loads) {
        if (load->GetJacobians() && typeid(*load) != typeid(ChLoad))
            return false;
    }
    return true;
}

}  // namespace

// Register into the object factory, to enable run-time dynamic creation and persistence
CH_FACTORY_REGISTER(ChLoadContainer)

ChLoadContainer::ChLoadContainer(const ChLoadContainer& other) : ChPhysicsItem(other) {
    loadlist = other.loadlist;
}

void ChLoadContainer::Add(std::shared_ptr<ChLoadBase> newload) {
    // TODO Radu: I don't think find can be used on a container of shared pointers which does not support the ==
    // operator.
    // TODO Radu: check if this is still true, now that we switched to std::shared_ptr

    // assert(std::find<std::vector<std::shared_ptr<ChLoadBase>>::iterator>(loadlist.begin(), loadlist.end(), newload)
    ///== loadlist.end());
    loadlist.push_back(newload);
}

void ChLoadContainer::Add(std::shared_ptr<ChLoader> loader) {
    auto wrapping_load = chrono_types::make_shared<ChLoad>(loader);

    this->Add(wrapping_load);
}

void ChLoadContainer::Update(double time, UpdateFlags update_flags) {
    const int n_loads = static_cast<int>(loadlist.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;

#pragma omp parallel for schedule(dynamic, 4) num_threads(nthreads) if (n_loads >= kLoadParallelThreshold && nthreads > 1)
    for (int i = 0; i < n_loads; ++i) {
        loadlist[i]->Update(time, update_flags);
    }
    // Overloading of base class:
    ChObj::Update(time, update_flags);
}

void ChLoadContainer::IntLoadResidual_F(const unsigned int off,  // offset in R residual
                                        ChVectorDynamic<>& R,    // result: the R residual, R += c*F
                                        const double c           // a scaling factor
) {
    for (size_t i = 0; i < loadlist.size(); ++i) {
        loadlist[i]->LoadIntLoadResidual_F(R, c);
    }
}

void ChLoadContainer::IntLoadResidual_Mv(const unsigned int off,      ///< offset in R residual
                                         ChVectorDynamic<>& R,        ///< result: the R residual, R += c*M*v
                                         const ChVectorDynamic<>& w,  ///< the w vector
                                         const double c               ///< a scaling factor
) {
    const int n_loads = static_cast<int>(loadlist.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;

    if (n_loads < kLoadParallelThreshold || nthreads <= 1) {
        for (int i = 0; i < n_loads; ++i) {
            loadlist[i]->LoadIntLoadResidual_Mv(R, w, c);
        }
        return;
    }

    if (AllStiffLoadsAreChLoad(loadlist)) {
        std::vector<size_t> mv_offsets(n_loads + 1, 0);
        for (int i = 0; i < n_loads; ++i) {
            const size_t ncoords = loadlist[i]->GetJacobians() ? static_cast<size_t>(loadlist[i]->LoadGetNumCoordsVelLevel()) : 0;
            mv_offsets[i + 1] = mv_offsets[i] + ncoords;
        }
        if (mv_offsets.back() == 0)
            return;

        std::vector<double> mv_buffer(mv_offsets.back());

#pragma omp parallel num_threads(nthreads)
        {
            ChVectorDynamic<> grouped_w;
            ChVectorDynamic<> grouped_cMv;
#pragma omp for schedule(dynamic, 4)
            for (int i = 0; i < n_loads; ++i) {
                ChLoadJacobians* jac = loadlist[i]->GetJacobians();
                if (!jac)
                    continue;
                auto* load = static_cast<ChLoad*>(loadlist[i].get());
                const auto& loadable = load->loader->GetLoadable();
                const int ncoords = load->LoadGetNumCoordsVelLevel();
                grouped_w.setZero(ncoords);
                unsigned int rowQ = 0;
                const unsigned int nsub = loadable->GetNumSubBlocks();
                for (unsigned int sb = 0; sb < nsub; ++sb) {
                    const unsigned int bsize = loadable->GetSubBlockSize(sb);
                    if (loadable->IsSubBlockActive(sb)) {
                        const unsigned int moffset = loadable->GetSubBlockOffset(sb);
                        for (unsigned int row = 0; row < bsize; ++row) {
                            grouped_w(rowQ) = w(row + moffset);
                            ++rowQ;
                        }
                    } else {
                        rowQ += bsize;
                    }
                }
                grouped_cMv.resize(ncoords);
                grouped_cMv = c * jac->M * grouped_w;
                std::copy_n(grouped_cMv.data(), ncoords, mv_buffer.data() + mv_offsets[i]);
            }
        }

        for (int i = 0; i < n_loads; ++i) {
            if (!loadlist[i]->GetJacobians())
                continue;
            auto* load = static_cast<ChLoad*>(loadlist[i].get());
            const auto& loadable = load->loader->GetLoadable();
            const double* cmv = mv_buffer.data() + mv_offsets[i];
            unsigned int rowQ = 0;
            const unsigned int nsub = loadable->GetNumSubBlocks();
            for (unsigned int sb = 0; sb < nsub; ++sb) {
                const unsigned int bsize = loadable->GetSubBlockSize(sb);
                if (loadable->IsSubBlockActive(sb)) {
                    const unsigned int moffset = loadable->GetSubBlockOffset(sb);
                    for (unsigned int row = 0; row < bsize; ++row) {
                        R(row + moffset) += cmv[rowQ];
                        ++rowQ;
                    }
                } else {
                    rowQ += bsize;
                }
            }
        }
    } else {
        std::vector<ChVectorDynamic<double>> thread_R(nthreads, ChVectorDynamic<double>::Zero(R.size()));
#pragma omp parallel for schedule(static) num_threads(nthreads)
        for (int i = 0; i < n_loads; ++i) {
            loadlist[i]->LoadIntLoadResidual_Mv(thread_R[ChOMP::GetThreadNum()], w, c);
        }
        for (int t = 0; t < nthreads; ++t)
            R += thread_R[t];
    }
}

void ChLoadContainer::IntLoadLumpedMass_Md(
    const unsigned int off,  ///< offset in Md vector
    ChVectorDynamic<>& Md,   ///< result: Md vector, diagonal of the lumped mass matrix
    double& err,             ///< result: not touched if lumping does not introduce errors
    const double c           ///< a scaling factor
) {
    for (size_t i = 0; i < loadlist.size(); ++i) {
        loadlist[i]->LoadIntLoadLumpedMass_Md(Md, err, c);
    }
}

void ChLoadContainer::InjectKRMMatrices(ChSystemDescriptor& descriptor) {
    for (size_t i = 0; i < loadlist.size(); ++i) {
        loadlist[i]->InjectKRMMatrices(descriptor);
    }
}

void ChLoadContainer::LoadKRMMatrices(double Kfactor, double Rfactor, double Mfactor) {
    const int n_loads = static_cast<int>(loadlist.size());
    const int nthreads = GetSystem() ? static_cast<int>(GetSystem()->GetNumThreadsChrono()) : 1;

#pragma omp parallel for schedule(static) num_threads(nthreads) if (n_loads >= kLoadParallelThreshold && nthreads > 1)
    for (int i = 0; i < n_loads; ++i) {
        loadlist[i]->LoadKRMMatrices(Kfactor, Rfactor, Mfactor);
    }
}

void ChLoadContainer::IntStateOnEndStep(double T) {
    for (auto& load : loadlist)
        load->LoadIntStateOnEndStep(T);
}

bool ChLoadContainer::SupportsCheckpoint() const {
    for (const auto& load : loadlist) {
        if (!load->SupportsCheckpoint())
            return false;
    }
    return true;
}

void ChLoadContainer::ArchiveOut(ChArchiveOut& archive_out) {
    //// TODO
}

void ChLoadContainer::ArchiveIn(ChArchiveIn& archive_in) {
    //// TODO
}

}  // end namespace chrono
