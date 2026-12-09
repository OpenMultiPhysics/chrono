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
#include <array>
#include <cmath>
#include <limits>
#include <map>

#include "chrono/physics/ChContactContainer.h"
#include "chrono/physics/ChProximityContainer.h"
#include "chrono/physics/ChSystem.h"
#include "chrono/physics/ChBody.h"
#include "chrono/physics/ChParticleCloud.h"
#ifdef CHRONO_FEA
    #include "chrono/fea/ChMesh.h"
#endif

#include "chrono/collision/bullet/ChCollisionSystemBullet.h"
#include "chrono/collision/bullet/ChCollisionModelBullet.h"
#include "chrono/collision/bullet/ChCollisionAlgorithmsBullet.h"
#include "chrono/collision/ChCollisionShapeConnectedTriangle.h"
#include "chrono/collision/bullet/BulletCollision/CollisionDispatch/cbtCollisionDispatcherMt.h"
#include "chrono/collision/bullet/LinearMath/cbtIDebugDraw.h"

extern cbtScalar gContactBreakingThreshold;

namespace chrono {

// Register into the object factory, to enable run-time
// dynamic creation and persistence
CH_FACTORY_REGISTER(ChCollisionSystemBullet)
CH_UPCASTING(ChCollisionSystemBullet, ChCollisionSystem)

ChCollisionSystemBullet::ChCollisionSystemBullet() : m_debug_drawer(nullptr) {
    bt_collision_configuration = new cbtDefaultCollisionConfiguration();

#ifdef BT_USE_OPENMP
    bt_dispatcher = new cbtCollisionDispatcherMt(bt_collision_configuration);  // parallel version
    cbtSetTaskScheduler(cbtGetOpenMPTaskScheduler());
#else
    bt_dispatcher = new cbtCollisionDispatcher(bt_collision_configuration);  // serial version
#endif

    bt_broadphase = new cbtDbvtBroadphase();
    bt_collision_world = new cbtCollisionWorld(bt_dispatcher, bt_broadphase, bt_collision_configuration);

    // custom collision for cylinder-sphere case, for improved precision
    ////cbtCollisionAlgorithmCreateFunc* m_collision_sph_cyl = new cbtSphereCylinderCollisionAlgorithm::CreateFunc;
    ////cbtCollisionAlgorithmCreateFunc* m_collision_cyl_sph = new cbtSphereCylinderCollisionAlgorithm::CreateFunc;
    ////m_collision_cyl_sph->m_swapped = true;
    ////bt_dispatcher->registerCollisionCreateFunc(SPHERE_SHAPE_PROXYTYPE, CYLINDER_SHAPE_PROXYTYPE,
    /// m_collision_sph_cyl); /bt_dispatcher->registerCollisionCreateFunc(CYLINDER_SHAPE_PROXYTYPE,
    /// SPHERE_SHAPE_PROXYTYPE, m_collision_cyl_sph);

    // custom collision for capsule-box
    m_collision_capsule_box = new cbtCapsuleBoxCollisionAlgorithm::CreateFunc;
    m_collision_box_capsule = new cbtCapsuleBoxCollisionAlgorithm::CreateFunc;
    m_collision_box_capsule->m_swapped = true;
    bt_dispatcher->registerCollisionCreateFunc(CAPSULE_SHAPE_PROXYTYPE, BOX_SHAPE_PROXYTYPE, m_collision_capsule_box);
    bt_dispatcher->registerCollisionCreateFunc(BOX_SHAPE_PROXYTYPE, CAPSULE_SHAPE_PROXYTYPE, m_collision_box_capsule);

    // custom collision for 2D arc-segment
    m_collision_arc_seg = new cbtArcSegmentCollisionAlgorithm::CreateFunc;
    m_collision_seg_arc = new cbtArcSegmentCollisionAlgorithm::CreateFunc;
    m_collision_seg_arc->m_swapped = true;
    bt_dispatcher->registerCollisionCreateFunc(ARC2D_SHAPE_PROXYTYPE, SEGMENT2D_SHAPE_PROXYTYPE, m_collision_arc_seg);
    bt_dispatcher->registerCollisionCreateFunc(SEGMENT2D_SHAPE_PROXYTYPE, ARC2D_SHAPE_PROXYTYPE, m_collision_seg_arc);

    // custom collision for 2D arc-arc
    m_collision_arc_arc = new cbtArcArcCollisionAlgorithm::CreateFunc;
    bt_dispatcher->registerCollisionCreateFunc(ARC2D_SHAPE_PROXYTYPE, ARC2D_SHAPE_PROXYTYPE, m_collision_arc_arc);

    // custom collision for Chrono triangles
    m_collision_chtri_chtri = new cbtChTriangleShapeCollisionAlgorithm::CreateFunc;
    bt_dispatcher->registerCollisionCreateFunc(CH_TRIANGLE_SHAPE_PROXYTYPE, CH_TRIANGLE_SHAPE_PROXYTYPE, m_collision_chtri_chtri);

    // custom collision for segment-segment
    m_collision_seg_seg = new cbtSegmentSegmentCollisionAlgorithm::CreateFunc;
    bt_dispatcher->registerCollisionCreateFunc(SEGMENT_SHAPE_PROXYTYPE, SEGMENT_SHAPE_PROXYTYPE, m_collision_seg_seg);

    // custom collision for point-point case (in point clouds, just never create point-point contacts)
    // cbtCollisionAlgorithmCreateFunc* m_collision_point_point = new cbtPointPointCollisionAlgorithm::CreateFunc;
    m_tmp_mem = cbtAlignedAlloc(sizeof(cbtEmptyAlgorithm::CreateFunc), 16);
    m_emptyCreateFunc = new (m_tmp_mem) cbtEmptyAlgorithm::CreateFunc;
    bt_dispatcher->registerCollisionCreateFunc(POINT_SHAPE_PROXYTYPE, POINT_SHAPE_PROXYTYPE, m_emptyCreateFunc);
    bt_dispatcher->registerCollisionCreateFunc(POINT_SHAPE_PROXYTYPE, BOX_SHAPE_PROXYTYPE,
                                               bt_collision_configuration->getCollisionAlgorithmCreateFunc(SPHERE_SHAPE_PROXYTYPE, BOX_SHAPE_PROXYTYPE));  // just for speedup
    bt_dispatcher->registerCollisionCreateFunc(BOX_SHAPE_PROXYTYPE, POINT_SHAPE_PROXYTYPE,
                                               bt_collision_configuration->getCollisionAlgorithmCreateFunc(BOX_SHAPE_PROXYTYPE, SPHERE_SHAPE_PROXYTYPE));  // just for speedup
}

ChCollisionSystemBullet::~ChCollisionSystemBullet() {
    delete bt_collision_world;
    delete bt_broadphase;
    delete bt_dispatcher;
    delete bt_collision_configuration;

    delete m_debug_drawer;

    delete m_collision_capsule_box;
    delete m_collision_box_capsule;
    delete m_collision_arc_seg;
    delete m_collision_seg_arc;
    delete m_collision_arc_arc;
    delete m_collision_chtri_chtri;
    m_emptyCreateFunc->~cbtCollisionAlgorithmCreateFunc();
    cbtAlignedFree(m_tmp_mem);
}

void ChCollisionSystemBullet::SetNumThreads(int nthreads) {
#ifdef BT_USE_OPENMP
    cbtGetOpenMPTaskScheduler()->setNumThreads(nthreads);
#endif
}

void ChCollisionSystemBullet::Add(std::shared_ptr<ChCollisionModel> model) {
    if (model->HasImplementation())
        return;

    auto bt_model = chrono_types::make_shared<ChCollisionModelBullet>(model.get());
    bt_model->Populate();
    if (bt_model->GetBulletObject()->getCollisionShape()) {
        model->SyncPosition();
        bt_collision_world->addCollisionObject(bt_model->bt_collision_object.get(),  //
                                               bt_model->model->GetFamilyGroup(),    //
                                               bt_model->model->GetFamilyMask());
    }
    bt_models.push_back(bt_model);

    /*
    std::cout << "ADDED NEW BULLET MODEL" << std::endl;
    for (auto s : bt_model->m_shapes) {
        std::cout << "ch shape:     " << s->ch_shape.get() << std::endl;
        std::cout << "bt shape:     " << s->bt_shape.get() << std::endl;
        std::cout << "bt model:     " << s->bt_model << std::endl;
        std::cout << "user data:    " << s->bt_shape->getUserPointer() << std::endl;
        auto d = (ChCollisionModelBullet::ShapeData*)(s->bt_shape->getUserPointer());
        std::cout << "   ch shape:  " << d->ch_shape.get() << std::endl;
        std::cout << "   bt shape:  " << d->bt_shape.get() << std::endl;
        std::cout << "   bt model:  " << d->bt_model << std::endl;
    }
    std::cout << "======================" << std::endl;
    */
}

void ChCollisionSystemBullet::Clear() {
    int numManifolds = bt_collision_world->getDispatcher()->getNumManifolds();
    for (int i = 0; i < numManifolds; i++) {
        cbtPersistentManifold* contactManifold = bt_collision_world->getDispatcher()->getManifoldByIndexInternal(i);
        contactManifold->clearManifold();
    }
    bt_models.clear();
}

void ChCollisionSystemBullet::Remove(std::shared_ptr<ChCollisionModel> model) {
    if (!model->HasImplementation())
        return;

    auto bt_model = (ChCollisionModelBullet*)model->GetImplementation();
    Remove(bt_model, true);
    model->RemoveImplementation();
}

void ChCollisionSystemBullet::Remove(ChCollisionModelBullet* bt_model, bool erase) {
    if (bt_model->GetBulletObject()->getCollisionShape()) {
        bt_collision_world->removeCollisionObject(bt_model->GetBulletObject());
    }

    if (erase) {
        auto pos = std::find_if(bt_models.begin(), bt_models.end(),                                                    //
                                [bt_model](std::shared_ptr<ChCollisionModelBullet> x) { return x.get() == bt_model; }  //
        );
        if (pos != bt_models.end())
            bt_models.erase(pos);
        else
            std::cout << "ChCollisionSystemBullet::Remove - Cannot find specified model!" << std::endl;
    }
}

void ChCollisionSystemBullet::Run() {
    if (bt_collision_world) {
        bt_collision_world->performDiscreteCollisionDetection();
    }
}

ChAABB ChCollisionSystemBullet::GetBoundingBox() const {
    cbtVector3 aabbMin;
    cbtVector3 aabbMax;
    bt_broadphase->getBroadphaseAabb(aabbMin, aabbMax);

    return ChAABB(ChVector3d((double)aabbMin.x(), (double)aabbMin.y(), (double)aabbMin.z()), ChVector3d((double)aabbMax.x(), (double)aabbMax.y(), (double)aabbMax.z()));
}

void ChCollisionSystemBullet::ResetTimers() {
    bt_collision_world->timer_collision_broad.reset();
    bt_collision_world->timer_collision_narrow.reset();
}

double ChCollisionSystemBullet::GetTimerCollisionBroad() const {
    return bt_collision_world->timer_collision_broad();
}

double ChCollisionSystemBullet::GetTimerCollisionNarrow() const {
    return bt_collision_world->timer_collision_narrow();
}

// Radius of curvature of a collision shape at a contact point, from the outward contact normal n expressed in the shape
// frame, with the conventions of the Chrono::Multicore narrowphase: infinity on a flat face, the default effective radius
// as edge radius on an edge or vertex, and 0 if unknown (e.g., for convex hulls and meshes). For an ellipsoid with
// semi-axes a, b, c this is the radius 1 / sqrt(K) = a * b * c / (a^2 nx^2 + b^2 ny^2 + c^2 nz^2) of the Gaussian
// curvature K at the point with normal n.
static double CurvatureRadius(const ChCollisionShape* shape, const ChVector3d& n) {
    const double tol = 1e-4;  // tolerance on the normal direction for flat faces and lateral surfaces
    const double inf = std::numeric_limits<double>::infinity();
    double edge_radius = ChCollisionInfo::GetDefaultEffectiveCurvatureRadius();
    bool face = std::max({std::abs(n.x()), std::abs(n.y()), std::abs(n.z())}) > 1 - tol;

    switch (shape->GetType()) {
        case ChCollisionShape::Type::SPHERE:
            return static_cast<const ChCollisionShapeSphere*>(shape)->GetRadius();
        case ChCollisionShape::Type::CAPSULE:
            return static_cast<const ChCollisionShapeCapsule*>(shape)->GetRadius();
        case ChCollisionShape::Type::ELLIPSOID: {
            const auto& a = static_cast<const ChCollisionShapeEllipsoid*>(shape)->GetSemiaxes();
            return a.x() * a.y() * a.z() / (a.x() * a.x() * n.x() * n.x() + a.y() * a.y() * n.y() * n.y() + a.z() * a.z() * n.z() * n.z());
        }
        case ChCollisionShape::Type::BOX:
            return face ? inf : edge_radius;
        case ChCollisionShape::Type::ROUNDEDBOX:
            return face ? inf : static_cast<const ChCollisionShapeRoundedBox*>(shape)->GetSweepRadius();
        case ChCollisionShape::Type::CYLINDER:
            if (std::abs(n.z()) > 1 - tol)
                return inf;
            return std::abs(n.z()) < tol ? static_cast<const ChCollisionShapeCylinder*>(shape)->GetRadius() : edge_radius;
        case ChCollisionShape::Type::ROUNDEDCYL: {
            auto cyl = static_cast<const ChCollisionShapeRoundedCylinder*>(shape);
            if (std::abs(n.z()) > 1 - tol)
                return inf;
            return std::abs(n.z()) < tol ? cyl->GetRadius() : cyl->GetSweepRadius();
        }
        default:
            return 0;
    }
}

// Contact normal n (expressed in the absolute frame) expressed in the frame of a (possibly compound) collision shape.
static ChVector3d ShapeNormal(const cbtCollisionObject* obj, bool compound, int index, const ChVector3d& n) {
    cbtMatrix3x3 R = obj->getWorldTransform().getBasis();
    if (compound) {
        auto compound_shape = static_cast<const cbtCompoundShape*>(obj->getCollisionShape());
        if (index < compound_shape->getNumChildShapes())
            R = R * compound_shape->getChildTransform(index).getBasis();
    }
    cbtVector3 n_loc = R.transpose() * cbtVector3((cbtScalar)n.x(), (cbtScalar)n.y(), (cbtScalar)n.z());
    return ChVector3d(n_loc.x(), n_loc.y(), n_loc.z());
}

// Point P (expressed in the absolute frame) expressed in the frame of a (possibly compound) collision shape.
static ChVector3d ShapePoint(const cbtCollisionObject* obj, bool compound, int index, const ChVector3d& P) {
    cbtTransform T = obj->getWorldTransform();
    if (compound) {
        auto compound_shape = static_cast<const cbtCompoundShape*>(obj->getCollisionShape());
        if (index < compound_shape->getNumChildShapes())
            T = T * compound_shape->getChildTransform(index);
    }
    cbtVector3 p_loc = T.invXform(cbtVector3((cbtScalar)P.x(), (cbtScalar)P.y(), (cbtScalar)P.z()));
    return ChVector3d(p_loc.x(), p_loc.y(), p_loc.z());
}

// Classification of a contact point on a triangle of a connected mesh
enum class MeshContact {
    NONE,      // not at a mesh vertex or edge (interior of a face, other shapes)
    FEATURE,   // at a mesh vertex or edge
    REDUNDANT  // at a mesh edge, with a normal outside the normal cone of the edge
};

// Identify the mesh feature (vertex or edge) of a connected triangle at the contact point P, if any.
// P is on the surface swept by a sphere around the triangle, so the point of the triangle closest to P is the point of
// the triangle in contact. The contact is at a vertex or at an edge if that point is on the boundary of the triangle,
// within a tolerance of 1e-3 of the triangle size. The feature is identified by the addresses of its vertices, which
// are shared by the triangles of the mesh. The vertices of a triangle of a rigid mesh are stored in the frame of its
// collision shape and can be shared by several collision models, so these features also include the collision model.
// N is the contact normal, pointing away from the triangle.
static MeshContact MeshFeature(const ChCollisionShape* shape,
                               ChCollisionModel* model,
                               const cbtCollisionObject* obj,
                               bool compound,
                               int index,
                               const ChVector3d& P_abs,
                               const ChVector3d& N_abs,
                               std::array<const void*, 3>& feature) {
    if (!shape || shape->GetType() != ChCollisionShape::Type::CONNECTEDTRIANGLE)
        return MeshContact::NONE;
    auto tri = static_cast<const ChCollisionShapeConnectedTriangle*>(shape);
    const ChVector3d* V[3] = {tri->V1, tri->V2, tri->V3};

    // Contact point in the frame of the triangle vertices (the absolute frame for an FEA contact surface)
    ChVector3d P = ShapePoint(obj, compound, index, P_abs);

    // Barycentric coordinates of the projection of P onto the plane of the triangle
    ChVector3d e1 = *V[1] - *V[0];
    ChVector3d e2 = *V[2] - *V[0];
    ChVector3d d = P - *V[0];
    double d11 = e1.Dot(e1);
    double d12 = e1.Dot(e2);
    double d22 = e2.Dot(e2);
    double det = d11 * d22 - d12 * d12;
    if (det <= 1e-12 * d11 * d22)  // degenerate triangle (e.g., used for a segment)
        return MeshContact::NONE;
    double w[3];
    w[1] = (d22 * d.Dot(e1) - d12 * d.Dot(e2)) / det;
    w[2] = (d11 * d.Dot(e2) - d12 * d.Dot(e1)) / det;
    w[0] = 1 - w[1] - w[2];

    // If the projection is outside the triangle, the closest point is the closest point of its three edges
    if (w[0] < 0 || w[1] < 0 || w[2] < 0) {
        double dist2_min = std::numeric_limits<double>::infinity();
        for (int i = 0; i < 3; i++) {
            const ChVector3d& A = *V[(i + 1) % 3];
            ChVector3d AB = *V[(i + 2) % 3] - A;
            double t = std::min(1.0, std::max(0.0, (P - A).Dot(AB) / AB.Length2()));
            double dist2 = (A + AB * t - P).Length2();
            if (dist2 < dist2_min) {
                dist2_min = dist2;
                w[i] = 0;
                w[(i + 1) % 3] = 1 - t;
                w[(i + 2) % 3] = t;
            }
        }
    }

    // Vertices whose barycentric coordinate in the closest point is nonzero. The distance of the closest point from the
    // edge opposite to vertex i is w_i times the height h_i of the triangle at vertex i. The contact point is offset from
    // the triangle by the sphere-swept radius r along the contact normal, so an error of the normal moves its projection
    // by up to r. The tolerance on that distance is therefore r, but at most 0.1 h_i (so that the interior of triangles
    // smaller than r is not taken for their boundary) and at least 1e-3 h_i.
    double area2 = std::sqrt(det);
    double edge_len[3] = {(*V[2] - *V[1]).Length(), e2.Length(), e1.Length()};
    int n = 0;
    int k = 0;  // a vertex with a zero barycentric coordinate
    for (int i = 0; i < 3; i++) {
        double h = area2 / edge_len[i];
        double tol = std::max(1e-3 * h, std::min(tri->sradius, 0.1 * h));
        if (w[i] * h > tol)
            feature[n++] = V[i];
        else
            k = i;
    }
    if (n == 3)
        return MeshContact::NONE;
    if (n == 1)
        feature[1] = nullptr;  // vertex
    else if (feature[0] > feature[1])
        std::swap(feature[0], feature[1]);  // edge
    feature[2] = tri->GetParentShape() ? model : nullptr;

    // A contact at an edge is redundant if its normal is outside the normal cone of the edge, i.e., the arc spanned by
    // the normals of the two faces sharing it. The contact point is then over the interior of the neighboring face
    // (e.g., a sphere close to the edge of a flat mesh), whose own contact at that point is the actual contact.
    if (n == 2) {
        const ChVector3d* E[3] = {tri->eP1, tri->eP2, tri->eP3};  // vertices opposite to edges V1-V2, V2-V3, V3-V1
        int i = (k + 1) % 3;
        const ChVector3d& A = *V[i];
        const ChVector3d& B = *V[(i + 1) % 3];
        const ChVector3d* W = E[i];
        if (!W || W == V[0] || W == V[1] || W == V[2])  // boundary edge
            return MeshContact::FEATURE;

        // Normals of the two faces, with a consistent orientation, and contact normal, perpendicular to the edge
        ChVector3d t = (B - A).GetNormalized();
        ChVector3d n1 = Vcross(e1, e2);
        ChVector3d n2 = Vcross(A - B, *W - B);
        ChVector3d nc = ShapeNormal(obj, compound, index, N_abs);
        nc -= t * nc.Dot(t);
        if (n2.Length2() <= 1e-12 * (A - B).Length2() * (*W - B).Length2() || nc.Length2() < 1e-12)
            return MeshContact::FEATURE;
        n1.Normalize();
        n2.Normalize();
        nc.Normalize();
        auto angle = [](const ChVector3d& a, const ChVector3d& b) { return std::atan2(Vcross(a, b).Length(), a.Dot(b)); };

        // The triangles are two-sided: the cone is on the side of the contact
        double arc = angle(n1, n2);
        double excess = std::min(angle(nc, n1) + angle(nc, n2), angle(nc, -n1) + angle(nc, -n2)) - arc;
        const double angle_tol = 1e-3;
        if (excess > angle_tol)
            return MeshContact::REDUNDANT;
    }

    return MeshContact::FEATURE;
}

// Contacts at mesh vertices and edges, collected during a call to ReportContacts.
// For each pair of features (or shapes) on the two sides, in increasing order, the contacts are grouped by contact
// normal. Each group holds the contacts of one contact manifold: the one with the deepest contact.
struct MeshFeatureContacts {
    struct Group {
        const cbtPersistentManifold* manifold;  // contact manifold of the contacts in the group
        ChVector3d normal;                      // contact normal, from the first to the second side of the key
        double distance;                        // smallest distance of the contacts in the group
        std::vector<size_t> contacts;           // indices of the contacts in the group
    };
    std::map<std::array<const void*, 6>, std::vector<Group>> features;
    std::vector<ChCollisionInfo> contacts;  // contacts at mesh vertices and edges, in the order they were reported
    std::vector<bool> active;               // false for contacts replaced by a deeper repeated contact
};

// Collect a contact at a mesh vertex or edge, so that it is passed to the contact container only once, and skip a
// redundant edge contact. Return false, and do nothing, for other contacts.
// Each triangle of a connected mesh (a separate collision model for an FEA contact surface, a child shape of a compound
// for a rigid mesh) has its own contact manifold and reports its own closest point, so a vertex or an edge in contact
// is reported once by each triangle sharing it. Of these repeated contacts, only those of the manifold with the deepest
// contact are kept, so that the contact of a vertex or an edge is not counted several times (in the penalty force with
// SMC, in the constraints with NSC). All contacts of one manifold are kept: they are distinct points of one contact.
// Contacts with different normals are also kept: in a concave fold of the mesh, the faces on the two sides of an edge
// can both be in contact near it.
static bool CollectMeshFeatureContact(const ChCollisionInfo& cinfo,
                                      const cbtPersistentManifold* manifold,
                                      const cbtCollisionObject* objA,
                                      bool compoundA,
                                      int indexA,
                                      const cbtCollisionObject* objB,
                                      bool compoundB,
                                      int indexB,
                                      MeshFeatureContacts& mesh_contacts) {
    std::array<const void*, 3> featureA;
    std::array<const void*, 3> featureB;
    MeshContact typeA = MeshFeature(cinfo.shapeA, cinfo.modelA, objA, compoundA, indexA, cinfo.vpA, cinfo.vN, featureA);
    MeshContact typeB = MeshFeature(cinfo.shapeB, cinfo.modelB, objB, compoundB, indexB, cinfo.vpB, -cinfo.vN, featureB);
    if (typeA == MeshContact::REDUNDANT || typeB == MeshContact::REDUNDANT)
        return true;
    bool meshA = (typeA == MeshContact::FEATURE);
    bool meshB = (typeB == MeshContact::FEATURE);
    if (!meshA && !meshB)
        return false;

    // Objects other than a mesh vertex or edge are identified by their collision shape and model
    if (!meshA)
        featureA = {cinfo.shapeA, cinfo.modelA, nullptr};
    if (!meshB)
        featureB = {cinfo.shapeB, cinfo.modelB, nullptr};
    ChVector3d normal = cinfo.vN;
    if (featureA > featureB) {
        std::swap(featureA, featureB);
        normal = -normal;
    }
    auto& groups = mesh_contacts.features[{featureA[0], featureA[1], featureA[2], featureB[0], featureB[1], featureB[2]}];

    // Repeated contacts of a vertex or edge have the same normal (up to the accuracy of the narrow phase)
    const double cos_tol = 1 - 5e-5;  // normals within 0.01 rad
    size_t id = mesh_contacts.contacts.size();
    auto group = std::find_if(groups.begin(), groups.end(), [&](const MeshFeatureContacts::Group& g) { return g.normal.Dot(normal) > cos_tol; });
    if (group == groups.end()) {
        groups.push_back({manifold, normal, cinfo.distance, {id}});
    } else if (group->manifold == manifold) {
        group->contacts.push_back(id);
        group->distance = std::min(group->distance, cinfo.distance);
    } else if (cinfo.distance < group->distance) {
        for (auto i : group->contacts)
            mesh_contacts.active[i] = false;
        *group = {manifold, normal, cinfo.distance, {id}};
    } else {
        return true;
    }
    mesh_contacts.contacts.push_back(cinfo);
    mesh_contacts.active.push_back(true);
    return true;
}

void ChCollisionSystemBullet::ReportContacts(ChContactContainer* contact_container) {
    // This should remove all old contacts (or at least rewind the index)
    contact_container->BeginAddContact();

    // Bullet does not provide the radius of curvature at a contact point. It is obtained from the geometry of the
    // shapes in contact where it is defined (spheres, capsules, ellipsoids, cylinders, faces and edges of boxes),
    // otherwise the default value is used (SMC only).
    ChCollisionInfo cinfo;

    // Contacts at mesh vertices and edges, added after all other contacts, once per vertex or edge
    MeshFeatureContacts mesh_contacts;

    int numManifolds = bt_collision_world->getDispatcher()->getNumManifolds();
    for (int i = 0; i < numManifolds; i++) {
        cbtPersistentManifold* contactManifold = bt_collision_world->getDispatcher()->getManifoldByIndexInternal(i);
        const cbtCollisionObject* objA = contactManifold->getBody0();
        const cbtCollisionObject* objB = contactManifold->getBody1();
        contactManifold->refreshContactPoints(objA->getWorldTransform(), objB->getWorldTransform());

        auto bt_modelA = static_cast<ChCollisionModelBullet*>(objA->getUserPointer());
        auto bt_modelB = static_cast<ChCollisionModelBullet*>(objB->getUserPointer());

        cinfo.modelA = bt_modelA->model;
        cinfo.modelB = bt_modelB->model;

        double envelopeA = cinfo.modelA->GetEnvelope();
        double envelopeB = cinfo.modelB->GetEnvelope();

        double marginA = cinfo.modelA->GetSafeMargin();
        double marginB = cinfo.modelB->GetSafeMargin();

        // Execute custom broadphase callback, if any
        bool do_narrow_contactgeneration = true;
        if (broad_callback)
            do_narrow_contactgeneration = broad_callback->OnBroadphase(cinfo.modelA, cinfo.modelB);

        if (do_narrow_contactgeneration) {
            int numContacts = contactManifold->getNumContacts();
            // std::cout << "numContacts=" << numContacts << std::endl;
            for (int j = 0; j < numContacts; j++) {
                cbtManifoldPoint& pt = contactManifold->getContactPoint(j);

                // Discard "too far" constraints (the Bullet engine also has its threshold)
                if (pt.getDistance() < marginA + marginB) {
                    cbtVector3 ptA = pt.getPositionWorldOnA();
                    cbtVector3 ptB = pt.getPositionWorldOnB();

                    cinfo.vpA.Set(ptA.getX(), ptA.getY(), ptA.getZ());
                    cinfo.vpB.Set(ptB.getX(), ptB.getY(), ptB.getZ());

                    cinfo.vN.Set(-pt.m_normalWorldOnB.getX(), -pt.m_normalWorldOnB.getY(), -pt.m_normalWorldOnB.getZ());
                    cinfo.vN.Normalize();

                    double ptdist = pt.getDistance();

                    cinfo.vpA = cinfo.vpA - cinfo.vN * envelopeA;
                    cinfo.vpB = cinfo.vpB + cinfo.vN * envelopeB;
                    cinfo.distance = ptdist + envelopeA + envelopeB;

                    cinfo.reaction_cache = pt.reactions_cache;

                    bool compoundA = (objA->getCollisionShape()->getShapeType() == COMPOUND_SHAPE_PROXYTYPE);
                    bool compoundB = (objB->getCollisionShape()->getShapeType() == COMPOUND_SHAPE_PROXYTYPE);

                    int indexA = compoundA ? pt.m_index0 : 0;
                    int indexB = compoundB ? pt.m_index1 : 0;

                    cinfo.shapeA = bt_modelA->m_shapes[indexA]->ch_shape.get();
                    cinfo.shapeB = bt_modelB->m_shapes[indexB]->ch_shape.get();

                    // Effective radius of curvature, 1 / R = 1 / R_A + 1 / R_B
                    double radA = CurvatureRadius(cinfo.shapeA, ShapeNormal(objA, compoundA, indexA, cinfo.vN));
                    double radB = CurvatureRadius(cinfo.shapeB, ShapeNormal(objB, compoundB, indexB, -cinfo.vN));
                    if (radA > 0 && radB > 0 && (std::isfinite(radA) || std::isfinite(radB)))
                        cinfo.eff_radius = 1 / (1 / radA + 1 / radB);
                    else
                        cinfo.eff_radius = ChCollisionInfo::GetDefaultEffectiveCurvatureRadius();

                    // Execute some user custom callback, if any
                    bool add_contact = true;
                    if (this->narrow_callback)
                        add_contact = this->narrow_callback->OnNarrowphase(cinfo);

                    // Collect a contact at a mesh vertex or edge
                    if (add_contact && CollectMeshFeatureContact(cinfo, contactManifold, objA, compoundA, indexA, objB, compoundB, indexB, mesh_contacts))
                        add_contact = false;

                    // Add to contact container
                    if (add_contact) {
                        ////std::cout << " add indexA=" << indexA << " indexB=" << indexB << std::endl;
                        ////std::cout << "     typeA=" << cinfo.shapeA->m_type << " typeB=" <<
                        /// cinfo.shapeB->m_type << std::endl;

                        contact_container->AddContact(cinfo);
                    }
                }
            }
        }

        // Uncomment this line to remove all points
        ////contactManifold->clearManifold();
    }

    // Add the contacts at mesh vertices and edges, without their repetitions
    for (size_t i = 0; i < mesh_contacts.contacts.size(); i++) {
        if (mesh_contacts.active[i])
            contact_container->AddContact(mesh_contacts.contacts[i]);
    }

    contact_container->EndAddContact();
}

void ChCollisionSystemBullet::ReportProximities(ChProximityContainer* proximity_container) {
    proximity_container->BeginAddProximities();

    int numPairs = bt_collision_world->getBroadphase()->getOverlappingPairCache()->getNumOverlappingPairs();
    for (int i = 0; i < numPairs; i++) {
        cbtBroadphasePair mp = bt_collision_world->getBroadphase()->getOverlappingPairCache()->getOverlappingPairArray().at(i);

        cbtCollisionObject* objA = static_cast<cbtCollisionObject*>(mp.m_pProxy0->m_clientObject);
        cbtCollisionObject* objB = static_cast<cbtCollisionObject*>(mp.m_pProxy1->m_clientObject);

        auto bt_modelA = static_cast<ChCollisionModelBullet*>(objA->getUserPointer());
        auto bt_modelB = static_cast<ChCollisionModelBullet*>(objB->getUserPointer());

        ChCollisionModel* modelA = bt_modelA->model;
        ChCollisionModel* modelB = bt_modelB->model;

        // Add to proximity container
        proximity_container->AddProximity(modelA, modelB);
    }
    proximity_container->EndAddProximities();
}

bool ChCollisionSystemBullet::RayHit(const ChVector3d& from, const ChVector3d& to, ChRayhitResult& result) const {
    return RayHit(from, to, result, cbtBroadphaseProxy::DefaultFilter, cbtBroadphaseProxy::AllFilter);
}

bool ChCollisionSystemBullet::RayHit(const ChVector3d& from, const ChVector3d& to, ChRayhitResult& result, short int filter_group, short int filter_mask) const {
    cbtVector3 btfrom((cbtScalar)from.x(), (cbtScalar)from.y(), (cbtScalar)from.z());
    cbtVector3 btto((cbtScalar)to.x(), (cbtScalar)to.y(), (cbtScalar)to.z());

    cbtCollisionWorld::ClosestRayResultCallback rayCallback(btfrom, btto);
    rayCallback.m_collisionFilterGroup = filter_group;
    rayCallback.m_collisionFilterMask = filter_mask;

    this->bt_collision_world->rayTest(btfrom, btto, rayCallback);

    if (rayCallback.hasHit()) {
        auto bt_model = static_cast<ChCollisionModelBullet*>(rayCallback.m_collisionObject->getUserPointer());
        result.hitModel = bt_model->model;
        if (result.hitModel) {
            result.hit = true;
            result.abs_hitPoint.Set(rayCallback.m_hitPointWorld.x(), rayCallback.m_hitPointWorld.y(), rayCallback.m_hitPointWorld.z());
            result.abs_hitNormal.Set(rayCallback.m_hitNormalWorld.x(), rayCallback.m_hitNormalWorld.y(), rayCallback.m_hitNormalWorld.z());
            result.abs_hitNormal.Normalize();
            result.dist_factor = rayCallback.m_closestHitFraction;
            result.abs_hitPoint = result.abs_hitPoint - result.abs_hitNormal * result.hitModel->GetEnvelope();
            return true;
        }
    }
    result.hit = false;
    return false;
}

bool ChCollisionSystemBullet::RayHit(const ChVector3d& from, const ChVector3d& to, ChCollisionModel* model, ChRayhitResult& result) const {
    return RayHit(from, to, model, result, cbtBroadphaseProxy::DefaultFilter, cbtBroadphaseProxy::AllFilter);
}

bool ChCollisionSystemBullet::RayHit(const ChVector3d& from, const ChVector3d& to, ChCollisionModel* model, ChRayhitResult& result, short int filter_group, short int filter_mask)
    const {
    cbtVector3 btfrom((cbtScalar)from.x(), (cbtScalar)from.y(), (cbtScalar)from.z());
    cbtVector3 btto((cbtScalar)to.x(), (cbtScalar)to.y(), (cbtScalar)to.z());

    cbtCollisionWorld::AllHitsRayResultCallback rayCallback(btfrom, btto);
    rayCallback.m_collisionFilterGroup = filter_group;
    rayCallback.m_collisionFilterMask = filter_mask;

    this->bt_collision_world->rayTest(btfrom, btto, rayCallback);

    // Find the closest hit result on the specified model (if any)
    int hit = -1;
    cbtScalar fraction = 1;
    for (int i = 0; i < rayCallback.m_collisionObjects.size(); ++i) {
        auto bt_model = static_cast<ChCollisionModelBullet*>(rayCallback.m_collisionObjects[i]->getUserPointer());
        if (bt_model->model == model && rayCallback.m_hitFractions[i] < fraction) {
            hit = i;
            fraction = rayCallback.m_hitFractions[i];
        }
    }

    // Ray does not hit specified model
    if (hit == -1) {
        result.hit = false;
        return false;
    }

    // Return the closest hit on the specified model
    auto bt_model = static_cast<ChCollisionModelBullet*>(rayCallback.m_collisionObjects[hit]->getUserPointer());
    result.hit = true;
    result.hitModel = bt_model->model;
    result.abs_hitPoint.Set(rayCallback.m_hitPointWorld[hit].x(), rayCallback.m_hitPointWorld[hit].y(), rayCallback.m_hitPointWorld[hit].z());
    result.abs_hitNormal.Set(rayCallback.m_hitNormalWorld[hit].x(), rayCallback.m_hitNormalWorld[hit].y(), rayCallback.m_hitNormalWorld[hit].z());
    result.abs_hitNormal.Normalize();
    result.dist_factor = fraction;
    result.abs_hitPoint = result.abs_hitPoint - result.abs_hitNormal * result.hitModel->GetEnvelope();
    return true;
}

void ChCollisionSystemBullet::SetContactBreakingThreshold(double threshold) {
    gContactBreakingThreshold = (cbtScalar)threshold;
}

class ChDebugDrawer : public cbtIDebugDraw {
  public:
    explicit ChDebugDrawer(ChCollisionSystem::VisualizationCallback* vis) : m_debugMode(0), m_vis(vis) {}

    ~ChDebugDrawer() override {}

    void drawLine(const cbtVector3& from, const cbtVector3& to, const cbtVector3& color) override {
        m_vis->DrawLine(ChVector3d(from.x(), from.y(), from.z()), ChVector3d(to.x(), to.y(), to.z()), ChColor(color.x(), color.y(), color.z()));
    }

    void drawContactPoint(const cbtVector3& PointOnB, const cbtVector3& normalOnB, cbtScalar distance, int lifeTime, const cbtVector3& color) override {
        cbtVector3 from = PointOnB;
        cbtVector3 to = PointOnB + m_vis->GetNormalScale() * normalOnB;
        m_vis->DrawLine(ChVector3d(from.x(), from.y(), from.z()), ChVector3d(to.x(), to.y(), to.z()), ChColor(color.x(), color.y(), color.z()));
    }

    void reportErrorWarning(const char* warningString) override {}
    void draw3dText(const cbtVector3& location, const char* textString) override {}

    void setDebugMode(int debugMode) override { m_debugMode |= debugMode; }

    int getDebugMode() const override { return m_debugMode; }

  private:
    int m_debugMode;
    ChCollisionSystem::VisualizationCallback* m_vis;
};

void ChCollisionSystemBullet::RegisterVisualizationCallback(std::shared_ptr<VisualizationCallback> callback) {
    ChCollisionSystem::RegisterVisualizationCallback(callback);

    m_debug_drawer = new ChDebugDrawer(vis_callback.get());
    m_debug_drawer->setDebugMode(cbtIDebugDraw::DBG_NoDebug);
    bt_collision_world->setDebugDrawer(m_debug_drawer);
}

void ChCollisionSystemBullet::Visualize(int flags) {
    if (!vis_callback || flags == VisualizationModes::VIS_None)
        return;

    if (flags & VisualizationModes::VIS_Shapes)
        m_debug_drawer->setDebugMode(cbtIDebugDraw::DBG_DrawWireframe);
    if (flags & VisualizationModes::VIS_Aabb)
        m_debug_drawer->setDebugMode(cbtIDebugDraw::DBG_DrawAabb);
    if (flags & VisualizationModes::VIS_Contacts)
        m_debug_drawer->setDebugMode(cbtIDebugDraw::DBG_DrawContactPoints);

    bt_collision_world->debugDrawWorld();
}

void ChCollisionSystemBullet::ArchiveOut(ChArchiveOut& archive_out) {
    // version number
    archive_out.VersionWrite<ChCollisionSystemBullet>();
    // serialize parent class
    ChCollisionSystem::ArchiveOut(archive_out);
}

void ChCollisionSystemBullet::ArchiveIn(ChArchiveIn& archive_in) {
    // version number
    /*int version =*/archive_in.VersionRead<ChCollisionSystemBullet>();
    // deserialize parent class
    ChCollisionSystem::ArchiveIn(archive_in);
}

}  // end namespace chrono
