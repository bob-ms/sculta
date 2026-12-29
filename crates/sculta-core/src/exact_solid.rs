//! Solids whose distance has a closed form, remembered by the meshes that tessellate them: spheres
//! (ellipsoids once scaled), round sweeps, unions of those, and smooth blends of those.
//! [`crate::smooth_blend`] measures such a step directly instead of searching its triangles, so
//! a blend used as a step of another blend is measured as the field it was meshed from.

use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::sdf_blend::{combine_sdf, SdfMesh, SmoothBoolOp};
use std::sync::Arc;

/// An exact description of the solid a mesh tessellates. Attached with
/// [`PolyMesh::set_exact_solid`].
#[derive(Debug, Clone)]
pub enum ExactSolid {
    Ellipsoid(Ellipsoid),
    Tube(Tube),
    Union(Vec<Arc<ExactSolid>>),
    /// A smooth blend: the field `smooth_blend` meshed, not the distance to its mesh. Off the
    /// surface its value is the chain of smooth mins, which a step blending it into something
    /// else needs: measured from its triangles instead, two lobes blended across a gap lose
    /// their pull on what they are blended into.
    Blend(Blend),
    /// A step of a blend that the blend measured by its triangles. It is only made inside a
    /// [`Blend`], so that the blend's field is the one it meshed even when a step is no exact solid.
    Facets(Facets),
}

/// A mesh measured by its triangles.
#[derive(Clone)]
pub struct Facets {
    mesh: Arc<SdfMesh>,
}

impl Facets {
    pub(crate) fn new(mesh: Arc<SdfMesh>) -> Self {
        Self { mesh }
    }
}

impl std::fmt::Debug for Facets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Facets").field("bounds", &self.mesh.bounds).finish()
    }
}

/// A chain of smooth booleans over exact solids, evaluated as one field.
#[derive(Debug, Clone)]
pub struct Blend {
    base: Arc<ExactSolid>,
    steps: Vec<BlendPart>,
    /// The signed distance is at least `|p - centre| - radius` everywhere.
    centre: Vec3,
    radius: f64,
}

#[derive(Debug, Clone)]
struct BlendPart {
    op: SmoothBoolOp,
    solid: Arc<ExactSolid>,
    /// Width of the blend band, as in `smooth_blend`'s operands (twice the radius).
    k: f64,
    centre: Vec3,
    radius: f64,
}

impl Blend {
    /// `base` blended with each `(op, solid, k)` in order, as `smooth_blend` evaluates its chain.
    pub fn new(base: Arc<ExactSolid>, steps: Vec<(SmoothBoolOp, Arc<ExactSolid>, f64)>) -> Self {
        let steps: Vec<BlendPart> = steps
            .into_iter()
            .map(|(op, solid, k)| {
                let (centre, radius) = solid.ball();
                BlendPart { op, solid, k, centre, radius }
            })
            .collect();
        // Only unions grow the solid, and each smooth min lowers the field by at most k / 4.
        let mut balls = vec![base.ball()];
        let mut bulge = 0.0;
        for s in &steps {
            if s.op == SmoothBoolOp::Union {
                balls.push((s.centre, s.radius));
                bulge += 0.25 * s.k;
            }
        }
        let (centre, radius) = enclose(&balls);
        Self { base, steps, centre, radius: radius + bulge }
    }

    fn signed_dist(&self, p: Vec3) -> f64 {
        let mut value = self.base.signed_dist(p);
        for s in &self.steps {
            // A step a whole band away from the solid so far leaves it as it is.
            let least = (p - s.centre).len() - s.radius;
            let idle = match s.op {
                SmoothBoolOp::Union => least - value >= s.k,
                SmoothBoolOp::Difference => least + value >= s.k,
                SmoothBoolOp::Intersection => false,
            };
            if !idle {
                value = combine_sdf(value, s.solid.signed_dist(p), s.op, s.k);
            }
        }
        value
    }

    /// Only maps that keep distances in proportion (rotations, reflections, uniform scales),
    /// which scale the field and its blend widths alike.
    fn mapped(&self, f: &dyn Fn(Vec3) -> Vec3) -> Option<Self> {
        let s = similarity_scale(f)?;
        let steps = self
            .steps
            .iter()
            .map(|b| Some((b.op, Arc::new(b.solid.mapped(f)?), b.k * s)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self::new(Arc::new(self.base.mapped(f)?), steps))
    }
}

/// The scale of `f` when it is a similarity: a turn or reflection, a uniform scale and a move.
fn similarity_scale(f: &dyn Fn(Vec3) -> Vec3) -> Option<f64> {
    let o = f(Vec3::ZERO);
    let [x, y, z] = [Vec3::X, Vec3::Y, Vec3::Z].map(|a| f(a) - o);
    let s = x.len();
    let tol = 1e-9 * s * s;
    let similar = [y.len_sq() - s * s, z.len_sq() - s * s, x.dot(y), y.dot(z), z.dot(x)]
        .into_iter()
        .all(|e| e.abs() <= tol);
    (similar && s.is_finite() && s > 0.0).then_some(s)
}

/// A ball holding every ball in `balls` (not the smallest one).
fn enclose(balls: &[(Vec3, f64)]) -> (Vec3, f64) {
    let mut lo = Vec3::splat(f64::INFINITY);
    let mut hi = Vec3::splat(f64::NEG_INFINITY);
    for &(c, r) in balls {
        lo = lo.min(c - Vec3::splat(r));
        hi = hi.max(c + Vec3::splat(r));
    }
    let centre = (lo + hi) * 0.5;
    let radius = balls.iter().fold(0.0f64, |m, &(c, r)| m.max((c - centre).len() + r));
    (centre, radius)
}

impl ExactSolid {
    /// The union of the solids `meshes` tessellate, when each of them has one.
    pub fn union_of<'a>(meshes: impl IntoIterator<Item = &'a PolyMesh>) -> Option<Self> {
        meshes
            .into_iter()
            .map(|m| m.exact_solid().cloned())
            .collect::<Option<Vec<_>>>()
            .map(Self::Union)
    }

    pub fn sphere(centre: Vec3, radius: f64) -> Self {
        Self::Ellipsoid(Ellipsoid {
            centre,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            radii: [radius; 3],
        })
    }

    /// The solid swept by a circle through the `(centre, radius)` nodes, perpendicular to the
    /// path, with a flat disc at each end. A `closed` path joins its last node to its first.
    pub fn tube(mut nodes: Vec<(Vec3, f64)>, closed: bool) -> Self {
        if closed {
            nodes.extend(nodes.first().copied());
        }
        Self::Tube(Tube::new(nodes, closed))
    }

    /// Signed distance, negative inside. Exact outside and on the surface; where the parts of a
    /// union overlap, the depth inside may be underestimated.
    pub fn signed_dist(&self, p: Vec3) -> f64 {
        match self {
            Self::Ellipsoid(e) => e.signed_dist(p),
            Self::Tube(t) => t.signed_dist(p),
            Self::Union(parts) => parts
                .iter()
                .fold(f64::INFINITY, |d, s| d.min(s.signed_dist(p))),
            Self::Blend(b) => b.signed_dist(p),
            Self::Facets(f) => f.mesh.signed_dist(p),
        }
    }

    /// A ball such that the signed distance is at least `|p - centre| - radius` everywhere.
    fn ball(&self) -> (Vec3, f64) {
        match self {
            Self::Ellipsoid(e) => (e.centre, e.radii.into_iter().fold(0.0, f64::max)),
            Self::Tube(t) => enclose(&t.frustums.iter().map(|f| (f.middle, f.bound)).collect::<Vec<_>>()),
            Self::Union(parts) => enclose(&parts.iter().map(|s| s.ball()).collect::<Vec<_>>()),
            Self::Blend(b) => (b.centre, b.radius),
            Self::Facets(f) => {
                let b = &f.mesh.bounds;
                (b.center(), (b.max - b.min).len() * 0.5)
            }
        }
    }

    /// The image under the affine map `f`, when it is still a solid of these kinds.
    pub(crate) fn mapped(&self, f: &dyn Fn(Vec3) -> Vec3) -> Option<Self> {
        match self {
            Self::Ellipsoid(e) => e.mapped(f).map(Self::Ellipsoid),
            Self::Tube(t) => t.mapped(f).map(Self::Tube),
            Self::Union(parts) => parts
                .iter()
                .map(|s| s.mapped(f).map(Arc::new))
                .collect::<Option<Vec<_>>>()
                .map(Self::Union),
            Self::Blend(b) => b.mapped(f).map(Self::Blend),
            // Its triangles stay where they were measured.
            Self::Facets(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Ellipsoid {
    centre: Vec3,
    /// Unit principal axes.
    axes: [Vec3; 3],
    radii: [f64; 3],
}

impl Ellipsoid {
    fn mapped(&self, f: &dyn Fn(Vec3) -> Vec3) -> Option<Self> {
        let centre = f(self.centre);
        let [a, b, c] =
            [0, 1, 2].map(|i| f(self.centre + self.axes[i] * self.radii[i]) - centre);
        // The principal axes of the image are the eigenvectors of M Mᵀ, M = [a b c].
        let outer = |v: Vec3| [v.x, v.y, v.z];
        let mut m = [[0.0; 3]; 3];
        for v in [a, b, c].map(outer) {
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += v[i] * v[j];
                }
            }
        }
        let (values, axes) = eigen_symmetric(m);
        let radii = values.map(|v| v.max(0.0).sqrt());
        let widest = radii.into_iter().fold(0.0, f64::max);
        radii
            .into_iter()
            .all(|r| r.is_finite() && r > widest * 1e-6)
            .then_some(Self {
                centre,
                axes,
                radii,
            })
    }

    /// The nearest surface point is `r² l / (r² + t)` in the ellipsoid's own frame, with `t` the
    /// root of `|r l / (r² + t)| = 1`, found by Newton's method from the left of it.
    fn signed_dist(&self, p: Vec3) -> f64 {
        let q = p - self.centre;
        let l = self.axes.map(|a| q.dot(a));
        let r = self.radii;
        let tiny = 1e-6 * r[0].max(r[1]).max(r[2]);
        let ra = [0, 1, 2].map(|i| r[i] * l[i].abs().max(tiny));
        let mut t = (0..3).fold(f64::NEG_INFINITY, |t, i| t.max(ra[i] - r[i] * r[i]));
        // Few steps as a rule; a point near a symmetry plane starts beside a pole and needs more.
        for _ in 0..64 {
            let mut sum = 0.0;
            let mut slope = 0.0;
            for i in 0..3 {
                let q = r[i] * r[i] + t;
                let v = (ra[i] / q) * (ra[i] / q);
                sum += v;
                slope += v / q;
            }
            let excess = sum.sqrt() - 1.0;
            if excess <= 1e-10 {
                break;
            }
            t += excess * sum / slope;
        }
        let mut u = [0, 1, 2].map(|i| (ra[i] / (r[i] * r[i] + t)).copysign(l[i]));
        let len = (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt();
        u = u.map(|v| v / len);
        let n = [0, 1, 2].map(|i| u[i] / r[i]);
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        (0..3).map(|i| (l[i] - u[i] * r[i]) * n[i]).sum::<f64>() / len
    }
}

/// The radius of a sweep profile whose points all lie on one circle about the origin.
pub(crate) fn circle_radius(profile: &[(f64, f64)]) -> Option<f64> {
    let radius = profile.first().map(|&(x, y)| x.hypot(y))?;
    profile
        .iter()
        .all(|&(x, y)| (x.hypot(y) - radius).abs() <= radius * 1e-9)
        .then_some(radius)
}

/// Eigenvalues and unit eigenvectors of a symmetric 3x3 matrix, by Jacobi rotations.
fn eigen_symmetric(mut m: [[f64; 3]; 3]) -> ([f64; 3], [Vec3; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if m[p][q].abs() <= 1e-15 * (m[p][p].abs() + m[q][q].abs()) {
                continue;
            }
            let theta = (m[q][q] - m[p][p]) / (2.0 * m[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for row in &mut m {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
            for k in 0..3 {
                (m[p][k], m[q][k]) = (c * m[p][k] - s * m[q][k], s * m[p][k] + c * m[q][k]);
            }
            for row in &mut v {
                (row[p], row[q]) = (c * row[p] - s * row[q], s * row[p] + c * row[q]);
            }
        }
    }
    (
        [m[0][0], m[1][1], m[2][2]],
        [0, 1, 2].map(|i| Vec3::new(v[0][i], v[1][i], v[2][i])),
    )
}

/// How far past a frustum's outline still counts as inside it, as a part of the edge's length.
const JOINT_SLACK: f64 = 1e-9;

/// A chain of cone frustums that meet in the plane halving each bend, as the sweep's mitred
/// rings do.
#[derive(Debug, Clone)]
pub struct Tube {
    nodes: Vec<(Vec3, f64)>,
    closed: bool,
    frustums: Vec<Frustum>,
}

#[derive(Debug, Clone)]
struct Frustum {
    base: Vec3,
    axis: Vec3,
    length: f64,
    r0: f64,
    r1: f64,
    /// Where each cut lies along the axis: at `-q·lean` for a point `q` off the axis.
    lean0: Vec3,
    lean1: Vec3,
    /// Whether each cut is an end of the tube rather than a joint.
    cap0: bool,
    cap1: bool,
    /// A ball about the whole frustum, to skip it from afar.
    middle: Vec3,
    bound: f64,
}

impl Tube {
    fn new(mut nodes: Vec<(Vec3, f64)>, closed: bool) -> Self {
        nodes.dedup_by(|a, b| (a.0 - b.0).len_sq() == 0.0);
        let dirs: Vec<Vec3> = nodes
            .windows(2)
            .map(|w| (w[1].0 - w[0].0).normalized())
            .collect();
        let count = dirs.len();
        let frustums = (0..count)
            .map(|i| {
                let [(a, r0), (b, r1)] = [nodes[i], nodes[i + 1]];
                let axis = dirs[i];
                let before = (closed || i > 0).then(|| dirs[(i + count - 1) % count]);
                let after = (closed || i + 1 < count).then(|| dirs[(i + 1) % count]);
                // The part of the cut's normal across the axis, over the part along it.
                let lean = |other: Option<Vec3>| {
                    let normal = other.map_or(axis, |d| (d + axis).normalized());
                    let along = normal.dot(axis);
                    (normal - axis * along) * (1.0 / along)
                };
                let (lean0, lean1) = (lean(before), lean(after));
                let length = (b - a).len();
                let widest = r0.max(r1);
                let overhang = widest * lean0.len().max(lean1.len());
                Frustum {
                    base: a,
                    axis,
                    length,
                    r0,
                    r1,
                    lean0,
                    lean1,
                    cap0: before.is_none(),
                    cap1: after.is_none(),
                    middle: (a + b) * 0.5,
                    bound: (0.5 * length + overhang).hypot(widest),
                }
            })
            .collect();
        Self {
            nodes,
            closed,
            frustums,
        }
    }

    /// Only maps that keep circles circles: rotations, reflections and uniform scales.
    fn mapped(&self, f: &dyn Fn(Vec3) -> Vec3) -> Option<Self> {
        similarity_scale(f).map(|s| {
            let nodes = self.nodes.iter().map(|&(p, r)| (f(p), r * s)).collect();
            Self::new(nodes, self.closed)
        })
    }

    fn signed_dist(&self, p: Vec3) -> f64 {
        let mut nearest = f64::INFINITY;
        let mut inside = false;
        for s in &self.frustums {
            let reach = nearest + s.bound;
            // A frustum holding `p` has it within its ball, so it is never skipped unless the
            // surface found so far is already nearer than anything it could add.
            if (p - s.middle).len_sq() >= reach * reach && (p - s.middle).len_sq() > s.bound * s.bound
            {
                continue;
            }
            let (within, distance) = s.measure(p);
            inside |= within;
            nearest = nearest.min(distance);
        }
        if inside {
            -nearest
        } else {
            nearest
        }
    }
}

impl Frustum {
    /// Whether `p` lies between the cuts and under the side, and its distance to the part of that
    /// outline the tube's surface takes: the side, and a cut that is an end of the tube. A joint
    /// is inside the solid, so nothing is measured to it.
    fn measure(&self, p: Vec3) -> (bool, f64) {
        let q = p - self.base;
        let x = q.dot(self.axis);
        let off = q - self.axis * x;
        let y = off.len();
        // Each rim leans with its cut, as far as the side of the axis `p` is on.
        let lean = |lean: Vec3, r: f64| if y > 0.0 { -off.dot(lean) / y * r } else { 0.0 };
        let rim0 = (lean(self.lean0, self.r0), self.r0);
        let rim1 = (self.length + lean(self.lean1, self.r1), self.r1);
        let edges = [
            (((0.0, 0.0), rim0), self.cap0),
            ((rim0, rim1), true),
            ((rim1, (self.length, 0.0)), self.cap1),
        ];
        let mut distance = f64::INFINITY;
        let mut inside = true;
        for (((ax, ay), (bx, by)), surface) in edges {
            let (ex, ey) = (bx - ax, by - ay);
            let len_sq = ex * ex + ey * ey;
            if len_sq == 0.0 {
                continue;
            }
            let (px, py) = (x - ax, y - ay);
            // A hair of slack, so that no point of a joint falls between its two frustums.
            inside &= ex * py - ey * px <= JOINT_SLACK * len_sq;
            if surface {
                let t = ((px * ex + py * ey) / len_sq).clamp(0.0, 1.0);
                distance = distance.min((px - t * ex).hypot(py - t * ey));
            }
        }
        (inside, distance)
    }
}

impl PolyMesh {
    /// Remember that this mesh tessellates `solid`. Any later edit of its geometry voids this,
    /// except the moves, turns and scales that carry the solid along.
    pub fn set_exact_solid(&mut self, solid: ExactSolid) {
        self.exact = Some((Arc::new(solid), self.geometry_fingerprint()));
    }

    pub fn exact_solid(&self) -> Option<&Arc<ExactSolid>> {
        let (solid, fingerprint) = self.exact.as_ref()?;
        (*fingerprint == self.geometry_fingerprint()).then_some(solid)
    }

    /// Re-attach `solid`, taken before the geometry was mapped by `f`, as its image.
    pub(crate) fn map_exact_solid(
        &mut self,
        solid: Option<Arc<ExactSolid>>,
        f: impl Fn(Vec3) -> Vec3,
    ) {
        self.exact = None;
        if let Some(image) = solid.and_then(|s| s.mapped(&f)) {
            self.set_exact_solid(image);
        }
    }

    /// Whether every face of this mesh lies within `tol` of `solid`, as far as face centres tell.
    pub(crate) fn follows(&self, solid: &ExactSolid, face: usize, tol: f64) -> bool {
        let verts = &self.faces[face].verts;
        let centre = verts.iter().fold(Vec3::ZERO, |s, &v| s + self.verts[v])
            * (1.0 / verts.len() as f64);
        solid.signed_dist(centre).abs() <= tol
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, what: &str) {
        assert!((a - b).abs() < 1e-9, "{what}: {a} != {b}");
    }

    #[test]
    fn an_ellipsoid_measures_to_its_nearest_point() {
        let e = ExactSolid::sphere(Vec3::ZERO, 1.0)
            .mapped(&|p| Vec3::new(3.0 * p.x, 2.0 * p.y, p.z) + Vec3::new(1.0, 0.0, 0.0))
            .unwrap();
        // Along an axis the nearest point is the end of that axis, seen from outside.
        close(e.signed_dist(Vec3::new(6.0, 0.0, 0.0)), 2.0, "long axis");
        close(e.signed_dist(Vec3::new(1.0, 0.0, 4.0)), 3.0, "short axis");
        // From the centre it is the shortest radius.
        assert!((e.signed_dist(Vec3::new(1.0, 0.0, 0.0)) + 1.0).abs() < 1e-6);
        // Off axis: step out along the normal at a surface point and measure that step back.
        let s = Vec3::new(3.0 * 0.48, 2.0 * 0.6, 0.64);
        let n = Vec3::new(s.x / 9.0, s.y / 4.0, s.z).normalized();
        let at = s + Vec3::new(1.0, 0.0, 0.0);
        close(e.signed_dist(at + n * 0.7), 0.7, "outside");
        close(e.signed_dist(at - n * 0.1), -0.1, "inside");
    }

    #[test]
    fn a_surface_point_in_a_symmetry_plane_of_a_flat_ellipsoid_is_on_it() {
        let e = ExactSolid::sphere(Vec3::ZERO, 1.0)
            .mapped(&|p| Vec3::new(5.0 * p.x, 1.5 * p.y, 15.0 * p.z))
            .unwrap();
        let d = e.signed_dist(Vec3::new(5.0 * 0.15, 0.0, 15.0 * (1.0f64 - 0.0225).sqrt()));
        assert!(d.abs() < 1e-5, "{d}");
    }

    #[test]
    fn a_tube_measures_to_its_side_and_ends() {
        let path = [Vec3::ZERO, Vec3::new(4.0, 0.0, 0.0), Vec3::new(8.0, 0.0, 0.0)];
        let flat = ExactSolid::tube(path.map(|p| (p, 1.0)).to_vec(), false);
        close(flat.signed_dist(Vec3::new(2.0, 3.0, 0.0)), 2.0, "side");
        close(flat.signed_dist(Vec3::new(10.0, 0.0, 0.0)), 2.0, "flat end");
        close(flat.signed_dist(Vec3::new(4.0, 0.0, 0.0)), -1.0, "joint");
        // A right angle is a mitre: the outer corner is sharp.
        let bend = [Vec3::ZERO, Vec3::new(4.0, 0.0, 0.0), Vec3::new(4.0, 4.0, 0.0)];
        let bent = ExactSolid::tube(bend.map(|p| (p, 1.0)).to_vec(), false);
        close(bent.signed_dist(Vec3::new(4.7, -0.9, 0.0)), -0.1, "mitre");
        let cone = ExactSolid::tube(vec![(path[0], 1.0), (path[1], 4.0)], false);
        // The side runs from (0, 1) to (4, 4), with unit normal (-0.6, 0.8) about (2, 2.5).
        close(cone.signed_dist(Vec3::new(0.8, 4.1, 0.0)), 2.0, "taper");
    }

    #[test]
    fn only_a_similarity_keeps_a_tube_a_tube() {
        let tube = ExactSolid::tube(vec![(Vec3::ZERO, 0.5), (Vec3::X, 0.5)], false);
        let grown = tube.mapped(&|p| p * -2.0).unwrap();
        close(grown.signed_dist(Vec3::new(-1.0, 3.0, 0.0)), 2.0, "scaled");
        assert!(tube.mapped(&|p| Vec3::new(p.x, 2.0 * p.y, p.z)).is_none());
    }
}
