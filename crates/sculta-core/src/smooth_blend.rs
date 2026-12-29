//! N-ary smooth SDF blend (`smooth_blend`): a whole chain of smooth unions, cuts and
//! intersections evaluated as one distance field and meshed once.
//!
//! Chaining [`crate::sdf_blend::smooth_boolean`] re-meshes the intermediate solid at every step, so
//! each step softens the detail of the ones before it. Here only the final field is meshed, and
//! only near its surface: the field is 1-Lipschitz (each operand's distance is, and the smooth
//! min of two such fields is too), so an octree block whose centre is further from the surface
//! than its half-diagonal holds no surface and is skipped. The same bound drops the operands
//! that cannot affect a block, which keeps long chains cheap.

use crate::exact_solid::{Blend, ExactSolid, Facets};
use crate::fasthash::{map_with_capacity, FastMap};
use crate::invariants::MeshInvariants;
use crate::math::{Aabb, Vec3};
use crate::mesh::{Material, PolyMesh};
use crate::sdf_blend::{combine_sdf, SdfMesh, SmoothBoolOp, MANIFOLD_MASK};
use smallvec::smallvec;
use std::sync::Arc;

/// Cells along a side of the finest octree block.
const LEAF: u32 = 2;
/// Most cells along the longest axis of the solid.
const MAX_AXIS_CELLS: f64 = 1024.0;
/// Most grid nodes in the box around the surface (one byte each).
const MAX_NODES: usize = 1 << 28;
/// Cells along the longest axis when no voxel size is given.
const AUTO_AXIS_CELLS: f64 = 128.0;
/// How far, in cells, a mesh may stray from its exact solid and still be measured as that solid.
const EXACT_TOLERANCE_CELLS: f64 = 0.05;

/// One step of a smooth blend: combine the solid so far with `mesh`.
#[derive(Debug, Clone)]
pub struct BlendStep {
    pub op: SmoothBoolOp,
    pub mesh: Arc<PolyMesh>,
    /// Fillet radius, with the same meaning as in `smooth_boolean`.
    pub radius: f64,
    /// Only colour what lies inside `mesh`, over `colour_width`; the solid, `op` and `radius` are
    /// left alone. Later steps cover it.
    pub paint: bool,
}

/// What an operand's distance is measured to.
enum Shape {
    Triangles(Arc<SdfMesh>),
    Exact(Arc<ExactSolid>),
}

impl Shape {
    /// The exact solid of `mesh` when the mesh stays within `tol` of it, else its triangles. A
    /// blend's mesh is its own field's surface cut into cells, so that field is taken as it is.
    fn of(mesh: &PolyMesh, tol: f64) -> Result<Self, String> {
        if let Some(solid) = mesh.exact_solid() {
            if matches!(**solid, ExactSolid::Blend(_)) {
                return Ok(Self::Exact(Arc::clone(solid)));
            }
            let faces: Vec<usize> = (0..mesh.faces.len()).collect();
            if par_map(&faces, |&f| mesh.follows(solid, f, tol))
                .into_iter()
                .all(|near| near)
            {
                return Ok(Self::Exact(Arc::clone(solid)));
            }
        }
        SdfMesh::build(mesh).map(|m| Self::Triangles(Arc::new(m)))
    }

    fn signed_dist(&self, p: Vec3) -> f64 {
        match self {
            Self::Triangles(mesh) => mesh.signed_dist(p),
            Self::Exact(solid) => solid.signed_dist(p),
        }
    }

    fn unsigned_dist(&self, p: Vec3) -> f64 {
        match self {
            Self::Triangles(mesh) => mesh.unsigned_dist(p),
            Self::Exact(solid) => solid.signed_dist(p).abs(),
        }
    }
}

struct Operand {
    shape: Shape,
    op: SmoothBoolOp,
    /// Width of the blend band: `smin_poly` acts where the two distances differ by less.
    k: f64,
    /// Material of this operand's faces, when it brings one.
    mat: Option<u16>,
    paint: bool,
}

/// The blended field. Operand 0 is the base solid.
struct Field {
    operands: Vec<Operand>,
    /// Gap up to which an operand still counts near the surface though the blend ignores it,
    /// because its colour reaches there; `0.0` without colour mixing.
    colour_gap: f64,
}

impl Field {
    /// Field value at `p`, using only the operands in `active` (its first is the base).
    fn eval(&self, p: Vec3, active: &[u32]) -> f64 {
        let mut value = f64::INFINITY;
        for (i, &oi) in active.iter().enumerate() {
            let o = &self.operands[oi as usize];
            if o.paint {
                continue;
            }
            let d = o.shape.signed_dist(p);
            value = if i == 0 {
                d
            } else {
                combine_sdf(value, d, o.op, o.k)
            };
        }
        value
    }

    /// Field value at `p`, and the operands that can affect the field within `reach` of it.
    fn eval_pruned(&self, p: Vec3, active: &[u32], reach: f64) -> (f64, Vec<u32>) {
        let mut value = f64::INFINITY;
        let mut kept: Vec<u32> = Vec::with_capacity(active.len());
        for (i, &oi) in active.iter().enumerate() {
            let o = &self.operands[oi as usize];
            let d = o.shape.signed_dist(p);
            if i == 0 {
                value = d;
                kept.push(oi);
                continue;
            }
            if o.paint {
                if d <= self.colour_gap + reach {
                    kept.push(oi);
                }
                continue;
            }
            // Both distances move by at most `reach` in the block, so beyond this gap the blend
            // is a plain min or max with the same winner throughout.
            let decided = o.k.max(self.colour_gap) + 2.0 * reach;
            // How far the running solid wins over the operand; negative when the operand wins.
            let lead = match o.op {
                SmoothBoolOp::Union => d - value,
                SmoothBoolOp::Difference => d + value,
                SmoothBoolOp::Intersection => value - d,
            };
            if lead > decided {
                continue;
            }
            if -lead > decided && o.op != SmoothBoolOp::Difference {
                kept.clear();
                value = d;
            } else {
                value = combine_sdf(value, d, o.op, o.k);
            }
            kept.push(oi);
        }
        (value, kept)
    }

    fn nearest_mat(&self, p: Vec3, active: &[u32]) -> u16 {
        let mut best = (f64::INFINITY, 0u16);
        for &oi in active {
            let o = &self.operands[oi as usize];
            if o.paint {
                continue;
            }
            let d = o.shape.unsigned_dist(p);
            if d < best.0 {
                best = (d, o.mat.unwrap_or(0));
            }
        }
        best.1
    }

    /// Colour at `p`, carried along the chain with the field: a step's colour takes over from the
    /// solid so far across the `width` about where the two are equally near.
    fn mixed_colour(&self, p: Vec3, active: &[u32], width: f64, colours: &[[f32; 4]]) -> [f32; 4] {
        let mut value = f64::INFINITY;
        let mut colour = [1.0f32; 4];
        for (i, &oi) in active.iter().enumerate() {
            let o = &self.operands[oi as usize];
            let d = o.shape.signed_dist(p);
            let own = colours[oi as usize];
            if i == 0 {
                value = d;
                colour = own;
                continue;
            }
            let lead = match o.op {
                _ if o.paint => -d,
                SmoothBoolOp::Union => value - d,
                SmoothBoolOp::Difference => -d - value,
                SmoothBoolOp::Intersection => d - value,
            };
            let t = (0.5 + lead / width).clamp(0.0, 1.0);
            let t = (t * t * (3.0 - 2.0 * t)) as f32;
            for (c, o) in colour.iter_mut().zip(own) {
                *c += t * (o - *c);
            }
            if !o.paint {
                value = combine_sdf(value, d, o.op, o.k);
            }
        }
        [colour[0], colour[1], colour[2], 1.0]
    }
}

/// Whether two materials look alike apart from their colour.
fn same_finish(a: &Material, b: &Material) -> bool {
    a.color[3] == b.color[3]
        && a.metallic == b.metallic
        && a.roughness == b.roughness
        && a.emissive == b.emissive
        && a.emissive_strength == b.emissive_strength
        && a.transmission == b.transmission
        && a.ior == b.ior
        && a.double_sided == b.double_sided
        && [a, b]
            .iter()
            .all(|m| m.base_color_tex.is_none() && m.emissive_tex.is_none())
}

struct Block {
    at: [u32; 3],
    active: Arc<[u32]>,
}

enum Classified {
    Outside,
    Inside,
    Surface(Arc<[u32]>),
}

/// `f` over `items` in order, on every core where threads exist.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = if cfg!(target_arch = "wasm32") {
        1
    } else {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(16))
    };
    if threads == 1 || items.len() < 256 {
        return items.iter().map(f).collect();
    }
    // Small chunks taken in turn: the cost per item varies a lot over the surface.
    let chunk = (items.len() / (threads * 16)).max(16);
    let chunks: Vec<&[T]> = items.chunks(chunk).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, Vec<R>)> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(c) = chunks.get(i) else { break };
                        done.push((i, c.iter().map(&f).collect::<Vec<R>>()));
                    }
                    done
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|w| match w.join() {
                Ok(done) => done,
                Err(panic) => std::panic::resume_unwind(panic),
            })
            .collect()
    });
    parts.sort_unstable_by_key(|&(i, _)| i);
    parts.into_iter().flat_map(|(_, r)| r).collect()
}

/// Nodes of a box of the lattice, one byte each (1 = inside the solid).
struct SignGrid {
    min: [u32; 3],
    n: [usize; 3],
    inside: Vec<u8>,
}

impl SignGrid {
    #[inline]
    fn id(&self, at: [u32; 3]) -> usize {
        let [x, y, z] = [0, 1, 2].map(|a| (at[a] - self.min[a]) as usize);
        (z * self.n[1] + y) * self.n[0] + x
    }

    /// Offset of cube corner `bit` (bit 0 = +x, 1 = +y, 2 = +z) from a cell's low node.
    #[inline]
    fn corner(&self, bit: usize) -> usize {
        (bit & 1) + ((bit >> 1) & 1) * self.n[0] + (bit >> 2) * self.n[0] * self.n[1]
    }

    #[inline]
    fn mask(&self, cell: usize) -> u8 {
        (0..8).fold(0, |m, b| m | (self.inside[cell + self.corner(b)] << b))
    }

    /// Whether a node may be turned inside without the surface reaching the edge of the box.
    fn interior(&self, node: usize) -> bool {
        let x = node % self.n[0];
        let y = node / self.n[0] % self.n[1];
        let z = node / (self.n[0] * self.n[1]);
        [x, y, z]
            .iter()
            .zip(self.n)
            .all(|(&v, n)| v >= 1 && v + 2 <= n)
    }
}

/// Blend `base` with every step in order and mesh the result once.
///
/// - `voxel_size`: grid spacing of the mesh; `0.0` uses 1/128 of the longest axis. A size too
///   fine for the grid or for `max_faces` (`0` = no limit) is an error, never coarsened silently.
///   The grid covers what the steps can leave, so an intersection with a small box allows finer cells.
/// - `colour_width`: distance over which the steps' colours run into each other, written as
///   per-corner colours. `0.0` gives each face the material of its nearest step, so a border
///   between two colours follows the cells in steps.
/// - Returns a watertight, zero-non-manifold `PolyMesh`.
///
/// # Errors
/// Returns an error if a radius, `voxel_size` or `colour_width` is negative or not finite, a mesh is empty, the
/// grid or face budget is exceeded, or the blend leaves nothing solid.
pub fn smooth_blend(
    base: &PolyMesh,
    steps: &[BlendStep],
    voxel_size: f64,
    colour_width: f64,
    max_faces: usize,
    op_id: u32,
) -> Result<PolyMesh, String> {
    if !colour_width.is_finite() || colour_width < 0.0 {
        return Err(format!(
            "smooth blend: color_width must be finite and >= 0 (got {colour_width})"
        ));
    }
    if !voxel_size.is_finite() || voxel_size < 0.0 {
        return Err(format!(
            "smooth blend: voxel_size must be finite and >= 0 (got {voxel_size})"
        ));
    }
    let mut out = PolyMesh::new();
    out.smooth_angle_deg = base.smooth_angle_deg;
    out.weighted_normals = base.weighted_normals;

    if colour_width == 0.0 && steps.iter().any(|s| s.paint) {
        return Err("smooth blend: a paint step needs color_width > 0".into());
    }
    let all: Vec<_> = std::iter::once((SmoothBoolOp::Union, base, 0.0, false))
        .chain(steps.iter().map(|s| (s.op, &*s.mesh, s.radius, s.paint)))
        .collect();
    let mut bounds = Aabb::empty();
    let mut bulge = 0.0;
    for (i, &(op, mesh, radius, paint)) in all.iter().enumerate() {
        if !radius.is_finite() || radius < 0.0 {
            return Err(format!(
                "smooth blend: radius of step {i} must be finite and >= 0 (got {radius})"
            ));
        }
        if mesh.faces.is_empty() {
            return Err(match i {
                0 => "smooth blend: the base mesh is empty".to_string(),
                _ => format!("smooth blend: the mesh of step {i} is empty"),
            });
        }
        if op == SmoothBoolOp::Union && !paint {
            let own = mesh.aabb();
            bounds.min = bounds.min.min(own.min);
            bounds.max = bounds.max.max(own.max);
            bulge += radius * 0.5; // the most one smooth min adds
        }
        // Nothing is left outside an intersected mesh, so cutting a blend down to a small piece
        // of itself leaves a small grid, and allows the piece finer cells.
        if op == SmoothBoolOp::Intersection && !paint {
            let own = mesh.aabb();
            bounds.min = (bounds.min - Vec3::splat(bulge)).max(own.min);
            bounds.max = (bounds.max + Vec3::splat(bulge)).min(own.max);
            if bounds.min.x >= bounds.max.x
                || bounds.min.y >= bounds.max.y
                || bounds.min.z >= bounds.max.z
            {
                return Err("smooth blend: nothing solid is left".into());
            }
            bulge = 0.0;
        }
    }

    let size = bounds.size();
    let max_axis = size.x.max(size.y).max(size.z);
    let h = if voxel_size > 0.0 {
        voxel_size
    } else {
        max_axis / AUTO_AXIS_CELLS
    };
    if max_axis / h > MAX_AXIS_CELLS {
        return Err(format!(
            "smooth blend: voxel_size {h} puts more than {MAX_AXIS_CELLS} cells along the longest \
             axis ({max_axis:.4}); use at least {:.4}",
            max_axis / MAX_AXIS_CELLS
        ));
    }

    let mut operands = Vec::with_capacity(all.len());
    for (op, mesh, radius, paint) in all {
        let shape = Shape::of(mesh, h * EXACT_TOLERANCE_CELLS)?;
        let mat = (!mesh.materials.is_empty()).then_some(out.materials.len() as u16);
        out.materials.extend(mesh.materials.iter().cloned());
        let k = radius * 2.0;
        operands.push(Operand { shape, op, k, mat, paint });
    }
    let first = out.materials.first().map(|m| m.color);
    let mix_colours = colour_width > 0.0 && out.materials.iter().any(|m| Some(m.color) != first);
    // The result remembers the field it is meshed from, so a blend that takes it as a step
    // measures that field rather than the distance to its cells: nested blends compose exactly.
    let exact = exact_blend(&operands);
    let field = Field {
        operands,
        colour_gap: if mix_colours { colour_width * 0.5 } else { 0.0 },
    };

    // 1. Octree over the lattice, coarse to fine, down to the blocks the surface may cross.
    let reach_cells = (max_axis + 2.0 * bulge) / h + 8.0;
    let mut block = (reach_cells.ceil() as u32).next_power_of_two().max(LEAF);
    let origin = bounds.center() - Vec3::splat(0.5 * f64::from(block) * h);
    let node_pos = |at: [u32; 3]| {
        origin + Vec3::new(f64::from(at[0]), f64::from(at[1]), f64::from(at[2])) * h
    };
    let everything: Arc<[u32]> = (0..field.operands.len() as u32).collect();
    let mut frontier = vec![Block {
        at: [0; 3],
        active: Arc::clone(&everything),
    }];
    let mut solid: Vec<([u32; 3], u32)> = Vec::new();
    loop {
        let half = 0.5 * f64::from(block) * h;
        // The margin covers the gradient samples just outside a cell.
        let reach = half * 3f64.sqrt() + 0.1 * h;
        let classes = par_map(&frontier, |b| {
            let centre = node_pos(b.at) + Vec3::splat(half);
            let (value, kept) = field.eval_pruned(centre, &b.active, reach);
            if value > reach {
                Classified::Outside
            } else if value < -reach {
                Classified::Inside
            } else if kept.len() == b.active.len() {
                Classified::Surface(Arc::clone(&b.active))
            } else {
                Classified::Surface(kept.into())
            }
        });
        let last = block == LEAF;
        let mut next = Vec::new();
        for (b, class) in frontier.iter().zip(classes) {
            match class {
                Classified::Outside => {}
                Classified::Inside => solid.push((b.at, block)),
                Classified::Surface(active) if last => next.push(Block { at: b.at, active }),
                Classified::Surface(active) => {
                    let s = block / 2;
                    for c in 0..8u32 {
                        next.push(Block {
                            at: [
                                b.at[0] + (c & 1) * s,
                                b.at[1] + ((c >> 1) & 1) * s,
                                b.at[2] + (c >> 2) * s,
                            ],
                            active: Arc::clone(&active),
                        });
                    }
                }
            }
        }
        frontier = next;
        if last {
            break;
        }
        block /= 2;
    }
    let leaves = frontier;
    if leaves.is_empty() {
        return Err("smooth blend: nothing solid is left".into());
    }

    // 2. Signs in the box around the surface, and field values at the nodes near it.
    let mut lo = [u32::MAX; 3];
    let mut hi = [0u32; 3];
    for b in &leaves {
        for a in 0..3 {
            lo[a] = lo[a].min(b.at[a]);
            hi[a] = hi[a].max(b.at[a] + LEAF);
        }
    }
    // Two spare nodes a side, so the topology repair never touches the edge of the box.
    let min = lo.map(|v| v.saturating_sub(2));
    let n = [0, 1, 2].map(|a| (hi[a] + 3 - min[a]) as usize);
    let nodes = n[0] * n[1] * n[2];
    if nodes > MAX_NODES {
        return Err(format!(
            "smooth blend: voxel_size {h} needs {nodes} grid nodes (limit {MAX_NODES}); use at least {:.4}",
            h * (nodes as f64 / MAX_NODES as f64).cbrt()
        ));
    }
    let mut grid = SignGrid {
        min,
        n,
        inside: vec![0; nodes],
    };
    for &(at, s) in &solid {
        let from = [0, 1, 2].map(|a| at[a].max(min[a]));
        let to = [0, 1, 2].map(|a| (at[a] + s).min(min[a] + n[a] as u32));
        if (0..3).any(|a| from[a] >= to[a]) {
            continue;
        }
        for z in from[2]..to[2] {
            for y in from[1]..to[1] {
                let i = grid.id([from[0], y, z]);
                grid.inside[i..i + (to[0] - from[0]) as usize].fill(1);
            }
        }
    }
    let per_side = LEAF + 1;
    let mut near: Vec<(usize, u32, [u32; 3])> =
        Vec::with_capacity(leaves.len() * (per_side * per_side * per_side) as usize);
    for (li, b) in leaves.iter().enumerate() {
        for i in 0..per_side * per_side * per_side {
            let at = [
                b.at[0] + i % per_side,
                b.at[1] + i / per_side % per_side,
                b.at[2] + i / (per_side * per_side),
            ];
            near.push((grid.id(at), li as u32, at));
        }
    }
    near.sort_unstable_by_key(|&(id, li, _)| (id, li));
    near.dedup_by_key(|&mut (id, _, _)| id);
    let values = par_map(&near, |&(_, li, at)| {
        field.eval(node_pos(at), &leaves[li as usize].active)
    });
    let mut phi: FastMap<usize, f64> = map_with_capacity(near.len());
    for (&(id, _, _), &v) in near.iter().zip(&values) {
        grid.inside[id] = u8::from(v <= 0.0);
        phi.insert(id, v);
    }
    drop((near, values, solid));

    let mut leaf_of: FastMap<usize, u32> = map_with_capacity(leaves.len() * 8);
    let mut cells: Vec<usize> = Vec::new();
    for (li, b) in leaves.iter().enumerate() {
        for i in 0..LEAF * LEAF * LEAF {
            let id = grid.id([
                b.at[0] + i % LEAF,
                b.at[1] + i / LEAF % LEAF,
                b.at[2] + i / (LEAF * LEAF),
            ]);
            if !matches!(grid.mask(id), 0 | 255) {
                cells.push(id);
                leaf_of.insert(id, li as u32);
            }
        }
    }

    // 3. Fill nodes until every cell's surface is a single sheet, which is what makes the dual
    //    mesh manifold. Filling only adds nodes, so this ends.
    cells.sort_unstable();
    let mut queue = cells.clone();
    while !queue.is_empty() {
        let mut touched = Vec::new();
        for &cell in &queue {
            let mask = grid.mask(cell);
            if MANIFOLD_MASK[mask as usize] {
                continue;
            }
            let avail = (0..8).fold(0u8, |m, b| {
                m | (u8::from(grid.interior(cell + grid.corner(b))) << b)
            }) & !mask;
            let mut best: Option<u8> = None;
            let mut sub = avail;
            while sub != 0 {
                if MANIFOLD_MASK[(mask | sub) as usize]
                    && best.is_none_or(|b| (sub.count_ones(), sub) < (b.count_ones(), b))
                {
                    best = Some(sub);
                }
                sub = (sub - 1) & avail;
            }
            let Some(add) = best else { continue };
            for b in (0..8).filter(|b| add & (1 << b) != 0) {
                let node = cell + grid.corner(b);
                grid.inside[node] = 1;
                touched.extend((0..8).map(|c| node - grid.corner(c)));
            }
        }
        touched.sort_unstable();
        touched.dedup();
        cells.extend_from_slice(&touched);
        queue = touched;
    }
    cells.sort_unstable();
    cells.dedup();
    cells.retain(|&c| !matches!(grid.mask(c), 0 | 255));
    if max_faces > 0 && cells.len() > max_faces {
        return Err(format!(
            "smooth blend: voxel_size {h} gives about {} faces, exceeding max_faces_per_part ({max_faces}); \
             use about {:.4} or more",
            cells.len(),
            h * (cells.len() as f64 / max_faces as f64).sqrt() * 1.02
        ));
    }

    // 4. One vertex per surface cell, pulled onto the exact field.
    let active_of = |cell: usize| -> &[u32] {
        leaf_of
            .get(&cell)
            .map_or(&everything[..], |&li| &leaves[li as usize].active)
    };
    let verts = par_map(&cells, |&cell| {
        let at = [
            min[0] + (cell % n[0]) as u32,
            min[1] + (cell / n[0] % n[1]) as u32,
            min[2] + (cell / (n[0] * n[1])) as u32,
        ];
        cell_vertex(&field, active_of(cell), &grid, &phi, cell, node_pos(at), h)
    });
    let mut vert_of: FastMap<usize, usize> = map_with_capacity(cells.len());
    for (&cell, &p) in cells.iter().zip(&verts) {
        vert_of.insert(cell, out.add_vert(p));
    }

    // 5. One quad across every grid edge the surface crosses, found from the cell at its low end.
    let mut quads: Vec<(usize, [usize; 4])> = Vec::with_capacity(cells.len() + cells.len() / 8);
    for &cell in &cells {
        let c0 = grid.inside[cell];
        for axis in 0..3 {
            let step = grid.corner(1 << axis);
            if grid.inside[cell + step] == c0 {
                continue;
            }
            let u = grid.corner(1 << ((axis + 1) % 3));
            let v = grid.corner(1 << ((axis + 2) % 3));
            let mut ring = [cell - u - v, cell - v, cell, cell - u];
            if c0 == 0 {
                ring.swap(1, 3);
            }
            let mut q = [0usize; 4];
            for (slot, c) in q.iter_mut().zip(ring) {
                *slot = *vert_of
                    .get(&c)
                    .ok_or("smooth blend: internal error, a surface cell has no vertex")?;
            }
            quads.push((cell, q));
        }
    }
    let mats = if out.materials.len() > 1 {
        par_map(&quads, |&(cell, q)| {
            // Paint is only ever corner colour, so a face's finish comes from the solid's own steps.
            let c = q.iter().fold(Vec3::ZERO, |s, &i| s + verts[i]) * 0.25;
            field.nearest_mat(c, active_of(cell))
        })
    } else {
        vec![0; quads.len()]
    };
    for (&(_, q), mat) in quads.iter().zip(mats) {
        let fi = out.add_face(smallvec![q[0], q[1], q[2], q[3]], op_id, Some("smooth"));
        out.faces[fi].mat_id = mat;
    }
    if mix_colours {
        // The corners carry the colour, so the materials turn white, and those left alike become one.
        let colours: Vec<[f32; 4]> = field
            .operands
            .iter()
            .map(|o| out.materials[usize::from(o.mat.unwrap_or(0))].color)
            .collect();
        let at: Vec<(usize, Vec3)> = cells.iter().copied().zip(verts.iter().copied()).collect();
        let mixed = par_map(&at, |&(cell, p)| {
            field.mixed_colour(p, active_of(cell), colour_width, &colours)
        });
        for m in &mut out.materials {
            m.color = [1.0, 1.0, 1.0, m.color[3]];
        }
        let alike: Vec<u16> = (0..out.materials.len())
            .map(|i| {
                (0..i)
                    .find(|&j| same_finish(&out.materials[i], &out.materials[j]))
                    .unwrap_or(i) as u16
            })
            .collect();
        // Vertices were added in the order of `cells`.
        for f in &mut out.faces {
            f.mat_id = alike[usize::from(f.mat_id)];
            f.colors = f.verts.iter().map(|&v| mixed[v]).collect();
        }
    }
    if out.faces.is_empty() {
        return Err("smooth blend: nothing solid is left at this voxel_size".into());
    }
    debug_assert!(MeshInvariants::compute(&out).signed_volume > 0.0);
    if let Some(solid) = exact {
        out.set_exact_solid(solid);
    }
    Ok(out)
}

/// The field of `operands` as one solid, each step measured as this blend measured it: exactly,
/// or by its triangles.
fn exact_blend(operands: &[Operand]) -> Option<ExactSolid> {
    let solid = |o: &Operand| match &o.shape {
        Shape::Exact(s) => Arc::clone(s),
        Shape::Triangles(m) => Arc::new(ExactSolid::Facets(Facets::new(Arc::clone(m)))),
    };
    let (base, rest) = operands.split_first()?;
    let steps = rest.iter().filter(|o| !o.paint).map(|o| (o.op, solid(o), o.k)).collect();
    Some(ExactSolid::Blend(Blend::new(solid(base), steps)))
}

/// Surface Nets vertex of one cell: the mean of its edge crossings, then Newton steps onto the
/// zero of the field, kept inside the cell.
fn cell_vertex(
    field: &Field,
    active: &[u32],
    grid: &SignGrid,
    phi: &FastMap<usize, f64>,
    cell: usize,
    low: Vec3,
    h: f64,
) -> Vec3 {
    let mask = grid.mask(cell);
    let offset = |b: usize| Vec3::new((b & 1) as f64, ((b >> 1) & 1) as f64, (b >> 2) as f64) * h;
    let mut sum = Vec3::ZERO;
    let mut count = 0.0;
    for a in 0..8usize {
        for axis in 0..3 {
            let b = a | (1 << axis);
            if b == a || (mask >> a) & 1 == (mask >> b) & 1 {
                continue;
            }
            // Nodes filled by the topology repair have no crossing: use the middle of the edge.
            let t = match (
                phi.get(&(cell + grid.corner(a))),
                phi.get(&(cell + grid.corner(b))),
            ) {
                (Some(fa), Some(fb)) if (*fa <= 0.0) != (*fb <= 0.0) => {
                    (fa / (fa - fb)).clamp(0.05, 0.95)
                }
                _ => 0.5,
            };
            sum += offset(a).lerp(offset(b), t);
            count += 1.0;
        }
    }
    let mut p = low + sum * (1.0 / count);
    let e = h * 0.05;
    for _ in 0..3 {
        let f0 = field.eval(p, active);
        if f0.abs() < h * 1e-3 {
            break;
        }
        let slope = |d: Vec3| (field.eval(p + d, active) - field.eval(p - d, active)) * (0.5 / e);
        let g = Vec3::new(
            slope(Vec3::new(e, 0.0, 0.0)),
            slope(Vec3::new(0.0, e, 0.0)),
            slope(Vec3::new(0.0, 0.0, e)),
        );
        let g2 = g.len_sq();
        if g2 < 1e-12 {
            break;
        }
        let mut step = g * (f0 / g2);
        let len = step.len();
        if len > h * 0.45 {
            step = step * (h * 0.45 / len);
        }
        p = (p - step)
            .max(low + Vec3::splat(h * 0.02))
            .min(low + Vec3::splat(h * 0.98));
    }
    p
}
