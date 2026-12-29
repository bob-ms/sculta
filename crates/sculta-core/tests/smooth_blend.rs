//! `smooth_blend`: a chain of smooth booleans meshed once.

use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh};
use sculta_core::curves::{make_sweep_advanced_ex, SweepCap};
use sculta_core::primitives::{make_box, make_sphere, make_sphere_with_max_segs};
use sculta_core::{smooth_blend, smooth_boolean, BlendStep, SmoothBoolOp};
use std::sync::Arc;

fn ball(r: f64, at: Vec3) -> PolyMesh {
    let mut m = make_sphere(r, 64, 32, 1);
    m.translate(at);
    m
}

fn step(op: SmoothBoolOp, mesh: PolyMesh, radius: f64) -> BlendStep {
    BlendStep {
        op,
        mesh: Arc::new(mesh),
        radius,
        paint: false,
    }
}

fn assert_solid(m: &PolyMesh, what: &str) -> MeshInvariants {
    let inv = MeshInvariants::compute(m);
    assert!(
        inv.boundary_edges == 0 && inv.non_manifold_edges == 0 && inv.signed_volume > 0.0,
        "{what}: {inv:?}"
    );
    inv
}

#[test]
fn no_steps_reproduces_the_base() {
    let out = smooth_blend(&ball(1.0, Vec3::ZERO), &[], 0.04, 0.0, 0, 2).unwrap();
    assert_solid(&out, "ball");
    for v in &out.verts {
        assert!(
            (v.len() - 1.0).abs() < 0.004,
            "vertex at radius {}",
            v.len()
        );
    }
}

#[test]
fn one_step_agrees_with_smooth_boolean() {
    let a = make_box(2.0, 2.0, 2.0, 1);
    let b = ball(0.8, Vec3::new(0.0, 0.0, 1.0));
    for op in [
        SmoothBoolOp::Union,
        SmoothBoolOp::Difference,
        SmoothBoolOp::Intersection,
    ] {
        let old = assert_solid(&smooth_boolean(&a, &b, op, 0.2, 0.05, 3).unwrap(), "old");
        let new = smooth_blend(&a, &[step(op, b.clone(), 0.2)], 0.05, 0.0, 0, 3).unwrap();
        let new = assert_solid(&new, "new");
        let gap = (old.signed_volume - new.signed_volume).abs() / old.signed_volume;
        assert!(
            gap < 0.01,
            "{op:?}: {} vs {}",
            old.signed_volume,
            new.signed_volume
        );
    }
}

#[test]
fn later_steps_do_not_soften_earlier_detail() {
    // A bump two cells of the old 96-cell limit across, then blends far away from it.
    let base = ball(10.0, Vec3::ZERO);
    let mut steps = vec![step(
        SmoothBoolOp::Union,
        ball(0.3, Vec3::new(0.0, 0.0, 10.1)),
        0.02,
    )];
    for i in 0..8 {
        let a = f64::from(i) * std::f64::consts::FRAC_PI_4;
        steps.push(step(
            SmoothBoolOp::Union,
            ball(2.0, Vec3::new(9.0 * a.cos(), 9.0 * a.sin(), 0.0)),
            0.5,
        ));
    }
    let out = smooth_blend(&base, &steps, 0.08, 0.0, 0, 2).unwrap();
    assert_solid(&out, "bumps");
    let top = out.verts.iter().fold(f64::MIN, |m, v| m.max(v.z));
    assert!((top - 10.4).abs() < 0.03, "bump top at {top}");
}

/// The smooth min `smooth_blend` uses, over a band `k` (twice the radius).
fn smin(a: f64, b: f64, k: f64) -> f64 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[test]
fn a_blend_used_as_a_step_is_measured_as_its_field() {
    // Two lobes a gap apart, blended with each other first and then into a trunk: the trunk must
    // feel the lobes' own field, which is lower between them than the distance to their surface.
    let (l, r) = (Vec3::new(-1.5, 0.0, 5.6), Vec3::new(1.5, 0.0, 5.6));
    let fine = |radius: f64, at: Vec3| {
        let mut m = make_sphere_with_max_segs(radius, 256, 128, 256, 128, 1);
        m.translate(at);
        m
    };
    let lobes = || smooth_blend(&fine(1.0, l), &[step(SmoothBoolOp::Union, fine(1.0, r), 0.5)], 0.1, 0.0, 0, 2).unwrap();
    let out = smooth_blend(&fine(5.0, Vec3::ZERO), &[step(SmoothBoolOp::Union, lobes(), 0.75)], 0.1, 0.0, 0, 3).unwrap();
    assert_solid(&out, "trunk and lobes");
    let field = |p: Vec3| smin(p.len() - 5.0, smin((p - l).len() - 1.0, (p - r).len() - 1.0, 1.0), 1.5);
    let worst = out.verts.iter().fold(0.0f64, |m, &v| m.max(field(v).abs()));
    assert!(worst < 0.005, "a vertex lies {worst} off the nested field");
    // Between the lobes the trunk rises to 5.52 in the nested field; measured to the lobes'
    // surface instead, it would stop near 5.24.
    let top = out.verts.iter().filter(|v| v.x.abs() < 0.1 && v.y.abs() < 0.1).fold(f64::MIN, |m, v| m.max(v.z));
    assert!((top - 5.522).abs() < 0.02, "the trunk between the lobes tops out at {top}");
    // Turned half round (the lobes swap) and moved, it is still measured as that field.
    let mut moved = lobes();
    moved.rotate_deg(0.0, 0.0, 180.0);
    moved.translate(Vec3::new(0.0, 0.0, 0.5));
    let solid = moved.exact_solid().expect("a turn and a move keep the blend's field");
    for p in [Vec3::new(0.0, 0.0, 6.1), Vec3::new(0.3, 0.2, 7.0), Vec3::new(-2.0, 1.0, 6.0)] {
        let q = p - Vec3::new(0.0, 0.0, 0.5);
        let want = smin((q - l).len() - 1.0, (q - r).len() - 1.0, 1.0);
        assert!((solid.signed_dist(p) - want).abs() < 1e-9, "at {p:?}");
    }
}

#[test]
fn too_fine_is_refused_not_coarsened() {
    let a = ball(1.0, Vec3::ZERO);
    let e = smooth_blend(&a, &[], 0.001, 0.0, 0, 2).unwrap_err();
    assert!(e.contains("use at least"), "{e}");
    let e = smooth_blend(&a, &[], 0.02, 0.0, 1000, 2).unwrap_err();
    assert!(e.contains("max_faces_per_part (1000)"), "{e}");
    let suggested: f64 = e
        .split("use about ")
        .nth(1)
        .and_then(|s| s.split(' ').next())
        .and_then(|s| s.parse().ok())
        .unwrap();
    assert!(
        smooth_blend(&a, &[], suggested, 0.0, 1000, 2)
            .unwrap()
            .faces
            .len()
            <= 1000
    );
}

#[test]
fn a_piece_cut_from_a_blend_may_have_cells_the_whole_could_not() {
    // A ball a hundred wide with a small bump on it, and the bump alone.
    let bump = Vec3::new(0.0, 0.0, 50.0);
    let whole = make_sphere(50.0, 256, 128, 1);
    let window = make_box(4.0, 4.0, 4.0, 1);
    let cut = |h: f64| {
        let mut window = window.clone();
        window.translate(bump);
        smooth_blend(
            &whole,
            &[
                step(SmoothBoolOp::Union, ball(1.0, bump), 0.5),
                step(SmoothBoolOp::Intersection, window, 0.0),
            ],
            h,
            0.0,
            0,
            2,
        )
    };
    assert!(smooth_blend(&whole, &[], 0.04, 0.0, 0, 2).is_err());
    let fine = assert_solid(&cut(0.04).unwrap(), "fine piece").signed_volume;
    let coarse = assert_solid(&cut(0.2).unwrap(), "coarse piece").signed_volume;
    assert!((fine - coarse).abs() < 0.02 * fine, "{fine} against {coarse}");
}

#[test]
fn an_intersection_keeps_the_bulge_of_the_blend_before_it() {
    // Two balls run together stand out past both of their boxes at the waist.
    let two = [step(SmoothBoolOp::Union, ball(1.0, Vec3::new(0.2, 0.0, 0.0)), 0.8)];
    let base = ball(1.0, Vec3::new(-0.2, 0.0, 0.0));
    let plain = smooth_blend(&base, &two, 0.04, 0.0, 0, 2).unwrap();
    assert!(plain.aabb().max.z > 1.05);
    let [first] = two;
    let all = step(SmoothBoolOp::Intersection, make_box(9.0, 9.0, 9.0, 1), 0.0);
    let boxed = smooth_blend(&base, &[first, all], 0.04, 0.0, 0, 2).unwrap();
    let (a, b) = (plain.aabb(), boxed.aabb());
    assert!((a.max - b.max).len() < 0.01 && (a.min - b.min).len() < 0.01);
}

#[test]
fn bad_input_is_refused() {
    let a = ball(1.0, Vec3::ZERO);
    assert!(smooth_blend(&a, &[], f64::NAN, 0.0, 0, 2).is_err());
    assert!(smooth_blend(&a, &[step(SmoothBoolOp::Union, a.clone(), -0.1)], 0.1, 0.0, 0, 2).is_err());
    assert!(smooth_blend(
        &a,
        &[step(SmoothBoolOp::Union, PolyMesh::new(), 0.1)],
        0.1,
        0.0,
        0,
        2
    )
    .is_err());
    let swallowed = step(SmoothBoolOp::Difference, ball(3.0, Vec3::ZERO), 0.1);
    assert!(smooth_blend(&a, &[swallowed], 0.1, 0.0, 0, 2).is_err());
}

#[test]
fn random_chains_are_always_solid_and_repeatable() {
    let mut seed = 7u64;
    let mut rnd = move || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f64 / (1u64 << 31) as f64
    };
    for case in 0..60 {
        let base = if case % 2 == 0 {
            ball(1.0, Vec3::ZERO)
        } else {
            make_box(1.6, 1.6, 1.6, 1)
        };
        let steps: Vec<_> = (0..1 + case % 7)
            .map(|i| {
                let at = Vec3::new(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5) * 2.4;
                let op = if (case + i) % 3 == 0 {
                    SmoothBoolOp::Difference
                } else {
                    SmoothBoolOp::Union
                };
                step(op, ball(0.2 + 0.5 * rnd(), at), 0.3 * rnd())
            })
            .collect();
        let voxel = 0.04 + 0.1 * rnd();
        let out = smooth_blend(&base, &steps, voxel, 0.0, 0, 2).unwrap();
        assert_solid(&out, &format!("case {case}"));
        let again = smooth_blend(&base, &steps, voxel, 0.0, 0, 2).unwrap();
        assert!(out.verts == again.verts, "case {case} differs between runs");
    }
}

fn painted(mut m: PolyMesh, name: &str, color: [f32; 4]) -> PolyMesh {
    m.materials = vec![Material { name: name.into(), color, ..Material::default() }];
    m
}

#[test]
fn color_width_runs_colours_into_each_other() {
    let red = painted(ball(1.0, Vec3::ZERO), "red", [1.0, 0.0, 0.0, 1.0]);
    let blue = painted(ball(1.0, Vec3::new(1.0, 0.0, 0.0)), "blue", [0.0, 0.0, 1.0, 1.0]);
    let steps = [step(SmoothBoolOp::Union, blue, 0.05)];
    let hard = smooth_blend(&red, &steps, 0.05, 0.0, 0, 3).unwrap();
    assert!(hard.faces.iter().all(|f| f.colors.is_empty()));
    let soft = smooth_blend(&red, &steps, 0.05, 0.3, 0, 3).unwrap();
    assert_solid(&soft, "soft");
    assert_eq!(soft.verts, hard.verts, "colour must not move the surface");
    let mat = soft.faces[0].mat_id;
    assert_eq!(soft.materials[usize::from(mat)].color, [1.0; 4]);
    let mut between = 0;
    for f in &soft.faces {
        assert_eq!(f.mat_id, mat, "materials alike but for colour become one");
        assert_eq!(f.colors.len(), f.verts.len());
        for (&v, c) in f.verts.iter().zip(&f.colors) {
            let x = soft.verts[v].x;
            assert!((c[0] + c[2] - 1.0).abs() < 1e-5 && c[1] == 0.0 && c[3] == 1.0, "{c:?}");
            if x < 0.1 {
                assert!(c[0] > 0.999, "red side at x {x}: {c:?}");
            }
            if x > 0.9 {
                assert!(c[2] > 0.999, "blue side at x {x}: {c:?}");
            }
            between += usize::from(c[0] > 0.1 && c[0] < 0.9);
        }
        // No step: colours change by little over one cell.
        let span = f.colors.iter().fold((1f32, 0f32), |s, c| (s.0.min(c[0]), s.1.max(c[0])));
        assert!(span.1 - span.0 < 0.6, "a face spans {span:?}");
    }
    assert!(between > 100, "only {between} mixed corners");
    assert!(smooth_blend(&red, &steps, 0.05, -1.0, 0, 3).is_err());
}

#[test]
fn paint_colours_without_moving_the_surface() {
    let grey = painted(ball(1.0, Vec3::ZERO), "grey", [0.5, 0.5, 0.5, 1.0]);
    let bump = painted(ball(0.3, Vec3::new(0.0, 0.0, 1.0)), "grey", [0.5, 0.5, 0.5, 1.0]);
    let red = painted(ball(0.4, Vec3::new(1.0, 0.0, 0.0)), "red", [1.0, 0.0, 0.0, 1.0]);
    let add = step(SmoothBoolOp::Union, bump, 0.05);
    let paint = BlendStep { paint: true, ..step(SmoothBoolOp::Union, red, 0.0) };
    let plain = smooth_blend(&grey, &[add.clone()], 0.05, 0.1, 0, 3).unwrap();
    let steps = [paint.clone(), add];
    let out = smooth_blend(&grey, &steps, 0.05, 0.1, 0, 3).unwrap();
    assert_eq!(out.verts, plain.verts, "paint moved the surface");
    let (mut inside, mut outside) = (0, 0);
    for f in &out.faces {
        for (&v, c) in f.verts.iter().zip(&f.colors) {
            let d = (out.verts[v] - Vec3::new(1.0, 0.0, 0.0)).len();
            if d < 0.33 {
                assert!(c[0] > 0.999 && c[1] < 0.001, "inside at {d}: {c:?}");
                inside += 1;
            }
            if d > 0.47 {
                assert!((c[0] - 0.5).abs() < 1e-5 && (c[1] - 0.5).abs() < 1e-5, "outside at {d}: {c:?}");
                outside += 1;
            }
        }
    }
    assert!(inside > 100 && outside > 1000, "{inside} {outside}");
    assert!(smooth_blend(&grey, &[paint], 0.05, 0.0, 0, 3).is_err(), "paint needs a colour width");
}

/// The same triangles with no memory of the solid they came from.
fn triangles_only(m: &PolyMesh) -> PolyMesh {
    let mut bare = PolyMesh::new();
    bare.verts = m.verts.clone();
    bare.faces = m.faces.clone();
    bare.materials = m.materials.clone();
    bare
}

/// Sphere scaled to an ellipsoid, turned and moved, as `sphere(1) | scale | rot | move` does.
fn ellipsoid(segs: usize, radii: Vec3, turn: f64, at: Vec3) -> PolyMesh {
    let mut m = make_sphere_with_max_segs(1.0, segs, segs / 2, segs, segs / 2, 1);
    m.scale(radii);
    m.rotate_deg(turn, turn * 0.5, -turn);
    m.translate(at);
    m
}

/// A tapered, bent sweep with domed ends, as `sweep(circle2d(1), path, scales=, cap="round")` does.
fn sweep(path: &[Vec3], scales: &[f64]) -> PolyMesh {
    let circle: Vec<(f64, f64)> = (0..200)
        .map(|j| {
            let (s, c) = (std::f64::consts::TAU * f64::from(j) / 200.0).sin_cos();
            (c, s)
        })
        .collect();
    make_sweep_advanced_ex(
        &circle,
        path,
        1.0,
        Some(scales),
        0.0,
        false,
        None,
        SweepCap::Round,
        1,
    )
    .expect("a gentle sweep")
}

/// Distance from `p` to the segment `a b`.
fn to_segment(p: Vec3, a: Vec3, b: Vec3) -> f64 {
    let t = ((p - a).dot(b - a) / (b - a).len_sq()).clamp(0.0, 1.0);
    (p - a - (b - a) * t).len()
}

/// Distance from `p` to the triangle `a b c`.
fn to_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> f64 {
    let n = (b - a).cross(c - a).normalized();
    let q = p - n * (p - a).dot(n);
    let within = [(a, b), (b, c), (c, a)]
        .iter()
        .all(|&(u, v)| (v - u).cross(q - u).dot(n) >= 0.0);
    if within {
        (p - q).len()
    } else {
        to_segment(p, a, b)
            .min(to_segment(p, b, c))
            .min(to_segment(p, c, a))
    }
}

/// Every vertex of each mesh lies within `tol` of the other's surface.
fn assert_same_surface(a: &PolyMesh, b: &PolyMesh, tol: f64) {
    for (from, to) in [(a, b), (b, a)] {
        let tris: Vec<[Vec3; 3]> = (0..to.faces.len())
            .flat_map(|f| to.triangulate_face(f))
            .map(|t| t.map(|i| to.verts[i]))
            .collect();
        for &v in &from.verts {
            // Only the triangles around the nearest vertices can be nearest.
            let gap = tris
                .iter()
                .filter(|t| (t[0] - v).len_sq() < 0.25)
                .fold(f64::MAX, |d, t| d.min(to_triangle(v, t[0], t[1], t[2])));
            assert!(gap <= tol, "vertex {v:?} is {gap} from the other surface");
        }
    }
}

#[test]
fn a_fine_sphere_is_measured_as_a_sphere_not_as_its_facets() {
    let ball = make_sphere_with_max_segs(10.0, 96, 48, 96, 48, 1);
    let out = smooth_blend(&ball, &[], 0.5, 0.0, 0, 2).unwrap();
    assert_solid(&out, "ball");
    let mean = out.verts.iter().map(|v| v.len()).sum::<f64>() / out.verts.len() as f64;
    assert!((mean - 10.0).abs() < 1e-3, "mean radius {mean}");
}

#[test]
fn a_coarse_sphere_keeps_its_facets() {
    let gem = make_sphere_with_max_segs(10.0, 12, 6, 12, 6, 1);
    let out = smooth_blend(&gem, &[], 0.5, 0.0, 0, 2).unwrap();
    let inmost = out.verts.iter().fold(f64::MAX, |r, v| r.min(v.len()));
    assert!(inmost < 9.8, "flat faces became round: {inmost}");
}

#[test]
fn exact_solids_give_the_surface_their_triangles_give() {
    let base = ellipsoid(128, Vec3::new(3.0, 2.0, 1.2), 20.0, Vec3::ZERO);
    let bump = ellipsoid(128, Vec3::new(0.6, 0.5, 1.5), 65.0, Vec3::new(1.0, 0.5, 1.0));
    let arch = sweep(
        &[
            Vec3::new(-2.5, 0.0, 1.0),
            Vec3::new(-1.0, 0.4, 1.9),
            Vec3::new(0.0, 1.0, 2.1),
            Vec3::new(1.2, 0.8, 1.6),
        ],
        &[0.25, 0.5, 0.4, 0.15],
    );
    let groove = sweep(
        &[Vec3::new(-3.5, -0.5, 0.0), Vec3::new(0.0, -2.0, 0.2), Vec3::new(3.5, -0.5, 0.0)],
        &[0.3, 0.6, 0.3],
    );
    for (name, part) in [("base", &base), ("bump", &bump), ("arch", &arch), ("groove", &groove)] {
        assert!(part.exact_solid().is_some(), "{name} forgot its solid");
    }
    let steps = [
        step(SmoothBoolOp::Union, bump, 0.2),
        step(SmoothBoolOp::Union, arch, 0.15),
        step(SmoothBoolOp::Difference, groove, 0.1),
    ];
    let exact = smooth_blend(&base, &steps, 0.1, 0.0, 0, 2).unwrap();
    assert_solid(&exact, "exact");
    let bare_steps: Vec<_> = steps
        .iter()
        .map(|s| step(s.op, triangles_only(&s.mesh), s.radius))
        .collect();
    let bare = smooth_blend(&triangles_only(&base), &bare_steps, 0.1, 0.0, 0, 2).unwrap();
    assert_same_surface(&exact, &bare, 0.01);
}

#[test]
fn an_edit_that_leaves_the_solid_behind_forgets_it() {
    let mut pushed = ball(1.0, Vec3::ZERO);
    assert!(pushed.exact_solid().is_some(), "a moved sphere is still a sphere");
    pushed.verts[0].z -= 0.5;
    assert!(pushed.exact_solid().is_none());
    let mut squashed = sweep(&[Vec3::ZERO, Vec3::X], &[0.3, 0.3]);
    squashed.scale(Vec3::new(1.0, 2.0, 1.0));
    assert!(squashed.exact_solid().is_none(), "an elliptical tube is not a round one");
}
