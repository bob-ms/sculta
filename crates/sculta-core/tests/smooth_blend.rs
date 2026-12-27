//! `smooth_blend`: a chain of smooth booleans meshed once.

use sculta_core::invariants::MeshInvariants;
use sculta_core::math::Vec3;
use sculta_core::mesh::{Material, PolyMesh};
use sculta_core::primitives::{make_box, make_sphere};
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
