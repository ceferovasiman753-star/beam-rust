//! Static test-polygon geometry shared by the physics solver.
//!
//! Coordinates: X = east (car forward at spawn), Y = up, Z = south.
//! The flat ground is y = 0 everywhere (visually a large plane).
//! The Kotlin renderer receives exactly this data through JNI
//! (`nativeGetScene`) so the visuals can never drift from the physics.

use crate::physics::Vec3;

#[derive(Clone, Copy, Debug)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    pub const fn new(minx: f32, miny: f32, minz: f32, maxx: f32, maxy: f32, maxz: f32) -> Self {
        Self {
            min: Vec3::new(minx, miny, minz),
            max: Vec3::new(maxx, maxy, maxz),
        }
    }
}

/// Solid obstacle boxes (crates, barriers, walls).
pub const BOXES: &[Aabb] = &[
    // Tall crate stack, right of the driving lane.
    Aabb::new(4.0, 0.0, -9.0, 6.0, 3.0, -7.0),
    // Small crate just left of the lane near spawn.
    Aabb::new(-2.0, 0.0, -6.0, -1.0, 1.0, -5.0),
    // Low barrier on the left side.
    Aabb::new(-7.0, 0.0, 7.0, -5.0, 1.2, 9.0),
    // Long barrier far right.
    Aabb::new(11.0, 0.0, 8.0, 15.0, 1.0, 9.0),
    // Block to the right, after the ramp.
    Aabb::new(20.0, 0.0, 6.0, 22.0, 2.5, 8.0),
    // End wall across the landing zone (jump it or hit it).
    Aabb::new(25.0, 0.0, -4.0, 26.0, 2.0, 4.0),
    // Pillar block behind-left of spawn.
    Aabb::new(-14.0, 0.0, -12.0, -12.0, 4.0, -10.0),
    // Barrier far left-front.
    Aabb::new(2.0, 0.0, 12.0, 4.0, 1.5, 14.0),
];

/// Launch ramp: an inclined plane rising along +X.
pub const RAMP_X0: f32 = 8.0;
pub const RAMP_X1: f32 = 16.0;
pub const RAMP_Z0: f32 = -3.0;
pub const RAMP_Z1: f32 = 3.0;
pub const RAMP_HEIGHT: f32 = 3.0;

pub fn ramp_height_at(x: f32) -> f32 {
    let t = ((x - RAMP_X0) / (RAMP_X1 - RAMP_X0)).clamp(0.0, 1.0);
    t * RAMP_HEIGHT
}

pub fn ramp_slope() -> f32 {
    RAMP_HEIGHT / (RAMP_X1 - RAMP_X0)
}

/// Height of the highest solid surface under (x, z). Used by wheel raycasts.
pub fn ground_height(x: f32, z: f32) -> f32 {
    let mut h = 0.0f32;
    if x >= RAMP_X0 && x <= RAMP_X1 && z >= RAMP_Z0 && z <= RAMP_Z1 {
        h = h.max(ramp_height_at(x));
    }
    for b in BOXES {
        if x >= b.min.x && x <= b.max.x && z >= b.min.z && z <= b.max.z {
            h = h.max(b.max.y);
        }
    }
    h
}

/// Serialised scene layout sent to Kotlin:
/// [box_count, ramp_x0, ramp_x1, ramp_z0, ramp_z1, ramp_height, 0,
///  then per box: minx, miny, minz, maxx, maxy, maxz]
pub fn scene_data() -> Vec<f32> {
    let mut out = Vec::with_capacity(7 + BOXES.len() * 6);
    out.push(BOXES.len() as f32);
    out.push(RAMP_X0);
    out.push(RAMP_X1);
    out.push(RAMP_Z0);
    out.push(RAMP_Z1);
    out.push(RAMP_HEIGHT);
    out.push(0.0);
    for b in BOXES {
        out.extend_from_slice(&[
            b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z,
        ]);
    }
    out
}
