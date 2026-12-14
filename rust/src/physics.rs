//! Mass-spring soft-body vehicle physics.
//!
//! The car body is a lattice of point masses (nodes) joined by beams
//! (springs). Beams are solved with a Position Based Dynamics (PBD)
//! distance-constraint solver, which is unconditionally stable unlike a
//! raw force spring, plus:
//!   * per-beam stiffness / damping,
//!   * plastic deformation: when strain exceeds a beam's threshold its
//!     rest length permanently creeps toward the deformed length and its
//!     stiffness drops (crumpled metal),
//!   * beam breakage at extreme strain,
//!   * raycast-style suspension + tyre forces at 4 wheel attach nodes,
//!   * node collisions against the ground plane, the ramp and boxes.
//!
//! World axes: X = car forward at spawn, Y = up, Z = car's right-hand side.

use crate::scene::{ground_height, ramp_height_at, ramp_slope, BOXES, RAMP_HEIGHT, RAMP_X0, RAMP_X1, RAMP_Z0, RAMP_Z1};
use std::ops::{Add, Mul, Neg, Sub};

const GRAVITY: f32 = 12.0; // slightly heavier than 9.81 for a snappier arcade feel
const SUBSTEP: f32 = 1.0 / 120.0;
const ITERATIONS: usize = 14;
const WHEEL_RADIUS: f32 = 0.34;
const SUSP_REST: f32 = 0.68;
const SUSP_MAX: f32 = 1.05;
const SPAWN: Vec3 = Vec3::new(-12.0, 0.0, 0.0);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub const fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }
    pub fn normalized(self) -> Vec3 {
        let l = self.length();
        if l > 1e-6 {
            self * (1.0 / l)
        } else {
            Vec3::zero()
        }
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Vec3;
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

fn rotate_y(v: Vec3, angle: f32) -> Vec3 {
    // Rotation about +Y: +X rotates toward -Z for positive angles.
    let (s, c) = angle.sin_cos();
    Vec3::new(v.x * c + v.z * s, v.y, -v.x * s + v.z * c)
}

#[derive(Clone, Copy, Debug)]
struct Node {
    pos: Vec3,
    prev_pos: Vec3,
    vel: Vec3,
    inv_mass: f32,
    radius: f32,
}

#[derive(Clone, Copy, Debug)]
struct Beam {
    a: usize,
    b: usize,
    rest: f32,       // current rest length (grows as the beam yields)
    rest_orig: f32,  // factory rest length
    stiffness: f32,  // PBD correction factor per iteration, 0..1
    damping: f32,    // axial velocity coupling, 0..1
    plastic: f32,    // strain threshold for permanent deformation
    damage: f32,     // 0..0.85 accumulated yielding
    broken: bool,
}

#[derive(Clone, Copy, Debug)]
struct Wheel {
    attach: usize,
    front: bool,
    pos: Vec3,
    forward: Vec3,
    side: Vec3,
    steer_angle: f32,
    spin: f32,
    radius: f32,
    contact: bool,
    speed: f32, // longitudinal speed at the contact patch (for spin)
}

fn wheel_default(attach: usize, front: bool, pos: Vec3) -> Wheel {
    Wheel {
        attach,
        front,
        pos,
        forward: Vec3::new(1.0, 0.0, 0.0),
        side: Vec3::new(0.0, 0.0, 1.0),
        steer_angle: 0.0,
        spin: 0.0,
        radius: WHEEL_RADIUS,
        contact: false,
        speed: 0.0,
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    pub throttle: f32, // 0..1
    pub brake: f32,    // 0..1; brakes when moving, reverses when stopped
    pub steer: f32,    // -1 (right) .. +1 (left)
}

pub struct Sim {
    nodes: Vec<Node>,
    beams: Vec<Beam>,
    faces: Vec<[usize; 3]>,
    wheels: Vec<Wheel>,
    forces: Vec<Vec3>,
    ground_contact: Vec<bool>,
    spawn_pos: Vec<Vec3>,
    front_idx: Vec<usize>,
    rear_idx: Vec<usize>,
    pub input: Input,
    heading: Vec3,
    side: Vec3,
    pub time: f32,
}

fn lower_idx(xi: usize, zi: usize) -> usize {
    xi * 3 + zi
}
fn upper_idx(xi: usize, zi: usize) -> usize {
    15 + xi * 3 + zi
}

impl Sim {
    pub fn new() -> Self {
        // ---- lattice layout (local car space, metres) ----
        // Lower body: x in [-2..2] (5), z in [-0.9,0,0.9] (3), y = 1.02
        // Upper cabin: x in [-1.5..1.5] (4), z in [-0.7,0,0.7] (3), y = 1.85
        let mut local: Vec<Vec3> = Vec::new();
        for xi in 0..5 {
            let x = -2.0 + xi as f32;
            for &z in &[-0.9f32, 0.0, 0.9] {
                local.push(Vec3::new(x, 1.02, z));
            }
        }
        for xi in 0..4 {
            let x = -1.5 + xi as f32;
            for &z in &[-0.7f32, 0.0, 0.7] {
                local.push(Vec3::new(x, 1.85, z));
            }
        }
        assert_eq!(local.len(), 27);

        let mut nodes: Vec<Node> = local
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mass = if i < 15 { 70.0 } else { 45.0 };
                let world = *p + SPAWN;
                Node {
                    pos: world,
                    prev_pos: world,
                    vel: Vec3::zero(),
                    inv_mass: 1.0 / mass,
                    radius: if i < 15 { 0.22 } else { 0.18 },
                }
            })
            .collect();
        let spawn_pos: Vec<Vec3> = nodes.iter().map(|n| n.pos).collect();

        // ---- beams ----
        let mut beams: Vec<Beam> = Vec::new();
        let mut add_beam = |beams: &mut Vec<Beam>, a: usize, b: usize, stiff: f32, damp: f32, plastic: f32| {
            let rest = (local[a] - local[b]).length();
            beams.push(Beam {
                a,
                b,
                rest,
                rest_orig: rest,
                stiffness: stiff,
                damping: damp,
                plastic,
                damage: 0.0,
                broken: false,
            });
        };
        // Lower frame rails + cross members.
        for xi in 0..4 {
            for zi in 0..3 {
                add_beam(&mut beams, lower_idx(xi, zi), lower_idx(xi + 1, zi), 0.30, 0.18, 0.16);
            }
        }
        for xi in 0..5 {
            for zi in 0..2 {
                add_beam(&mut beams, lower_idx(xi, zi), lower_idx(xi, zi + 1), 0.30, 0.18, 0.16);
            }
        }
        // Lower diagonals (shear stiffness).
        for xi in 0..4 {
            for zi in 0..2 {
                add_beam(&mut beams, lower_idx(xi, zi), lower_idx(xi + 1, zi + 1), 0.12, 0.10, 0.22);
            }
        }
        // Upper cabin frame.
        for xi in 0..3 {
            for zi in 0..3 {
                add_beam(&mut beams, upper_idx(xi, zi), upper_idx(xi + 1, zi), 0.22, 0.15, 0.18);
            }
        }
        for xi in 0..4 {
            for zi in 0..2 {
                add_beam(&mut beams, upper_idx(xi, zi), upper_idx(xi, zi + 1), 0.22, 0.15, 0.18);
            }
        }
        for xi in 0..3 {
            for zi in 0..2 {
                add_beam(&mut beams, upper_idx(xi, zi), upper_idx(xi + 1, zi + 1), 0.10, 0.08, 0.24);
            }
        }
        // Cross links cabin <-> lower frame (pillars + diagonals).
        for ui in 0..12 {
            let upos = local[15 + ui];
            for li in 0..15 {
                let lpos = local[li];
                if (upos.x - lpos.x).abs() <= 0.51 && (upos.z - lpos.z).abs() <= 0.71 {
                    add_beam(&mut beams, 15 + ui, li, 0.14, 0.10, 0.22);
                }
            }
        }

        // ---- render faces (triangles over the lattice) ----
        let mut faces: Vec<[usize; 3]> = Vec::new();
        fn quad(faces: &mut Vec<[usize; 3]>, a: usize, b: usize, c: usize, d: usize) {
            faces.push([a, b, c]);
            faces.push([a, c, d]);
        }
        fn nearest_lower(local: &[Vec3], target: Vec3) -> usize {
            let mut best = 0usize;
            let mut best_d = f32::MAX;
            for i in 0..15 {
                let d = (local[i].x - target.x).powi(2) + (local[i].z - target.z).powi(2);
                if d < best_d {
                    best_d = d;
                    best = i;
                }
            }
            best
        }
        // Floor pan.
        for xi in 0..4 {
            for zi in 0..2 {
                quad(
                    &mut faces,
                    lower_idx(xi, zi),
                    lower_idx(xi + 1, zi),
                    lower_idx(xi + 1, zi + 1),
                    lower_idx(xi, zi + 1),
                );
            }
        }
        // Roof.
        for xi in 0..3 {
            for zi in 0..2 {
                quad(
                    &mut faces,
                    upper_idx(xi, zi),
                    upper_idx(xi + 1, zi),
                    upper_idx(xi + 1, zi + 1),
                    upper_idx(xi, zi + 1),
                );
            }
        }
        // Front / rear panels (lower row -> cabin row, slanted).
        for zi in 0..2 {
            quad(
                &mut faces,
                lower_idx(4, zi),
                lower_idx(4, zi + 1),
                upper_idx(3, zi + 1),
                upper_idx(3, zi),
            );
            quad(
                &mut faces,
                lower_idx(0, zi + 1),
                lower_idx(0, zi),
                upper_idx(0, zi),
                upper_idx(0, zi + 1),
            );
        }
        // Side panels (lower side row -> cabin side row via nearest nodes).
        for &zi in &[0usize, 2] {
            let uzi = if zi == 0 { 0 } else { 2 };
            for xi in 0..3 {
                let a = nearest_lower(&local, local[upper_idx(xi, uzi)]);
                let b = nearest_lower(&local, local[upper_idx(xi + 1, uzi)]);
                quad(&mut faces, a, b, upper_idx(xi + 1, uzi), upper_idx(xi, uzi));
            }
            faces.push([lower_idx(0, zi), lower_idx(1, zi), upper_idx(0, uzi)]);
            faces.push([lower_idx(4, zi), upper_idx(3, uzi), lower_idx(3, zi)]);
        }

        // ---- wheels (suspension attaches at lower corners) ----
        // Order: FL, FR, RL, RR (left = -Z side when facing +X).
        let attach = [
            lower_idx(4, 0),
            lower_idx(4, 2),
            lower_idx(0, 0),
            lower_idx(0, 2),
        ];
        let wheels: Vec<Wheel> = attach
            .iter()
            .enumerate()
            .map(|(i, &a)| {
                let p = nodes[a].pos + Vec3::new(0.0, -SUSP_REST, 0.0);
                wheel_default(a, i < 2, p)
            })
            .collect();

        let n = nodes.len();
        let forces = vec![Vec3::zero(); n];
        let ground_contact = vec![false; n];
        // Return `nodes` (moved) — silence the unused-mut lint via rebind.
        let nodes = std::mem::take(&mut nodes);
        let _ = &spawn_pos;

        Self {
            nodes,
            beams,
            faces,
            wheels,
            forces,
            ground_contact,
            spawn_pos,
            front_idx: vec![lower_idx(4, 0), lower_idx(4, 1), lower_idx(4, 2)],
            rear_idx: vec![lower_idx(0, 0), lower_idx(0, 1), lower_idx(0, 2)],
            input: Input::default(),
            heading: Vec3::new(1.0, 0.0, 0.0),
            side: Vec3::new(0.0, 0.0, 1.0),
            time: 0.0,
        }
    }

    pub fn set_input(&mut self, throttle: f32, brake: f32, steer: f32) {
        self.input = Input {
            throttle: throttle.clamp(0.0, 1.0),
            brake: brake.clamp(0.0, 1.0),
            steer: steer.clamp(-1.0, 1.0),
        };
    }

    pub fn reset(&mut self) {
        for (n, &p) in self.nodes.iter_mut().zip(self.spawn_pos.iter()) {
            n.pos = p;
            n.prev_pos = p;
            n.vel = Vec3::zero();
        }
        for b in &mut self.beams {
            b.rest = b.rest_orig;
            b.damage = 0.0;
            b.broken = false;
        }
        for w in &mut self.wheels {
            w.pos = self.nodes[w.attach].pos + Vec3::new(0.0, -SUSP_REST, 0.0);
            w.forward = Vec3::new(1.0, 0.0, 0.0);
            w.side = Vec3::new(0.0, 0.0, 1.0);
            w.steer_angle = 0.0;
            w.spin = 0.0;
            w.contact = false;
            w.speed = 0.0;
        }
        self.heading = Vec3::new(1.0, 0.0, 0.0);
        self.side = Vec3::new(0.0, 0.0, 1.0);
        self.input = Input::default();
        self.time = 0.0;
    }

    fn avg_pos(&self, idx: &[usize]) -> Vec3 {
        let mut s = Vec3::zero();
        for &i in idx {
            s = s + self.nodes[i].pos;
        }
        s * (1.0 / idx.len() as f32)
    }

    fn compute_heading(&mut self) {
        let front = self.avg_pos(&self.front_idx);
        let rear = self.avg_pos(&self.rear_idx);
        let mut d = front - rear;
        d.y = 0.0;
        if d.length_squared() > 0.01 {
            self.heading = d.normalized();
        }
        let up = Vec3::new(0.0, 1.0, 0.0);
        let side = self.heading.cross(up);
        if side.length_squared() > 0.01 {
            self.side = side.normalized();
        }
    }

    fn add_force(&mut self, idx: usize, f: Vec3) {
        self.forces[idx] = self.forces[idx] + f;
    }

    /// Suspension + tyre forces for one substep, written into `forces`.
    fn apply_wheels(&mut self, _h: f32) {
        let heading = self.heading;
        let side = self.side;
        let input = self.input;
        for wi in 0..self.wheels.len() {
            let attach = self.wheels[wi].attach;
            let front = self.wheels[wi].front;
            let apos = self.nodes[attach].pos;
            let avel = self.nodes[attach].vel;

            let steer_angle = if front { input.steer * 0.55 } else { 0.0 };
            let wf = rotate_y(heading, steer_angle);
            let ws = rotate_y(side, steer_angle);

            let gh = ground_height(apos.x, apos.z);
            let dist_to_ground = apos.y - gh;
            let susp_len = (dist_to_ground - WHEEL_RADIUS).clamp(0.25, SUSP_MAX);
            let contact = dist_to_ground <= SUSP_REST + WHEEL_RADIUS + 0.05;
            let wheel_y = if contact {
                gh + WHEEL_RADIUS
            } else {
                apos.y - susp_len
            };

            let mut susp_force = 0.0f32;
            let mut vf = 0.0f32;
            if contact {
                let compression = (SUSP_REST + WHEEL_RADIUS) - dist_to_ground;
                susp_force = (compression * 30000.0 - avel.y * 1200.0).clamp(0.0, 32000.0);

                vf = avel.dot(wf);
                let vl = avel.dot(ws);
                let normal = susp_force;

                // Longitudinal: engine drive / service brake / reverse.
                let engine_per_wheel = if front { 1700.0 } else { 2300.0 };
                let mut drive = input.throttle * engine_per_wheel;
                if input.brake > 0.0 {
                    if vf > 0.5 {
                        drive += -vf * input.brake * 2200.0;
                    } else {
                        drive += -input.brake * 900.0; // reverse
                    }
                }
                drive += -vf * 60.0; // rolling resistance

                // Lateral grip, clamped by the tyre friction circle.
                let max_lat = normal * 1.05 + 250.0;
                let lat = (-vl * 2000.0).clamp(-max_lat, max_lat);

                let mut planar = wf * drive + ws * lat;
                planar.y = 0.0;
                let max_planar = normal * 1.25 + 500.0;
                let pl = planar.length();
                if pl > max_planar && pl > 1e-5 {
                    planar = planar * (max_planar / pl);
                }
                self.add_force(attach, planar);
            }

            self.add_force(attach, Vec3::new(0.0, susp_force, 0.0));

            let w = &mut self.wheels[wi];
            w.pos = Vec3::new(apos.x, wheel_y, apos.z);
            w.forward = wf;
            w.side = ws;
            w.steer_angle = steer_angle;
            w.contact = contact;
            w.speed = vf;
        }
    }

    fn collide_node(&mut self, i: usize) {
        let r = self.nodes[i].radius;
        let mut p = self.nodes[i].pos;

        // Flat ground.
        if p.y < r {
            p.y = r;
            self.ground_contact[i] = true;
        }

        // Ramp inclined plane.
        if p.x >= RAMP_X0 - r && p.x <= RAMP_X1 + r && p.z >= RAMP_Z0 - r && p.z <= RAMP_Z1 + r {
            let slope = ramp_slope();
            let normal = Vec3::new(-slope, 1.0, 0.0).normalized();
            let surf = Vec3::new(p.x, ramp_height_at(p.x), p.z);
            let d = (p - surf).dot(normal);
            if d < r && d > -1.0 {
                p = p + normal * (r - d);
                self.ground_contact[i] = true;
            }
        }

        // Solid boxes (expanded by node radius, push out along min axis).
        for b in BOXES {
            let minx = b.min.x - r;
            let maxx = b.max.x + r;
            let miny = b.min.y - r;
            let maxy = b.max.y + r;
            let minz = b.min.z - r;
            let maxz = b.max.z + r;
            if p.x > minx && p.x < maxx && p.y > miny && p.y < maxy && p.z > minz && p.z < maxz {
                let dx0 = p.x - minx;
                let dx1 = maxx - p.x;
                let dy0 = p.y - miny;
                let dy1 = maxy - p.y;
                let dz0 = p.z - minz;
                let dz1 = maxz - p.z;
                let m = [
                    (dx0, 0u8), (dx1, 1u8), (dy0, 2u8), (dy1, 3u8), (dz0, 4u8), (dz1, 5u8),
                ]
                .iter()
                .fold((f32::MAX, 0u8), |acc, &c| {
                    if c.0 < acc.0 { c } else { acc }
                });
                match m.1 {
                    0 => p.x = minx,
                    1 => p.x = maxx,
                    2 => p.y = miny,
                    3 => {
                        p.y = maxy;
                        self.ground_contact[i] = true;
                    }
                    4 => p.z = minz,
                    _ => p.z = maxz,
                }
            }
        }

        // Soft world bounds so the car can never leave the polygon.
        const BOUND: f32 = 58.0;
        p.x = p.x.clamp(-BOUND, BOUND);
        p.z = p.z.clamp(-BOUND, BOUND);
        let _ = RAMP_HEIGHT;
        self.nodes[i].pos = p;
    }

    fn substep(&mut self, h: f32) {
        self.compute_heading();
        for f in &mut self.forces {
            *f = Vec3::zero();
        }
        self.apply_wheels(h);

        // Aerodynamic drag (linear + quadratic), per node.
        for i in 0..self.nodes.len() {
            let v = self.nodes[i].vel;
            let mass = 1.0 / self.nodes[i].inv_mass;
            let coeff = mass * 0.015 + v.length() * 0.25;
            self.forces[i] = self.forces[i] - v * coeff;
        }

        // Semi-implicit Euler integration (PBD predicts positions).
        for i in 0..self.nodes.len() {
            let accel = Vec3::new(0.0, -GRAVITY, 0.0) + self.forces[i] * self.nodes[i].inv_mass;
            let n = &mut self.nodes[i];
            n.vel = n.vel + accel * h;
            n.vel = n.vel * (1.0 / (1.0 + 0.12 * h));
            n.prev_pos = n.pos;
            n.pos = n.pos + n.vel * h;
        }

        // PBD iterations: beam distance constraints + collisions.
        for it in 0..ITERATIONS {
            for bi in 0..self.beams.len() {
                let beam = self.beams[bi];
                if beam.broken {
                    continue;
                }
                let pa = self.nodes[beam.a].pos;
                let pb = self.nodes[beam.b].pos;
                let delta = pb - pa;
                let dist = delta.length();
                if dist < 1e-6 {
                    continue;
                }
                let mut rest = beam.rest;
                let mut damage = beam.damage;
                if it == 0 {
                    let strain = (dist - rest) / beam.rest_orig.max(1e-4);
                    if strain.abs() > beam.plastic {
                        damage = (damage + (strain.abs() - beam.plastic) * 1.5).min(0.85);
                        rest += (dist - rest) * 0.30; // permanent creep
                        if strain.abs() > 0.75 {
                            self.beams[bi].broken = true;
                            self.beams[bi].damage = damage;
                            self.beams[bi].rest = rest;
                            continue;
                        }
                    }
                }
                let stiff = beam.stiffness * (1.0 - damage * 0.55);
                let wa = self.nodes[beam.a].inv_mass;
                let wb = self.nodes[beam.b].inv_mass;
                let wsum = wa + wb;
                if wsum < 1e-9 {
                    continue;
                }
                let diff = (dist - rest) / dist * stiff;
                let corr_a = delta * (diff * (wa / wsum));
                let corr_b = delta * (diff * (wb / wsum));
                self.nodes[beam.a].pos = pa + corr_a;
                self.nodes[beam.b].pos = pb - corr_b;
                if it == 0 {
                    self.beams[bi].damage = damage;
                    self.beams[bi].rest = rest;
                }
            }
            for gc in &mut self.ground_contact {
                *gc = false;
            }
            for i in 0..self.nodes.len() {
                self.collide_node(i);
            }
        }

        // Velocities from positions; scrape friction on ground contact.
        for i in 0..self.nodes.len() {
            let n = &mut self.nodes[i];
            n.vel = (n.pos - n.prev_pos) * (1.0 / h);
            if self.ground_contact[i] {
                if n.vel.y < 0.0 {
                    n.vel.y = 0.0;
                }
                n.vel.x *= 0.82;
                n.vel.z *= 0.82;
            }
        }

        // Beam axial damping (relative velocity along each beam).
        for bi in 0..self.beams.len() {
            let beam = self.beams[bi];
            if beam.broken || beam.damping <= 0.0 {
                continue;
            }
            let pa = self.nodes[beam.a].pos;
            let pb = self.nodes[beam.b].pos;
            let axis = (pb - pa).normalized();
            if axis.length_squared() < 0.5 {
                continue;
            }
            let va = self.nodes[beam.a].vel;
            let vb = self.nodes[beam.b].vel;
            let rel = (vb - va).dot(axis);
            let wa = self.nodes[beam.a].inv_mass;
            let wb = self.nodes[beam.b].inv_mass;
            let wsum = wa + wb;
            if wsum < 1e-9 {
                continue;
            }
            let imp = rel * beam.damping;
            self.nodes[beam.a].vel = va + axis * (imp * (wa / wsum));
            self.nodes[beam.b].vel = vb - axis * (imp * (wb / wsum));
        }

        // Keep prev_pos consistent with damped velocities, spin wheels.
        for n in &mut self.nodes {
            n.prev_pos = n.pos - n.vel * h;
        }
        for w in &mut self.wheels {
            if w.contact {
                w.spin += w.speed / w.radius.max(0.05) * h;
            } else {
                w.spin *= 1.0 / (1.0 + 2.0 * h);
            }
        }
        self.time += h;
    }

    pub fn step(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(0.05);
        let n = ((dt / SUBSTEP).ceil() as i32).clamp(1, 6);
        let h = dt / n as f32;
        for _ in 0..n {
            self.substep(h);
        }
    }

    // ---- snapshots for the renderer (called through JNI) ----

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn beam_count(&self) -> usize {
        self.beams.len()
    }
    pub fn face_index_count(&self) -> usize {
        self.faces.len() * 3
    }

    pub fn nodes_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.nodes.len() * 3);
        for n in &self.nodes {
            out.extend_from_slice(&[n.pos.x, n.pos.y, n.pos.z]);
        }
        out
    }

    pub fn beam_indices_flat(&self) -> Vec<i32> {
        let mut out = Vec::with_capacity(self.beams.len() * 2);
        for b in &self.beams {
            out.push(b.a as i32);
            out.push(b.b as i32);
        }
        out
    }

    /// Current (possibly plastically deformed) rest length per beam.
    pub fn beam_rest_flat(&self) -> Vec<f32> {
        self.beams.iter().map(|b| b.rest).collect()
    }

    pub fn faces_flat(&self) -> Vec<i32> {
        let mut out = Vec::with_capacity(self.faces.len() * 3);
        for f in &self.faces {
            out.extend_from_slice(&[f[0] as i32, f[1] as i32, f[2] as i32]);
        }
        out
    }

    /// Per wheel: pos(3), forward(3), side(3), spin, radius  => 11 floats.
    pub fn wheels_flat(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.wheels.len() * 11);
        for w in &self.wheels {
            out.extend_from_slice(&[w.pos.x, w.pos.y, w.pos.z]);
            out.extend_from_slice(&[w.forward.x, w.forward.y, w.forward.z]);
            out.extend_from_slice(&[w.side.x, w.side.y, w.side.z]);
            out.push(w.spin);
            out.push(w.radius);
        }
        out
    }

    /// centre(3), heading(3), side(3), forward speed  => 10 floats.
    pub fn chassis_flat(&self) -> Vec<f32> {
        let mut centre = Vec3::zero();
        let mut vel = Vec3::zero();
        for n in &self.nodes {
            centre = centre + n.pos;
            vel = vel + n.vel;
        }
        let inv = 1.0 / self.nodes.len() as f32;
        centre = centre * inv;
        vel = vel * inv;
        vec![
            centre.x, centre.y, centre.z,
            self.heading.x, self.heading.y, self.heading.z,
            self.side.x, self.side.y, self.side.z,
            vel.dot(self.heading),
        ]
    }

    pub fn centre(&self) -> Vec3 {
        let mut s = Vec3::zero();
        for n in &self.nodes {
            s = s + n.pos;
        }
        s * (1.0 / self.nodes.len() as f32)
    }
}

impl Default for Sim {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(sim: &mut Sim, seconds: f32, throttle: f32, brake: f32, steer: f32) {
        sim.set_input(throttle, brake, steer);
        let steps = (seconds * 60.0) as i32;
        for _ in 0..steps {
            sim.step(1.0 / 60.0);
        }
    }

    #[test]
    fn drives_forward_and_stays_on_ground() {
        let mut sim = Sim::new();
        let start = sim.centre();
        run(&mut sim, 2.5, 1.0, 0.0, 0.0);
        let c = sim.centre();
        assert!(c.x > start.x + 4.0, "car should move +X, moved {}", c.x - start.x);
        assert!(c.y > 0.6 && c.y < 2.2, "car centre height sane: {}", c.y);
        assert!(sim.nodes.iter().all(|n| n.pos.y > 0.1), "no node fell through ground");
    }

    #[test]
    fn steering_left_turns_toward_minus_z() {
        let mut sim = Sim::new();
        run(&mut sim, 1.0, 1.0, 0.0, 0.0);
        let x_before = sim.centre().x;
        run(&mut sim, 1.2, 1.0, 0.0, 1.0);
        let c = sim.centre();
        assert!(c.x > x_before, "still moving forward");
        assert!(c.z < -0.5, "left turn should head to -Z, z={}", c.z);
    }

    #[test]
    fn hard_stretch_causes_plastic_deformation() {
        let mut sim = Sim::new();
        // Yank the front-right lower node far away from the body.
        sim.nodes[lower_idx(4, 2)].pos.x += 1.5;
        for _ in 0..30 {
            sim.step(1.0 / 60.0);
        }
        let deformed = sim
            .beams
            .iter()
            .any(|b| b.broken || b.damage > 0.01 || (b.rest - b.rest_orig).abs() > 0.01);
        assert!(deformed, "expected plastic yielding after a hard stretch");
    }

    #[test]
    fn reset_restores_factory_shape() {
        let mut sim = Sim::new();
        run(&mut sim, 1.0, 1.0, 0.0, 0.3);
        sim.nodes[lower_idx(4, 2)].pos.x += 1.5;
        for _ in 0..10 {
            sim.step(1.0 / 60.0);
        }
        sim.reset();
        assert!(sim.beams.iter().all(|b| !b.broken && b.damage == 0.0));
        assert!(sim.beams.iter().all(|b| (b.rest - b.rest_orig).abs() < 1e-6));
        let c = sim.centre();
        assert!((c.x - SPAWN.x).abs() < 1.5 && c.z.abs() < 1.5, "back at spawn: {:?}", c);
    }

    #[test]
    fn ground_height_covers_ramp_top() {
        assert_eq!(ground_height(0.0, 0.0), 0.0);
        assert_eq!(ground_height(RAMP_X0, 0.0), 0.0);
        assert!((ground_height(RAMP_X1, 0.0) - RAMP_HEIGHT).abs() < 1e-4);
        assert!((ground_height(12.0, 0.0) - 1.5).abs() < 1e-4);
    }
}
