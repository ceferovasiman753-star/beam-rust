package com.beamrust.sim

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Soft-body vehicle physics on primitive arrays only.
 *
 * The car is a lattice of 43 point masses (sedan silhouette: long hood,
 * cabin, trunk) joined by beams (springs), solved with a Position-Based
 * Dynamics distance-constraint solver at a fixed 120 Hz step. Beams have
 * per-beam stiffness, axial damping and a
 * plastic-deformation threshold: beyond it the rest length creeps
 * permanently (crumpled bodywork) and stiffness drops; extreme strain
 * breaks the beam. Four raycast-suspension wheels apply engine, brake,
 * reverse and lateral-grip forces at the lower corner nodes. Nodes
 * collide with the ground plane, the ramp and solid boxes.
 *
 * Zero allocation in the step loop: every array is allocated once in
 * the constructor and reused. No objects are created while stepping.
 *
 * Axes: X = car forward at spawn, Y = up, Z = car right-hand side.
 */
class SoftBodySim {

    companion object {
        const val NODE_COUNT = 43
        const val LOWER_COUNT = 28
        const val LOWER_NX = 7
        const val LOWER_NZ = 4
        const val UPPER_NX = 5
        const val UPPER_NZ = 3
        const val MAX_BEAMS = 320
        const val MAX_FACE_INDICES = 1536
        const val WHEEL_COUNT = 4

        const val RAMP_X0 = 8f
        const val RAMP_X1 = 16f
        const val RAMP_Z0 = -3f
        const val RAMP_Z1 = 3f
        const val RAMP_HEIGHT = 3f
        const val RAMP_SLOPE = 0.375f // RAMP_HEIGHT / (RAMP_X1 - RAMP_X0)

        // Solid boxes, flattened: [minX,minY,minZ,maxX,maxY,maxZ] per box.
        val BOX_DATA = floatArrayOf(
            4f, 0f, -9f, 6f, 3f, -7f,        // tall crate stack
            -2f, 0f, -6f, -1f, 1f, -5f,      // small crate
            -7f, 0f, 7f, -5f, 1.2f, 9f,      // low barrier
            11f, 0f, 8f, 15f, 1f, 9f,        // long barrier
            20f, 0f, 6f, 22f, 2.5f, 8f,      // block after the ramp
            25f, 0f, -4f, 26f, 2f, 4f,       // landing wall
            -14f, 0f, -12f, -12f, 4f, -10f,  // pillar block
            2f, 0f, 12f, 4f, 1.5f, 14f,      // far barrier
            30f, 0f, -3f, 34f, 1f, 3f,       // low platform after the landing wall
            -5f, 0f, -14f, -3f, 2.2f, -12f,  // crate stack, slalom
            19f, 0f, 11f, 23f, 1.6f, 12.5f   // barrier, right-front
        )
        const val BOX_COUNT = 11

        private const val GRAVITY = 13f
        private const val SUBSTEP = 1f / 120f
        private const val ITERATIONS = 14
        private const val WHEEL_RADIUS = 0.34f
        private const val SUSP_REST = 0.68f
        private const val SUSP_MAX = 1.05f
        private const val SPAWN_X = -12f
        private const val SPAWN_DROP = 0.15f // spawn at static suspension equilibrium (no drop/bounce at t=0)
        private const val BOUND = 58f
        private const val DAMAGE_SPEED_MIN = 2.5f // below this impact speed, no denting
        private const val REST_MIN_RATIO = 0.55f  // max beam shortening from yielding
        private const val REST_MAX_RATIO = 1.35f  // max beam stretching from yielding
    }

    // Node state (structure-of-arrays, xyz interleaved).
    val pos = FloatArray(NODE_COUNT * 3)
    val prevPos = FloatArray(NODE_COUNT * 3)
    val vel = FloatArray(NODE_COUNT * 3)
    val force = FloatArray(NODE_COUNT * 3)
    private val invMass = FloatArray(NODE_COUNT)
    private val spawnPos = FloatArray(NODE_COUNT * 3)
    private val groundContact = BooleanArray(NODE_COUNT)
    private val impactCooldown = FloatArray(NODE_COUNT)  // per-node dent cooldown (s)
    private val factoryReach = FloatArray(NODE_COUNT)    // node -> neighbour-centroid distance when new
    private val neighbourSum = FloatArray(NODE_COUNT * 3)
    private val neighbourCount = IntArray(NODE_COUNT)
    private val shapeRef = FloatArray(NODE_COUNT * 3) // factory local coords, centroid-centred
    private val nodeDamage = FloatArray(NODE_COUNT)   // per-node damage 0..1 (weakens shape matching)

    // Beams.
    val beamA = IntArray(MAX_BEAMS)
    val beamB = IntArray(MAX_BEAMS)
    val beamRest = FloatArray(MAX_BEAMS)      // current (possibly yielded) rest length
    val beamRestOrig = FloatArray(MAX_BEAMS)  // factory rest length
    private val beamStiff = FloatArray(MAX_BEAMS)
    private val beamDamp = FloatArray(MAX_BEAMS)
    private val beamPlastic = FloatArray(MAX_BEAMS)
    val beamDamage = FloatArray(MAX_BEAMS) // read by the renderer for damage tinting
    private val beamBroken = BooleanArray(MAX_BEAMS)
    var beamCount = 0
        private set

    // Render triangles over the lattice.
    val faceIndices = IntArray(MAX_FACE_INDICES)
    var faceIndexCount = 0
        private set

    // Wheels: order FL, FR, RL, RR (left = -Z side facing +X).
    private val wheelAttach = IntArray(WHEEL_COUNT)
    val wheelPos = FloatArray(WHEEL_COUNT * 3)
    val wheelForward = FloatArray(WHEEL_COUNT * 3)
    val wheelSide = FloatArray(WHEEL_COUNT * 3)
    val wheelSpin = FloatArray(WHEEL_COUNT)
    val wheelRadius = FloatArray(WHEEL_COUNT)
    private val wheelSpeed = FloatArray(WHEEL_COUNT)
    private val wheelContact = BooleanArray(WHEEL_COUNT)
    private val suspDamage = FloatArray(WHEEL_COUNT) // permanent sag after bottoming-out
    private val suspPrev = FloatArray(WHEEL_COUNT)   // previous suspension force (rate limiter)
    private val drivePrev = FloatArray(WHEEL_COUNT)  // previous drive force (smoother)
    private val latPrev = FloatArray(WHEEL_COUNT)    // previous lateral force (smoother)
    private var physicsAcc = 0f // fixed-step accumulator

    // Car frame + readback for the camera.
    val heading = FloatArray(3)
    val side = FloatArray(3)
    var centerX = SPAWN_X
    var centerY = 1.4f
    var centerZ = 0f
    var forwardSpeed = 0f
    var impactShake = 0f // 0..1, set by hard impacts, decays over time (camera shake)
    var simTime = 0f

    // Input: throttle/brake 0..1, steer -1..1 (+ = left).
    var inputThrottle = 0f
    var inputBrake = 0f
    var inputSteer = 0f

    init {
        buildCar()
        reset()
    }

    fun setInput(throttle: Float, brake: Float, steer: Float) {
        inputThrottle = throttle.coerceIn(0f, 1f)
        inputBrake = brake.coerceIn(0f, 1f)
        inputSteer = steer.coerceIn(-1f, 1f)
    }

    // ------------------------------------------------------------------ setup

    private fun addBeam(local: FloatArray, a: Int, b: Int, stiff: Float, damp: Float, plastic: Float) {
        if (beamCount >= MAX_BEAMS) return
        val ax = local[a * 3]; val ay = local[a * 3 + 1]; val az = local[a * 3 + 2]
        val dx = local[b * 3] - ax; val dy = local[b * 3 + 1] - ay; val dz = local[b * 3 + 2] - az
        val rest = sqrt(dx * dx + dy * dy + dz * dz)
        val i = beamCount++
        beamA[i] = a; beamB[i] = b
        beamRest[i] = rest; beamRestOrig[i] = rest
        beamStiff[i] = stiff; beamDamp[i] = damp; beamPlastic[i] = plastic
        beamDamage[i] = 0f; beamBroken[i] = false
    }

    private fun addQuad(a: Int, b: Int, c: Int, d: Int) {
        if (faceIndexCount + 6 > MAX_FACE_INDICES) return
        faceIndices[faceIndexCount++] = a
        faceIndices[faceIndexCount++] = b
        faceIndices[faceIndexCount++] = c
        faceIndices[faceIndexCount++] = a
        faceIndices[faceIndexCount++] = c
        faceIndices[faceIndexCount++] = d
    }

    private fun addTri(a: Int, b: Int, c: Int) {
        if (faceIndexCount + 3 > MAX_FACE_INDICES) return
        faceIndices[faceIndexCount++] = a
        faceIndices[faceIndexCount++] = b
        faceIndices[faceIndexCount++] = c
    }

    private fun nearestLower(local: FloatArray, tx: Float, tz: Float): Int {
        var best = 0
        var bestD = Float.MAX_VALUE
        for (i in 0 until LOWER_COUNT) {
            val dx = local[i * 3] - tx
            val dz = local[i * 3 + 2] - tz
            val d = dx * dx + dz * dz
            if (d < bestD) { bestD = d; best = i }
        }
        return best
    }

    private fun buildCar() {
        // Local lattice, BMW E39 / 7-series style sedan silhouette:
        // lower body 7x4 (long hood, wide mid flank, tapered nose),
        // cabin 5x3 (sloped rear glass, flat roof, sloped windshield).
        // Node order: lower xi*4+zi (xi 0..6 rear->front), then upper
        // 28+xi*3+zi (xi 0..4 rear glass -> windshield).
        val local = FloatArray(NODE_COUNT * 3)
        val lowerX = floatArrayOf(-2.35f, -1.7f, -1.02f, -0.35f, 0.35f, 1.2f, 2.05f)
        val lowerHalfZ = floatArrayOf(0.80f, 0.90f, 0.94f, 0.95f, 0.95f, 0.90f, 0.78f)
        val lowerY = floatArrayOf(1.10f, 1.00f, 0.98f, 1.00f, 1.02f, 1.00f, 0.88f)
        val upperX = floatArrayOf(-1.95f, -1.05f, -0.15f, 0.6f, 1.25f)
        val upperHalfZ = floatArrayOf(0.60f, 0.70f, 0.72f, 0.70f, 0.60f)
        val upperY = floatArrayOf(1.50f, 1.74f, 1.78f, 1.74f, 1.46f)
        var idx = 0
        for (xi in 0 until LOWER_NX) {
            val half = lowerHalfZ[xi]
            for (zi in 0 until LOWER_NZ) {
                val z = -half + zi.toFloat() * (2f * half / 3f)
                local[idx * 3] = lowerX[xi]
                local[idx * 3 + 1] = lowerY[xi]
                local[idx * 3 + 2] = z
                idx++
            }
        }
        for (xi in 0 until UPPER_NX) {
            val half = upperHalfZ[xi]
            for (zi in 0 until UPPER_NZ) {
                val z = -half + zi.toFloat() * half
                local[idx * 3] = upperX[xi]
                local[idx * 3 + 1] = upperY[xi]
                local[idx * 3 + 2] = z
                idx++
            }
        }
        for (i in 0 until NODE_COUNT) {
            spawnPos[i * 3] = local[i * 3] + SPAWN_X
            spawnPos[i * 3 + 1] = local[i * 3 + 1] - SPAWN_DROP
            spawnPos[i * 3 + 2] = local[i * 3 + 2]
            invMass[i] = 1f / if (i < LOWER_COUNT) 50f else 35f
        }

        // Shape-matching reference: factory local coords relative to centroid.
        var refCx = 0f
        var refCy = 0f
        var refCz = 0f
        for (i in 0 until NODE_COUNT) {
            refCx += local[i * 3]
            refCy += local[i * 3 + 1]
            refCz += local[i * 3 + 2]
        }
        refCx /= NODE_COUNT
        refCy /= NODE_COUNT
        refCz /= NODE_COUNT
        for (i in 0 until NODE_COUNT) {
            shapeRef[i * 3] = local[i * 3] - refCx
            shapeRef[i * 3 + 1] = local[i * 3 + 1] - refCy
            shapeRef[i * 3 + 2] = local[i * 3 + 2] - refCz
        }

        // Beams: lower frame (both cell diagonals for shear stiffness).
        for (xi in 0 until 6) for (zi in 0 until 4) {
            addBeam(local, xi * 4 + zi, (xi + 1) * 4 + zi, 0.38f, 0.28f, 0.16f)
        }
        for (xi in 0 until 7) for (zi in 0 until 3) {
            addBeam(local, xi * 4 + zi, xi * 4 + zi + 1, 0.38f, 0.28f, 0.16f)
        }
        for (xi in 0 until 6) for (zi in 0 until 3) {
            addBeam(local, xi * 4 + zi, (xi + 1) * 4 + zi + 1, 0.12f, 0.10f, 0.22f)
            addBeam(local, (xi + 1) * 4 + zi, xi * 4 + zi + 1, 0.12f, 0.10f, 0.22f)
        }
        // Beams: cabin frame (both diagonals too).
        for (xi in 0 until 4) for (zi in 0 until 3) {
            addBeam(local, 28 + xi * 3 + zi, 28 + (xi + 1) * 3 + zi, 0.30f, 0.24f, 0.18f)
        }
        for (xi in 0 until 5) for (zi in 0 until 2) {
            addBeam(local, 28 + xi * 3 + zi, 28 + xi * 3 + zi + 1, 0.30f, 0.24f, 0.18f)
        }
        for (xi in 0 until 4) for (zi in 0 until 2) {
            addBeam(local, 28 + xi * 3 + zi, 28 + (xi + 1) * 3 + zi + 1, 0.10f, 0.08f, 0.24f)
            addBeam(local, 28 + (xi + 1) * 3 + zi, 28 + xi * 3 + zi + 1, 0.10f, 0.08f, 0.24f)
        }
        // Cross links cabin <-> lower frame (pillars + diagonals).
        for (ui in 0 until 15) {
            val ux = local[(28 + ui) * 3]
            val uz = local[(28 + ui) * 3 + 2]
            for (li in 0 until LOWER_COUNT) {
                val dx = abs(ux - local[li * 3])
                val dz = abs(uz - local[li * 3 + 2])
                if (dx <= 0.46f && dz <= 0.55f) {
                    addBeam(local, 28 + ui, li, 0.14f, 0.10f, 0.22f)
                }
            }
        }

        // Faces: floor (36 tris), roof (16), front/rear glass (8), sides (20).
        // The renderer colours by these fixed triangle ranges.
        for (xi in 0 until 6) for (zi in 0 until 3) {
            addQuad(xi * 4 + zi, (xi + 1) * 4 + zi, (xi + 1) * 4 + zi + 1, xi * 4 + zi + 1)
        }
        for (xi in 0 until 4) for (zi in 0 until 2) {
            addQuad(28 + xi * 3 + zi, 28 + (xi + 1) * 3 + zi, 28 + (xi + 1) * 3 + zi + 1, 28 + xi * 3 + zi + 1)
        }
        for (zi in 0 until 2) {
            // Windshield panel: nose row (xi=6) -> upper front row (xi=4).
            addQuad(6 * 4 + zi, 6 * 4 + zi + 1, 28 + 4 * 3 + zi + 1, 28 + 4 * 3 + zi)
            // Rear glass panel: tail row (xi=0) -> upper rear row (xi=0).
            addQuad(zi + 1, zi, 28 + zi, 28 + zi + 1)
        }
        for (ziSide in 0 until 4 step 3) {
            val uzi = if (ziSide == 0) 0 else 2
            for (xi in 0 until 4) {
                val a = nearestLower(local, local[(28 + xi * 3 + uzi) * 3], local[(28 + xi * 3 + uzi) * 3 + 2])
                val b = nearestLower(local, local[(28 + (xi + 1) * 3 + uzi) * 3], local[(28 + (xi + 1) * 3 + uzi) * 3 + 2])
                addQuad(a, b, 28 + (xi + 1) * 3 + uzi, 28 + xi * 3 + uzi)
            }
            addTri(ziSide, 4 + ziSide, 28 + uzi)
            addTri(24 + ziSide, 28 + 12 + uzi, 20 + ziSide)
        }

        // Wheel attach nodes: front axle xi=5, rear axle xi=1.
        // FL=20, FR=23, RL=4, RR=7.
        wheelAttach[0] = 20; wheelAttach[1] = 23; wheelAttach[2] = 4; wheelAttach[3] = 7
        for (i in 0 until WHEEL_COUNT) wheelRadius[i] = WHEEL_RADIUS

        // Factory reach: distance from each node to its neighbours' centroid.
        // Used to clamp deformation so the lattice can dent but not explode.
        val sum = FloatArray(NODE_COUNT * 3)
        val cnt = IntArray(NODE_COUNT)
        for (bi in 0 until beamCount) {
            val a = beamA[bi]; val b = beamB[bi]
            sum[a * 3] += local[b * 3]; sum[a * 3 + 1] += local[b * 3 + 1]; sum[a * 3 + 2] += local[b * 3 + 2]
            sum[b * 3] += local[a * 3]; sum[b * 3 + 1] += local[a * 3 + 1]; sum[b * 3 + 2] += local[a * 3 + 2]
            cnt[a]++; cnt[b]++
        }
        for (i in 0 until NODE_COUNT) {
            if (cnt[i] > 0) {
                val inv = 1f / cnt[i]
                val dx = local[i * 3] - sum[i * 3] * inv
                val dy = local[i * 3 + 1] - sum[i * 3 + 1] * inv
                val dz = local[i * 3 + 2] - sum[i * 3 + 2] * inv
                factoryReach[i] = sqrt(dx * dx + dy * dy + dz * dz)
            }
        }
    }

    fun reset() {
        for (i in 0 until NODE_COUNT * 3) {
            pos[i] = spawnPos[i]
            prevPos[i] = spawnPos[i]
            vel[i] = 0f
            force[i] = 0f
        }
        for (i in 0 until beamCount) {
            beamRest[i] = beamRestOrig[i]
            beamDamage[i] = 0f
            beamBroken[i] = false
        }
        impactCooldown.fill(0f)
        nodeDamage.fill(0f)
        suspDamage.fill(0f)
        suspPrev.fill(6100f) // start at static equilibrium force: no drop/bounce on spawn or reset
        drivePrev.fill(0f)
        latPrev.fill(0f)
        physicsAcc = 0f
        impactShake = 0f
        for (wi in 0 until WHEEL_COUNT) {
            val a = wheelAttach[wi] * 3
            wheelPos[wi * 3] = pos[a]
            wheelPos[wi * 3 + 1] = pos[a + 1] - SUSP_REST
            wheelPos[wi * 3 + 2] = pos[a + 2]
            wheelForward[wi * 3] = 1f; wheelForward[wi * 3 + 1] = 0f; wheelForward[wi * 3 + 2] = 0f
            wheelSide[wi * 3] = 0f; wheelSide[wi * 3 + 1] = 0f; wheelSide[wi * 3 + 2] = 1f
            wheelSpin[wi] = 0f
            wheelSpeed[wi] = 0f
            wheelContact[wi] = false
        }
        heading[0] = 1f; heading[1] = 0f; heading[2] = 0f
        side[0] = 0f; side[1] = 0f; side[2] = 1f
        inputThrottle = 0f; inputBrake = 0f; inputSteer = 0f
        updateCentre()
    }

    // ------------------------------------------------------------------ scene queries

    fun rampHeightAt(x: Float): Float {
        val t = ((x - RAMP_X0) / (RAMP_X1 - RAMP_X0)).coerceIn(0f, 1f)
        return t * RAMP_HEIGHT
    }

    fun groundHeight(x: Float, z: Float): Float {
        var h = 0f
        if (x >= RAMP_X0 && x <= RAMP_X1 && z >= RAMP_Z0 && z <= RAMP_Z1) {
            val rh = rampHeightAt(x)
            if (rh > h) h = rh
        }
        for (i in 0 until BOX_COUNT) {
            val o = i * 6
            if (x >= BOX_DATA[o] && x <= BOX_DATA[o + 3] && z >= BOX_DATA[o + 2] && z <= BOX_DATA[o + 5]) {
                if (BOX_DATA[o + 4] > h) h = BOX_DATA[o + 4]
            }
        }
        return h
    }

    // ------------------------------------------------------------------ stepping

    private fun computeHeading() {
        // Front lower row xi=6: nodes 24,25,26,27. Rear row xi=0: nodes 0,1,2,3.
        val fx = (pos[72] + pos[75] + pos[78] + pos[81]) / 4f
        val fz = (pos[74] + pos[77] + pos[80] + pos[83]) / 4f
        val rx = (pos[0] + pos[3] + pos[6] + pos[9]) / 4f
        val rz = (pos[2] + pos[5] + pos[8] + pos[11]) / 4f
        val dx = fx - rx
        val dz = fz - rz
        val len = sqrt(dx * dx + dz * dz)
        if (len > 0.1f) {
            heading[0] = dx / len
            heading[2] = dz / len
        }
        heading[1] = 0f
        // side = heading x up = (-hz, 0, hx)
        side[0] = -heading[2]
        side[1] = 0f
        side[2] = heading[0]
    }

    private fun updateCentre() {
        var sx = 0f; var sy = 0f; var sz = 0f
        var vx = 0f; var vy = 0f; var vz = 0f
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            sx += pos[o]; sy += pos[o + 1]; sz += pos[o + 2]
            vx += vel[o]; vy += vel[o + 1]; vz += vel[o + 2]
        }
        val inv = 1f / NODE_COUNT
        centerX = sx * inv; centerY = sy * inv; centerZ = sz * inv
        val avx = vx * inv
        val avz = vz * inv
        forwardSpeed = avx * heading[0] + avz * heading[2]
    }

    /**
     * Plastic crush around a contact node: yields every beam touching the
     * node (rest length creeps toward the deformed length, clamped to
     * [0.55x, 1.35x] of factory), damages them, and pushes neighbouring
     * nodes inward along -normal so the dent propagates. The caller also
     * displaces the contact node itself. No allocations.
     */
    private fun crushAround(node: Int, nx: Float, ny: Float, nz: Float, dent: Float, strength: Float, shrinkRest: Boolean) {
        if (strength > impactShake) impactShake = strength
        impactCooldown[node] = 0.30f
        nodeDamage[node] = (nodeDamage[node] + 0.25f + 0.55f * strength).coerceAtMost(1f)
        for (bi in 0 until beamCount) {
            val a = beamA[bi]
            val b = beamB[bi]
            if (a != node && b != node) continue
            var newRest: Float
            if (shrinkRest) {
                newRest = beamRest[bi] * (1f - 0.10f * strength)
            } else {
                val ao = a * 3
                val bo = b * 3
                val dx = pos[bo] - pos[ao]
                val dy = pos[bo + 1] - pos[ao + 1]
                val dz = pos[bo + 2] - pos[ao + 2]
                val dist = sqrt(dx * dx + dy * dy + dz * dz)
                newRest = beamRest[bi] + (dist - beamRest[bi]) * (0.18f + 0.42f * strength)
            }
            beamRest[bi] = newRest.coerceIn(beamRestOrig[bi] * REST_MIN_RATIO, beamRestOrig[bi] * REST_MAX_RATIO)
            beamDamage[bi] = (beamDamage[bi] + 0.08f + 0.30f * strength).coerceAtMost(0.9f)
        }
        val push = dent * 0.45f
        for (bi in 0 until beamCount) {
            val a = beamA[bi]
            val b = beamB[bi]
            var other = -1
            if (a == node) other = b
            if (b == node) other = a
            if (other < 0) continue
            val oo = other * 3
            pos[oo] -= nx * push
            pos[oo + 1] -= ny * push
            pos[oo + 2] -= nz * push
            nodeDamage[other] = (nodeDamage[other] + 0.15f + 0.35f * strength).coerceAtMost(1f)
        }
    }

    /**
     * Shape matching: pull nodes toward the factory shape placed at the
     * current centroid in the car's current heading/side/up frame. This is
     * what stops the body accordioning under acceleration/braking forces:
     * undamaged nodes are held almost rigidly (k~0.40/substep), while
     * damaged nodes are barely held (k~0.04) so real dents persist via
     * the yielded beams. Zero allocation, primitive loops only.
     */
    private fun shapeMatch() {
        var cx = 0f
        var cy = 0f
        var cz = 0f
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            cx += pos[o]
            cy += pos[o + 1]
            cz += pos[o + 2]
        }
        cx /= NODE_COUNT
        cy /= NODE_COUNT
        cz /= NODE_COUNT

        // Full 3D body basis: forward = front row - rear row (includes
        // pitch on ramps/jumps), side = forward x world-up, up = side x fwd.
        var fwdX = heading[0]
        var fwdY = 0f
        var fwdZ = heading[2]
        run {
            var fx = pos[72] + pos[75] + pos[78] + pos[81]
            var fy = pos[73] + pos[76] + pos[79] + pos[82]
            var fz = pos[74] + pos[77] + pos[80] + pos[83]
            var rx2 = pos[0] + pos[3] + pos[6] + pos[9]
            var ry2 = pos[1] + pos[4] + pos[7] + pos[10]
            var rz2 = pos[2] + pos[5] + pos[8] + pos[11]
            fx -= rx2
            fy -= ry2
            fz -= rz2
            val flen = sqrt(fx * fx + fy * fy + fz * fz)
            if (flen > 1e-4f) {
                fwdX = fx / flen
                fwdY = fy / flen
                fwdZ = fz / flen
            }
        }
        var sideX = -fwdZ
        var sideY = 0f
        var sideZ = fwdX
        val slen = sqrt(sideX * sideX + sideZ * sideZ)
        if (slen > 1e-4f) {
            sideX /= slen
            sideZ /= slen
        } else {
            sideX = side[0]
            sideY = side[1]
            sideZ = side[2]
        }
        var ux = sideY * fwdZ - sideZ * fwdY
        var uy = sideZ * fwdX - sideX * fwdZ
        var uz = sideX * fwdY - sideY * fwdX
        val ulen = sqrt(ux * ux + uy * uy + uz * uz)
        if (ulen > 1e-4f) {
            ux /= ulen
            uy /= ulen
            uz /= ulen
        } else {
            ux = 0f
            uy = 1f
            uz = 0f
        }

        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            val rx = shapeRef[o]
            val ry = shapeRef[o + 1]
            val rz = shapeRef[o + 2]
            val tx = cx + fwdX * rx + ux * ry + sideX * rz
            val ty = cy + fwdY * rx + uy * ry + sideY * rz
            val tz = cz + fwdZ * rx + uz * ry + sideZ * rz
            val ddx = tx - pos[o]
            val ddy = ty - pos[o + 1]
            val ddz = tz - pos[o + 2]
            val dlen = sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
            // Strict deformation radius from the rigid factory shape:
            // undamaged nodes stay within 0.12 m, damaged ones may dent
            // up to 0.47 m. This makes stretching/accordion under normal
            // driving impossible while real impact dents persist.
            val maxDev = 0.12f + nodeDamage[i] * 0.35f
            if (dlen > maxDev && dlen > 1e-6f) {
                val s = maxDev / dlen
                pos[o] = tx - ddx * s
                pos[o + 1] = ty - ddy * s
                pos[o + 2] = tz - ddz * s
            } else {
                var kk = 0.40f * (1f - nodeDamage[i] * 0.9f)
                // Cap shape-matching travel per substep (<= ~5 m/s implied).
                val maxCorr = 0.04f
                if (dlen > maxCorr && dlen > 1e-6f) {
                    val capK = maxCorr / dlen
                    if (capK < kk) kk = capK
                }
                pos[o] += ddx * kk
                pos[o + 1] += ddy * kk
                pos[o + 2] += ddz * kk
            }
        }
    }

    /** Clamp every node's distance to its neighbours' centroid (anti-explosion). */
    private fun limitDeformation() {
        neighbourSum.fill(0f)
        neighbourCount.fill(0)
        for (bi in 0 until beamCount) {
            if (beamBroken[bi]) continue
            val a = beamA[bi]
            val b = beamB[bi]
            val ao = a * 3
            val bo = b * 3
            neighbourSum[ao] += pos[bo]; neighbourSum[ao + 1] += pos[bo + 1]; neighbourSum[ao + 2] += pos[bo + 2]
            neighbourSum[bo] += pos[ao]; neighbourSum[bo + 1] += pos[ao + 1]; neighbourSum[bo + 2] += pos[ao + 2]
            neighbourCount[a]++
            neighbourCount[b]++
        }
        for (i in 0 until NODE_COUNT) {
            val cnt = neighbourCount[i]
            if (cnt <= 0) continue
            val o = i * 3
            val inv = 1f / cnt
            val cx = neighbourSum[o] * inv
            val cy = neighbourSum[o + 1] * inv
            val cz = neighbourSum[o + 2] * inv
            val dx = pos[o] - cx
            val dy = pos[o + 1] - cy
            val dz = pos[o + 2] - cz
            val len = sqrt(dx * dx + dy * dy + dz * dz)
            val maxLen = factoryReach[i] * 1.45f + 0.12f
            if (len > maxLen && len > 1e-6f) {
                val k = maxLen / len
                pos[o] = cx + dx * k
                pos[o + 1] = cy + dy * k
                pos[o + 2] = cz + dz * k
            }
        }
    }

    private fun applyWheels(h: Float) {
        val hx = heading[0]; val hz = heading[2]
        val sx0 = side[0]; val sz0 = side[2]
        for (wi in 0 until WHEEL_COUNT) {
            val front = wi < 2
            val nodeIdx = wheelAttach[wi]
            val a = nodeIdx * 3
            // Longitudinal neighbours in the same lower row (nodeIdx +/- 4):
            // wheel forces are split 50/25/25 across the attach node and its
            // two neighbours, removing single-node force spikes and the
            // pitch/roll bouncing they caused.
            val n1o = a - 12
            val n2o = a + 12
            val ax = pos[a]; val ay = pos[a + 1]; val az = pos[a + 2]
            val avx = vel[a]; val avy = vel[a + 1]; val avz = vel[a + 2]

            val steerAngle = if (front) inputSteer * 0.55f else 0f
            val c = cos(steerAngle.toDouble()).toFloat()
            val s = sin(steerAngle.toDouble()).toFloat()
            // Rotate heading/side about +Y (positive angle turns toward -Z = left).
            val wfx = hx * c + hz * s
            val wfz = -hx * s + hz * c
            val wsx = sx0 * c + sz0 * s
            val wsz = -sx0 * s + sz0 * c

            val gh = groundHeight(ax, az)
            val distToGround = ay - gh
            val suspLen = (distToGround - WHEEL_RADIUS).coerceIn(0.25f, SUSP_MAX)
            val contact = distToGround <= SUSP_REST + WHEEL_RADIUS + 0.05f
            val wheelY = if (contact) gh + WHEEL_RADIUS else ay - suspLen

            var suspForce = 0f
            var vf = 0f
            if (contact) {
                val dmg = suspDamage[wi]
                val effRest = SUSP_REST - dmg * 0.18f
                val compression = (effRest + WHEEL_RADIUS) - distToGround
                // Stiffer spring + much stronger damping than before: the old
                // setup was heavily underdamped and bounced on flat ground.
                val suspRaw = (compression * 36000f * (1f - dmg * 0.35f) - avy * 3200f).coerceIn(0f, 26000f)
                // Rate-limit force changes between substeps (no force spikes).
                val suspDeltaMax = 60000f * h
                suspForce = suspRaw.coerceIn(suspPrev[wi] - suspDeltaMax, suspPrev[wi] + suspDeltaMax)
                suspPrev[wi] = suspForce

                // Bottoming-out on a hard landing: permanent suspension sag
                // plus plastic yielding of the beams around the attach node.
                if (compression > 0.30f && avy < -3f) {
                    val st = ((-avy - 3f) / 8f).coerceIn(0f, 1f)
                    suspDamage[wi] = (dmg + 0.10f + st * 0.25f).coerceAtMost(0.8f)
                    crushAround(nodeIdx, 0f, 1f, 0f, 0.03f + st * 0.08f, st, true)
                }

                vf = (avx * wfx + avz * wfz).coerceIn(-35f, 35f)
                val vl = (avx * wsx + avz * wsz).coerceIn(-35f, 35f)

                val enginePerWheel = if (front) 2200f else 2800f
                var drive = inputThrottle * enginePerWheel
                if (inputBrake > 0f) {
                    if (vf > 0.5f) drive += -vf * inputBrake * 2600f
                    else drive += -inputBrake * 1100f // reverse
                }
                drive += -vf * 60f // rolling resistance
                val driveDeltaMax = 18000f * h
                drive = drive.coerceIn(drivePrev[wi] - driveDeltaMax, drivePrev[wi] + driveDeltaMax)
                drivePrev[wi] = drive

                val maxLat = suspForce * 1.05f + 250f
                var lat = (-vl * 2600f).coerceIn(-maxLat, maxLat)
                val latDeltaMax = 60000f * h
                lat = lat.coerceIn(latPrev[wi] - latDeltaMax, latPrev[wi] + latDeltaMax)
                latPrev[wi] = lat

                var px = wfx * drive + wsx * lat
                var pz = wfz * drive + wsz * lat
                val plen = sqrt(px * px + pz * pz)
                val maxPlanar = suspForce * 1.25f + 500f
                if (plen > maxPlanar && plen > 1e-5f) {
                    val k = maxPlanar / plen
                    px *= k; pz *= k
                }
                force[a] += px * 0.5f
                force[a + 2] += pz * 0.5f
                force[n1o] += px * 0.25f
                force[n1o + 2] += pz * 0.25f
                force[n2o] += px * 0.25f
                force[n2o + 2] += pz * 0.25f
            } else {
                suspPrev[wi] = 0f
                drivePrev[wi] = 0f
                latPrev[wi] = 0f
            }
            force[a + 1] += suspForce * 0.5f
            force[n1o + 1] += suspForce * 0.25f
            force[n2o + 1] += suspForce * 0.25f

            val wo = wi * 3
            wheelPos[wo] = ax; wheelPos[wo + 1] = wheelY; wheelPos[wo + 2] = az
            wheelForward[wo] = wfx; wheelForward[wo + 1] = 0f; wheelForward[wo + 2] = wfz
            wheelSide[wo] = wsx; wheelSide[wo + 1] = 0f; wheelSide[wo + 2] = wsz
            wheelSpeed[wi] = vf
            wheelContact[wi] = contact
        }
    }

    private fun collideNode(i: Int, registerImpact: Boolean) {
        val r = if (i < LOWER_COUNT) 0.20f else 0.17f
        val o = i * 3
        var x = pos[o]; var y = pos[o + 1]; var z = pos[o + 2]

        // Flat ground. Impact speed = approach velocity along the normal.
        if (y < r) {
            y = r
            groundContact[i] = true
            if (registerImpact && impactCooldown[i] <= 0f) {
                val imp = -vel[o + 1]
                if (imp > DAMAGE_SPEED_MIN) {
                    val st = ((imp - DAMAGE_SPEED_MIN) / 9f).coerceIn(0f, 1f)
                    val dent = 0.04f + st * 0.16f
                    crushAround(i, 0f, 1f, 0f, dent, st, false)
                    y -= dent
                }
            }
        }

        // Ramp inclined plane.
        if (x >= RAMP_X0 - r && x <= RAMP_X1 + r && z >= RAMP_Z0 - r && z <= RAMP_Z1 + r) {
            val invLen = 1f / sqrt(1f + RAMP_SLOPE * RAMP_SLOPE)
            val nx = -RAMP_SLOPE * invLen
            val ny = invLen
            val surfY = rampHeightAt(x)
            val d = (y - surfY) * ny
            if (d < r && d > -1f) {
                val push = r - d
                x += nx * push
                y += ny * push
                groundContact[i] = true
                if (registerImpact && impactCooldown[i] <= 0f) {
                    val imp = -(vel[o] * nx + vel[o + 1] * ny)
                    if (imp > DAMAGE_SPEED_MIN) {
                        val st = ((imp - DAMAGE_SPEED_MIN) / 9f).coerceIn(0f, 1f)
                        val dent = 0.04f + st * 0.16f
                        crushAround(i, nx, ny, 0f, dent, st, false)
                        x -= nx * dent
                        y -= ny * dent
                    }
                }
            }
        }

        // Solid boxes (expanded by node radius, min-axis push-out).
        for (bi in 0 until BOX_COUNT) {
            val bo = bi * 6
            val minx = BOX_DATA[bo] - r
            val maxx = BOX_DATA[bo + 3] + r
            val miny = BOX_DATA[bo + 1] - r
            val maxy = BOX_DATA[bo + 4] + r
            val minz = BOX_DATA[bo + 2] - r
            val maxz = BOX_DATA[bo + 5] + r
            if (x > minx && x < maxx && y > miny && y < maxy && z > minz && z < maxz) {
                val dx0 = x - minx; val dx1 = maxx - x
                val dy0 = y - miny; val dy1 = maxy - y
                val dz0 = z - minz; val dz1 = maxz - z
                var minPen = dx0; var axis = 0
                if (dx1 < minPen) { minPen = dx1; axis = 1 }
                if (dy0 < minPen) { minPen = dy0; axis = 2 }
                if (dy1 < minPen) { minPen = dy1; axis = 3 }
                if (dz0 < minPen) { minPen = dz0; axis = 4 }
                if (dz1 < minPen) { axis = 5 }
                var nnx = 0f
                var nny = 0f
                var nnz = 0f
                when (axis) {
                    0 -> { x = minx; nnx = -1f }
                    1 -> { x = maxx; nnx = 1f }
                    2 -> { y = miny; nny = -1f }
                    3 -> { y = maxy; nny = 1f; groundContact[i] = true }
                    4 -> { z = minz; nnz = -1f }
                    else -> { z = maxz; nnz = 1f }
                }
                if (registerImpact && impactCooldown[i] <= 0f) {
                    val imp = -(vel[o] * nnx + vel[o + 1] * nny + vel[o + 2] * nnz)
                    if (imp > DAMAGE_SPEED_MIN) {
                        val st = ((imp - DAMAGE_SPEED_MIN) / 9f).coerceIn(0f, 1f)
                        val dent = 0.04f + st * 0.16f
                        crushAround(i, nnx, nny, nnz, dent, st, false)
                        x -= nnx * dent
                        y -= nny * dent
                        z -= nnz * dent
                    }
                }
            }
        }

        x = x.coerceIn(-BOUND, BOUND)
        z = z.coerceIn(-BOUND, BOUND)
        pos[o] = x; pos[o + 1] = y; pos[o + 2] = z
    }

    private fun substep(h: Float) {
        computeHeading()
        for (i in 0 until NODE_COUNT) {
            if (impactCooldown[i] > 0f) {
                impactCooldown[i] -= h
                if (impactCooldown[i] < 0f) impactCooldown[i] = 0f
            }
        }
        force.fill(0f)
        applyWheels(h)

        // Aerodynamic drag per node.
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            val vx = vel[o]; val vy = vel[o + 1]; val vz = vel[o + 2]
            val speed = sqrt(vx * vx + vy * vy + vz * vz)
            val coeff = (1f / invMass[i]) * 0.015f + speed * 0.25f
            force[o] -= vx * coeff
            force[o + 1] -= vy * coeff
            force[o + 2] -= vz * coeff
        }

        // Integrate (semi-implicit Euler prediction for PBD).
        val dampFactor = 1f / (1f + 0.22f * h)
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            val invM = invMass[i]
            vel[o] = (vel[o] + force[o] * invM * h) * dampFactor
            vel[o + 1] = (vel[o + 1] + (force[o + 1] * invM - GRAVITY) * h) * dampFactor
            vel[o + 2] = (vel[o + 2] + force[o + 2] * invM * h) * dampFactor
            prevPos[o] = pos[o]; prevPos[o + 1] = pos[o + 1]; prevPos[o + 2] = pos[o + 2]
            pos[o] += vel[o] * h
            pos[o + 1] += vel[o + 1] * h
            pos[o + 2] += vel[o + 2] * h
        }

        // PBD beam constraints + collisions.
        for (it in 0 until ITERATIONS) {
            for (bi in 0 until beamCount) {
                if (beamBroken[bi]) continue
                val a = beamA[bi]; val b = beamB[bi]
                val ao = a * 3; val bo = b * 3
                val dx = pos[bo] - pos[ao]
                val dy = pos[bo + 1] - pos[ao + 1]
                val dz = pos[bo + 2] - pos[ao + 2]
                val dist = sqrt(dx * dx + dy * dy + dz * dz)
                if (dist < 1e-6f) continue

                var rest = beamRest[bi]
                var damage = beamDamage[bi]
                if (it == 0) {
                    val strain = (dist - rest) / beamRestOrig[bi]
                    val astrain = abs(strain)
                    if (astrain > beamPlastic[bi]) {
                        damage = (damage + (astrain - beamPlastic[bi]) * 1.5f).coerceAtMost(0.85f)
                        nodeDamage[a] = (nodeDamage[a] + 0.12f).coerceAtMost(1f)
                        nodeDamage[b] = (nodeDamage[b] + 0.12f).coerceAtMost(1f)
                        rest += (dist - rest) * 0.30f // permanent deformation
                        rest = rest.coerceIn(beamRestOrig[bi] * REST_MIN_RATIO, beamRestOrig[bi] * REST_MAX_RATIO)
                        if (astrain > 0.75f) {
                            beamBroken[bi] = true
                            beamDamage[bi] = damage
                            beamRest[bi] = rest
                            continue
                        }
                    }
                }
                val stiff = beamStiff[bi] * (1f - damage * 0.55f)
                val wa = invMass[a]; val wb = invMass[b]
                val wsum = wa + wb
                if (wsum < 1e-9f) continue
                val diff = (dist - rest) / dist * stiff
                // Cap the positional correction per iteration: a stretched
                // beam must never teleport nodes (explosive velocity spike
                // when velocities are re-derived from positions).
                var corrScale = 1f
                val corrMag = abs(dist - rest) * stiff
                if (corrMag > 0.08f) corrScale = 0.08f / corrMag
                val ca = diff * (wa / wsum) * corrScale
                val cb = diff * (wb / wsum) * corrScale
                pos[ao] += dx * ca; pos[ao + 1] += dy * ca; pos[ao + 2] += dz * ca
                pos[bo] -= dx * cb; pos[bo + 1] -= dy * cb; pos[bo + 2] -= dz * cb
                if (it == 0) {
                    beamDamage[bi] = damage
                    beamRest[bi] = rest
                }
            }
            groundContact.fill(false)
            for (i in 0 until NODE_COUNT) collideNode(i, it == 0)
        }

        // Shape matching holds the rigid factory silhouette during normal
        // driving (damaged zones stay dented); then re-collide so the
        // correction can never push a node into the ground/obstacles,
        // and clamp reach so the lattice can never explode or invert.
        shapeMatch()
        for (i in 0 until NODE_COUNT) collideNode(i, false)
        limitDeformation()

        // Velocities from positions (+ scrape friction when touching ground).
        val invH = 1f / h
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            vel[o] = (pos[o] - prevPos[o]) * invH
            vel[o + 1] = (pos[o + 1] - prevPos[o + 1]) * invH
            vel[o + 2] = (pos[o + 2] - prevPos[o + 2]) * invH
            if (groundContact[i]) {
                if (vel[o + 1] < 0f) vel[o + 1] = 0f
                vel[o] *= 0.94f
                vel[o + 2] *= 0.94f
            }
        }

        // Axial beam damping.
        for (bi in 0 until beamCount) {
            if (beamBroken[bi]) continue
            val damp = beamDamp[bi]
            if (damp <= 0f) continue
            val a = beamA[bi]; val b = beamB[bi]
            val ao = a * 3; val bo = b * 3
            var dx = pos[bo] - pos[ao]
            var dy = pos[bo + 1] - pos[ao + 1]
            var dz = pos[bo + 2] - pos[ao + 2]
            val len = sqrt(dx * dx + dy * dy + dz * dz)
            if (len < 1e-6f) continue
            dx /= len; dy /= len; dz /= len
            val rel = (vel[bo] - vel[ao]) * dx + (vel[bo + 1] - vel[ao + 1]) * dy + (vel[bo + 2] - vel[ao + 2]) * dz
            val wa = invMass[a]; val wb = invMass[b]
            val wsum = wa + wb
            if (wsum < 1e-9f) continue
            val imp = rel * damp
            val ca = imp * (wa / wsum)
            val cb = imp * (wb / wsum)
            vel[ao] += dx * ca; vel[ao + 1] += dy * ca; vel[ao + 2] += dz * ca
            vel[bo] -= dx * cb; vel[bo + 1] -= dy * cb; vel[bo + 2] -= dz * cb
        }

        // Cap node velocity per component and in magnitude: no spikes,
        // no launch-into-orbit glitches. Upward speed is capped hardest
        // so the car can jump off the ramp but never rocket into the sky.
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            vel[o] = vel[o].coerceIn(-33f, 33f)
            vel[o + 2] = vel[o + 2].coerceIn(-33f, 33f)
            vel[o + 1] = vel[o + 1].coerceIn(-30f, 15f)

            // Soft height limiter: above ~6 m over the local surface the
            // vertical velocity is gently pulled back down; far above
            // that, upward motion is cancelled outright. The car can
            // still fly off the ramp, but never leaves the scene or
            // hangs frozen in the air.
            val gh = groundHeight(pos[o], pos[o + 2])
            val above = pos[o + 1] - gh
            if (above > 6f) {
                vel[o + 1] -= (above - 6f) * 5f * h
                if (above > 18f && vel[o + 1] > 0f) vel[o + 1] = 0f
            }

            val sp2 = vel[o] * vel[o] + vel[o + 1] * vel[o + 1] + vel[o + 2] * vel[o + 2]
            if (sp2 > 1296f) {
                val k = 36f / sqrt(sp2)
                vel[o] *= k
                vel[o + 1] *= k
                vel[o + 2] *= k
            }
        }

        // Sync prevPos with damped velocities, spin wheels.
        for (i in 0 until NODE_COUNT) {
            val o = i * 3
            prevPos[o] = pos[o] - vel[o] * h
            prevPos[o + 1] = pos[o + 1] - vel[o + 1] * h
            prevPos[o + 2] = pos[o + 2] - vel[o + 2] * h
        }
        for (wi in 0 until WHEEL_COUNT) {
            if (wheelContact[wi]) {
                wheelSpin[wi] += wheelSpeed[wi] / WHEEL_RADIUS * h
            } else {
                wheelSpin[wi] *= 1f / (1f + 2f * h)
            }
        }

        impactShake *= 1f / (1f + 5f * h)
        simTime += h
        computeHeading()
        updateCentre()
    }

    fun step(dtRaw: Float) {
        if (dtRaw.isNaN() || dtRaw <= 0f) return
        // Fixed 120 Hz physics with an accumulator: frame-rate jitter can
        // no longer change the effective step size (a source of bouncing).
        physicsAcc += if (dtRaw > 0.1f) 0.1f else dtRaw
        var steps = 0
        while (physicsAcc >= SUBSTEP && steps < 8) {
            substep(SUBSTEP)
            physicsAcc -= SUBSTEP
            steps++
        }
        if (physicsAcc >= SUBSTEP) physicsAcc = 0f // drop backlog, avoid spiral of death
    }
}
