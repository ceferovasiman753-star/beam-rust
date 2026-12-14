package com.beamrust.sim

import android.opengl.GLES30 as G
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * OpenGL ES 3.0 renderer with Lambert diffuse + Phong specular lighting.
 *
 * Per-frame work is allocation-free: all vertex buffers, matrices and
 * scratch arrays are preallocated, and [onDrawFrame] only fills them with
 * primitive values. Static scene geometry is built once per surface.
 *
 * Vertex format (9 floats): position xyz, normal xyz, colour rgb.
 * Zero normals mark unlit geometry (lines / points).
 */
class GLRenderer(
    private val sim: SoftBodySim,
    private val input: InputState,
    private val density: Float,
    private val onSpeedKmh: (Int) -> Unit
) : GLSurfaceView.Renderer {

    @Volatile var highQuality = true
    @Volatile var resetRequested = false

    /** 0 = chase (third person), 1 = cockpit, 2 = hood/bonnet. */
    @Volatile var cameraMode = 0

    fun applyCameraMode(mode: Int) {
        cameraMode = mode
        snapCamera = true
    }

    private var program = 0
    private var vbo = 0
    private var uMvp = -1
    private var uCamPos = -1
    private var surfaceW = 1
    private var surfaceH = 1

    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)
    private var byteBuffer: ByteBuffer = ByteBuffer.allocateDirect(1 shl 19).order(ByteOrder.nativeOrder())

    // Static geometry.
    private var groundVerts = FloatArray(0)
    private var gridHighVerts = FloatArray(0)
    private var gridLowVerts = FloatArray(0)
    private var sceneVerts = FloatArray(0)
    private var edgeVerts = FloatArray(0)

    // Dynamic car/wheel buffers + beam rest-length lookup (built once per surface).
    private var faceVerts = FloatArray(0)
    private var faceVertCount = 0
    private var wheelVerts = FloatArray(0)
    private var spokeVerts = FloatArray(0)
    private var detailVerts = FloatArray(0)
    private var detailVertCount = 0
    private var glassVerts = FloatArray(0)
    private var glassVertCount = 0
    private var detailOut: FloatArray = FloatArray(0)
    private val detailPos = FloatArray(MAX_DETAIL_POINTS * 3)
    private val beamRestOrig = HashMap<Int, Float>()
    private val beamIndexByKey = HashMap<Int, Int>()

    // Camera.
    private val camPos = FloatArray(3)
    private val camTarget = FloatArray(3)
    private var camUpX = 0f
    private var camUpY = 1f
    private var camUpZ = 0f
    private var snapCamera = true
    private var steerSmooth = 0f
    private var speedSmooth = 0f

    /** Free-look offsets from camera swipe: yaw>0 = look right, pitch>0 = look down. */
    @Volatile var camLookYaw = 0f
    @Volatile var camLookPitch = 0f

    fun addCamLook(dYaw: Float, dPitch: Float) {
        camLookYaw = (camLookYaw + dYaw).coerceIn(-1.4f, 1.4f)
        camLookPitch = (camLookPitch + dPitch).coerceIn(-0.7f, 0.9f)
    }

    fun resetCamLook() {
        camLookYaw = 0f
        camLookPitch = 0f
    }

    private var lastFrameNs = 0L
    private var lastSpeed = -1

    companion object {
        private const val TAG = "BeamRust-GL"
        private const val STRIDE = 9
        private const val MAX_DETAIL_POINTS = 128
        private const val MAX_DETAIL_VERTS = 384
        private const val WHEEL_SEGMENTS = 14
        private val WHEEL_STEP = (2.0 * Math.PI / WHEEL_SEGMENTS).toFloat()
    }

    // ------------------------------------------------------------------ lifecycle

    override fun onSurfaceCreated(
        gl: javax.microedition.khronos.opengles.GL10?,
        config: javax.microedition.khronos.egl.EGLConfig?
    ) {
        G.glClearColor(0.53f, 0.70f, 0.86f, 1.0f)
        G.glEnable(G.GL_DEPTH_TEST)
        G.glDisable(G.GL_CULL_FACE)
        program = createProgram()
        uMvp = G.glGetUniformLocation(program, "uMvp")
        uCamPos = G.glGetUniformLocation(program, "uCamPos")
        val buffers = IntArray(1)
        G.glGenBuffers(1, buffers, 0)
        vbo = buffers[0]

        groundVerts = buildGround()
        gridHighVerts = buildGrid(2f)
        gridLowVerts = buildGrid(5f)
        sceneVerts = buildScene()
        edgeVerts = buildEdges()

        beamRestOrig.clear()
        beamIndexByKey.clear()
        var i = 0
        while (i < sim.beamCount) {
            val a = sim.beamA[i]
            val b = sim.beamB[i]
            val lo = if (a < b) a else b
            val hi = if (a < b) b else a
            beamRestOrig[lo * 100000 + hi] = sim.beamRestOrig[i]
            beamIndexByKey[lo * 100000 + hi] = i
            i++
        }

        faceVerts = FloatArray(sim.faceIndexCount * STRIDE)
        wheelVerts = FloatArray(SoftBodySim.WHEEL_COUNT * 2 * WHEEL_SEGMENTS * 3 * STRIDE)
        spokeVerts = FloatArray(SoftBodySim.WHEEL_COUNT * 2 * 2 * STRIDE)
        detailVerts = FloatArray(MAX_DETAIL_VERTS * STRIDE)
        glassVerts = FloatArray(MAX_DETAIL_VERTS * STRIDE)
        detailOut = detailVerts

        camPos[0] = -22f; camPos[1] = 5.2f; camPos[2] = 0f
        camTarget[0] = -9f; camTarget[1] = 1.4f; camTarget[2] = 0f
        snapCamera = true
    }

    override fun onSurfaceChanged(
        gl: javax.microedition.khronos.opengles.GL10?,
        width: Int,
        height: Int
    ) {
        surfaceW = if (width > 0) width else 1
        surfaceH = if (height > 0) height else 1
        G.glViewport(0, 0, surfaceW, surfaceH)
    }

    // ------------------------------------------------------------------ frame (zero allocation)

    override fun onDrawFrame(gl: javax.microedition.khronos.opengles.GL10?) {
        val nowNs = System.nanoTime()
        var dt = 1f / 60f
        if (lastFrameNs != 0L) {
            dt = ((nowNs - lastFrameNs) / 1e9f).coerceIn(0f, 0.05f)
        }
        lastFrameNs = nowNs

        if (resetRequested) {
            resetRequested = false
            sim.reset()
            speedSmooth = 0f
            snapCamera = true
        }

        val throttle = if (input.gas) 1f else 0f
        val brake = if (input.brake) 1f else 0f
        var steerTarget = input.steerAxis
        if (input.left) steerTarget += 1f
        if (input.right) steerTarget -= 1f
        steerTarget = steerTarget.coerceIn(-1f, 1f)
        // Smooth the wheel: swipe release (and button taps) centre gradually.
        val steerK = (1.0 - exp(-12.0 * dt.toDouble())).toFloat()
        steerSmooth += (steerTarget - steerSmooth) * steerK
        sim.setInput(throttle, brake, steerSmooth)
        sim.step(dt)

        // Lightly smoothed speedometer: physics micro-spikes never make
        // the readout jump between 1 and 135 km/h frame to frame.
        val kmhRaw = abs(sim.forwardSpeed * 3.6f)
        val speedK = (1.0 - exp(-8.0 * dt.toDouble())).toFloat()
        speedSmooth += (kmhRaw - speedSmooth) * speedK
        val kmh = speedSmooth.roundToInt()
        if (kmh != lastSpeed) {
            lastSpeed = kmh
            onSpeedKmh(kmh)
        }

        updateCamera(dt)
        var fov = 60f
        if (cameraMode == 1) fov = 62f
        if (cameraMode == 2) fov = 68f
        Matrix.perspectiveM(proj, 0, fov, surfaceW.toFloat() / surfaceH.toFloat(), 0.1f, 400f)
        Matrix.setLookAtM(
            view, 0,
            camPos[0], camPos[1], camPos[2],
            camTarget[0], camTarget[1], camTarget[2],
            camUpX, camUpY, camUpZ
        )
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

        G.glClear(G.GL_COLOR_BUFFER_BIT or G.GL_DEPTH_BUFFER_BIT)
        G.glUseProgram(program)
        G.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
        G.glUniform3f(uCamPos, camPos[0], camPos[1], camPos[2])

        drawBuffer(groundVerts, G.GL_TRIANGLES)
        drawBuffer(if (highQuality) gridHighVerts else gridLowVerts, G.GL_LINES)
        drawBuffer(sceneVerts, G.GL_TRIANGLES)
        if (highQuality) drawBuffer(edgeVerts, G.GL_LINES)

        // Surfaces only: filled body panels in both quality modes.
        // No wireframe overlay, no node markers/points anywhere.
        fillFaceVerts()
        drawBuffer(faceVerts, G.GL_TRIANGLES, faceVertCount)
        if (highQuality) {
            fillDetailVerts()
            drawBuffer(detailVerts, G.GL_TRIANGLES, detailVertCount)
            // Glass panels are hidden in cockpit mode so the windshield
            // never blocks the driver's view.
            if (cameraMode != 1) {
                drawBuffer(glassVerts, G.GL_TRIANGLES, glassVertCount)
            }
        }
        fillWheelVerts()
        drawBuffer(wheelVerts, G.GL_TRIANGLES)
        drawBuffer(spokeVerts, G.GL_LINES)

        G.glUseProgram(0)
    }

    private fun updateCamera(dt: Float) {
        val hx = sim.heading[0]
        val hz = sim.heading[2]
        val sxv = sim.side[0]
        val szv = sim.side[2]

        // Car up = (upper row average) - (lower row average), normalised.
        var upX = 0f
        var upY = 1f
        var upZ = 0f
        var lux = 0f
        var luy = 0f
        var luz = 0f
        var i = 0
            while (i < SoftBodySim.LOWER_COUNT) {
                lux += sim.pos[i * 3]; luy += sim.pos[i * 3 + 1]; luz += sim.pos[i * 3 + 2]
                i++
            }
            var uux = 0f
            var uuy = 0f
            var uuz = 0f
            i = SoftBodySim.LOWER_COUNT
            while (i < SoftBodySim.NODE_COUNT) {
                uux += sim.pos[i * 3]; uuy += sim.pos[i * 3 + 1]; uuz += sim.pos[i * 3 + 2]
                i++
            }
            var dx = uux / 15f - lux / 28f
            var dy = uuy / 15f - luy / 28f
            var dz = uuz / 15f - luz / 28f
            val len = sqrt(dx * dx + dy * dy + dz * dz)
            if (len > 1e-4f) {
                dx /= len; dy /= len; dz /= len
                upX = dx; upY = dy; upZ = dz
            }
        // Free-look direction: heading rotated by -camLookYaw about +Y
        // (positive yaw = dragged right = look right toward +side).
        val lookCos = cos(camLookYaw.toDouble()).toFloat()
        val lookSin = sin(camLookYaw.toDouble()).toFloat()
        val lookHx = hx * lookCos - hz * lookSin
        val lookHz = hx * lookSin + hz * lookCos

        val speedAbs = abs(sim.forwardSpeed)
        var desiredX: Float
        var desiredY: Float
        var desiredZ: Float
        var targetX: Float
        var targetY: Float
        var targetZ: Float
        var smoothPos = 4.0
        var smoothTarget = 9.0

        if (cameraMode == 1) {
            // Cockpit: just behind the windshield header (upper roof-front
            // row xi=3, nodes 37,38,39). Follows roof deformation directly,
            // plus a small shake proportional to the last impact strength.
            // The eye sits well behind the glass plane; glass faces are not
            // drawn in this mode, so the road/hood stay fully visible.
            val fx = (sim.pos[111] + sim.pos[114] + sim.pos[117]) / 3f
            val fy = (sim.pos[112] + sim.pos[115] + sim.pos[118]) / 3f
            val fz = (sim.pos[113] + sim.pos[116] + sim.pos[119]) / 3f
            val shake = sim.impactShake
            val shakeY = sin(sim.simTime * 37f).toDouble().toFloat() * shake * 0.045f
            val shakeS = cos(sim.simTime * 43f).toDouble().toFloat() * shake * 0.03f
            desiredX = fx - hx * 0.55f + sxv * shakeS
            desiredY = fy - upY * 0.02f + shakeY
            desiredZ = fz - hz * 0.55f + szv * shakeS
            val pitchDrop = 0.25f + camLookPitch * 3f
            targetX = desiredX + lookHx * 10f - upX * pitchDrop
            targetY = desiredY - upY * pitchDrop
            targetZ = desiredZ + lookHz * 10f - upZ * pitchDrop
            val cockpitGround = sim.groundHeight(targetX, targetZ) + 0.4f
            if (targetY < cockpitGround) targetY = cockpitGround
            camUpX = upX; camUpY = upY; camUpZ = upZ
            smoothPos = 18.0
            smoothTarget = 22.0
        } else if (cameraMode == 2) {
            // Hood cam: just above the hood between the front axle row
            // (xi=5, nodes 20..23) and the nose, looking forward along the
            // hood at the road. Eye/aim are clamped above the local surface
            // so the view can never point into the floor or the sky.
            val fx = (sim.pos[60] + sim.pos[63] + sim.pos[66] + sim.pos[69]) / 4f
            val fy = (sim.pos[61] + sim.pos[64] + sim.pos[67] + sim.pos[70]) / 4f
            val fz = (sim.pos[62] + sim.pos[65] + sim.pos[68] + sim.pos[71]) / 4f
            desiredX = fx + lookHx * 0.45f + upX * 0.62f
            desiredY = fy + upY * 0.62f
            desiredZ = fz + lookHz * 0.45f + upZ * 0.62f
            val eyeGround = sim.groundHeight(desiredX, desiredZ) + 0.8f
            if (desiredY < eyeGround) desiredY = eyeGround
            val pitchDropHood = 0.18f + camLookPitch * 2.5f
            targetX = desiredX + lookHx * 12f - upX * pitchDropHood
            targetY = desiredY - upY * pitchDropHood
            targetZ = desiredZ + lookHz * 12f - upZ * pitchDropHood
            val hoodGround = sim.groundHeight(targetX, targetZ) + 0.5f
            if (targetY < hoodGround) targetY = hoodGround
            camUpX = upX; camUpY = upY; camUpZ = upZ
            smoothPos = 15.0
            smoothTarget = 20.0
        } else {
            // Chase cam: behind/above, pulls back and rises with speed.
            // Free-look rotates the orbit position and the look target.
            val dist = (10f + speedAbs * 0.10f).coerceAtMost(13f)
            val height = 4.0f + speedAbs * 0.03f
            desiredX = sim.centerX - lookHx * dist
            desiredY = sim.centerY + height + camLookPitch * 3f
            desiredZ = sim.centerZ - lookHz * dist
            targetX = sim.centerX + lookHx * 3f
            targetY = sim.centerY + 0.7f - camLookPitch * 1.5f
            targetZ = sim.centerZ + lookHz * 3f
            camUpX = 0f; camUpY = 1f; camUpZ = 0f
        }

        if (snapCamera) {
            camPos[0] = desiredX; camPos[1] = desiredY; camPos[2] = desiredZ
            camTarget[0] = targetX; camTarget[1] = targetY; camTarget[2] = targetZ
            snapCamera = false
            return
        }
        val kp = (1.0 - exp(-smoothPos * dt.toDouble())).toFloat()
        val kt = (1.0 - exp(-smoothTarget * dt.toDouble())).toFloat()
        camPos[0] += (desiredX - camPos[0]) * kp
        camPos[1] += (desiredY - camPos[1]) * kp
        camPos[2] += (desiredZ - camPos[2]) * kp
        camTarget[0] += (targetX - camTarget[0]) * kt
        camTarget[1] += (targetY - camTarget[1]) * kt
        camTarget[2] += (targetZ - camTarget[2]) * kt
    }

    // ------------------------------------------------------------------ per-frame buffer fills

    private fun putVert(out: FloatArray, vertIndex: Int, x: Float, y: Float, z: Float,
                        nx: Float, ny: Float, nz: Float, r: Float, g: Float, b: Float) {
        val o = vertIndex * STRIDE
        out[o] = x; out[o + 1] = y; out[o + 2] = z
        out[o + 3] = nx; out[o + 4] = ny; out[o + 5] = nz
        out[o + 6] = r; out[o + 7] = g; out[o + 8] = b
    }

    private fun edgeStrain(a: Int, b: Int): Float {
        val lo = if (a < b) a else b
        val hi = if (a < b) b else a
        val key = lo * 100000 + hi
        val rest = beamRestOrig[key] ?: return 0f
        if (rest <= 1e-5f) return 0f
        val ao = a * 3; val bo = b * 3
        val dx = sim.pos[ao] - sim.pos[bo]
        val dy = sim.pos[ao + 1] - sim.pos[bo + 1]
        val dz = sim.pos[ao + 2] - sim.pos[bo + 2]
        val len = sqrt(dx * dx + dy * dy + dz * dz)
        var s = abs(len - rest) / rest
        // Permanent yielding stays visibly "damaged" even after the
        // lattice settles onto its crept rest lengths.
        val bi = beamIndexByKey[key] ?: -1
        if (bi >= 0) {
            val dmgStrain = sim.beamDamage[bi] * 0.4f
            if (dmgStrain > s) s = dmgStrain
        }
        return s
    }

    private fun fillFaceVerts() {
        var v = 0
        var f = 0
        var tri = 0
        val count = sim.faceIndexCount
        while (f < count) {
            val a = sim.faceIndices[f]
            val b = sim.faceIndices[f + 1]
            val c = sim.faceIndices[f + 2]
            val ao = a * 3; val bo = b * 3; val co = c * 3
            val ax = sim.pos[ao]; val ay = sim.pos[ao + 1]; val az = sim.pos[ao + 2]
            val abx = sim.pos[bo] - ax; val aby = sim.pos[bo + 1] - ay; val abz = sim.pos[bo + 2] - az
            val acx = sim.pos[co] - ax; val acy = sim.pos[co + 1] - ay; val acz = sim.pos[co + 2] - az
            var nx = aby * acz - abz * acy
            var ny = abz * acx - abx * acz
            var nz = abx * acy - aby * acx
            val nl = sqrt(nx * nx + ny * ny + nz * nz)
            if (nl > 1e-6f) {
                nx /= nl; ny /= nl; nz /= nl
            } else {
                nx = 0f; ny = 1f; nz = 0f
            }
            var s = edgeStrain(a, b)
            val s2 = edgeStrain(b, c)
            if (s2 > s) s = s2
            val s3 = edgeStrain(c, a)
            if (s3 > s) s = s3
            val t = (s / 0.35f).coerceIn(0f, 1f)
            // Base colour by zone (face order fixed in SoftBodySim.buildCar):
            // tris 0-35 floor, 36-51 roof, 52-59 windshield/rear glass, 60+ sides.
            var br = 0.85f
            var bg = 0.32f
            var bb = 0.05f
            if (tri < 36) {
                br = 0.13f; bg = 0.13f; bb = 0.15f
            } else if (tri < 52) {
                br = 0.78f; bg = 0.26f; bb = 0.04f
            } else if (tri < 60) {
                br = 0.06f; bg = 0.13f; bb = 0.20f
            }
            // In cockpit mode the windshield/rear-glass tris are skipped
            // entirely so nothing blocks the road ahead of the driver.
            val skipTri = cameraMode == 1 && tri >= 52 && tri < 60
            if (!skipTri) {
                val r = br + (1f - br) * t
                val g = bg + (0.05f - bg) * t
                val bl = bb + (0.02f - bb) * t
                putVert(faceVerts, v, ax, ay, az, nx, ny, nz, r, g, bl); v++
                putVert(faceVerts, v, sim.pos[bo], sim.pos[bo + 1], sim.pos[bo + 2], nx, ny, nz, r, g, bl); v++
                putVert(faceVerts, v, sim.pos[co], sim.pos[co + 1], sim.pos[co + 2], nx, ny, nz, r, g, bl); v++
            }
            f += 3
            tri++
        }
        faceVertCount = v * STRIDE
    }

    // ------------------------------------------------------------------ car detail panels
    // Extra recognisable-car panels (hood, glass, roof, bumpers, lights,
    // skirts, mirrors). Every vertex is a blend of live physics nodes, so
    // the detail skin dents and twists exactly with the soft-body lattice.
    // All scratch/detail buffers are preallocated: zero allocation per frame.

    private fun setDetailPoint(id: Int, n0: Int, w0: Float, n1: Int, w1: Float, ox: Float, oy: Float, oz: Float) {
        val o = id * 3
        val a = n0 * 3
        val b = n1 * 3
        detailPos[o] = sim.pos[a] * w0 + sim.pos[b] * w1 + ox
        detailPos[o + 1] = sim.pos[a + 1] * w0 + sim.pos[b + 1] * w1 + oy
        detailPos[o + 2] = sim.pos[a + 2] * w0 + sim.pos[b + 2] * w1 + oz
    }

    private fun detailTri(v: Int, p0: Int, p1: Int, p2: Int, r: Float, g: Float, b: Float, ox: Float, oy: Float, oz: Float): Int {
        if (v + 3 > MAX_DETAIL_VERTS) return v
        val a = p0 * 3
        val bb = p1 * 3
        val c = p2 * 3
        val ax = detailPos[a]; val ay = detailPos[a + 1]; val az = detailPos[a + 2]
        val abx = detailPos[bb] - ax; val aby = detailPos[bb + 1] - ay; val abz = detailPos[bb + 2] - az
        val acx = detailPos[c] - ax; val acy = detailPos[c + 1] - ay; val acz = detailPos[c + 2] - az
        var nx = aby * acz - abz * acy
        var ny = abz * acx - abx * acz
        var nz = abx * acy - aby * acx
        val nl = sqrt(nx * nx + ny * ny + nz * nz)
        if (nl > 1e-6f) {
            nx /= nl; ny /= nl; nz /= nl
        } else {
            nx = 0f; ny = 1f; nz = 0f
        }
        val off = 0.025f
        val oxOff = ox * off; val oyOff = oy * off; val ozOff = oz * off
        putVert(detailOut, v, ax + oxOff, ay + oyOff, az + ozOff, nx, ny, nz, r, g, b)
        putVert(detailOut, v + 1, detailPos[bb] + oxOff, detailPos[bb + 1] + oyOff, detailPos[bb + 2] + ozOff, nx, ny, nz, r, g, b)
        putVert(detailOut, v + 2, detailPos[c] + oxOff, detailPos[c + 1] + oyOff, detailPos[c + 2] + ozOff, nx, ny, nz, r, g, b)
        return v + 3
    }

    private fun detailQuad(v: Int, p0: Int, p1: Int, p2: Int, p3: Int, r: Float, g: Float, b: Float, ox: Float, oy: Float, oz: Float): Int {
        var nv = detailTri(v, p0, p1, p2, r, g, b, ox, oy, oz)
        nv = detailTri(nv, p0, p2, p3, r, g, b, ox, oy, oz)
        return nv
    }

    /** Detail point anchored to a wheel centre (for wheel-arch trim panels). */
    private fun setWheelDetailPoint(id: Int, wi: Int, fwdOff: Float, upOff: Float, sideOff: Float, upX: Float, upY: Float, upZ: Float) {
        val wo = wi * 3
        var fx = sim.wheelForward[wo]
        var fy = sim.wheelForward[wo + 1]
        var fz = sim.wheelForward[wo + 2]
        var sx = sim.wheelSide[wo]
        var sy = sim.wheelSide[wo + 1]
        var sz = sim.wheelSide[wo + 2]
        val fl = sqrt(fx * fx + fy * fy + fz * fz)
        if (fl > 1e-4f) {
            fx /= fl; fy /= fl; fz /= fl
        } else {
            fx = 1f; fy = 0f; fz = 0f
        }
        val sl = sqrt(sx * sx + sy * sy + sz * sz)
        if (sl > 1e-4f) {
            sx /= sl; sy /= sl; sz /= sl
        } else {
            sx = 0f; sy = 0f; sz = 1f
        }
        val o = id * 3
        detailPos[o] = sim.wheelPos[wo] + fx * fwdOff + upX * upOff + sx * sideOff
        detailPos[o + 1] = sim.wheelPos[wo + 1] + fy * fwdOff + upY * upOff + sy * sideOff
        detailPos[o + 2] = sim.wheelPos[wo + 2] + fz * fwdOff + upZ * upOff + sz * sideOff
    }

    private fun fillDetailVerts() {
        val hx = sim.heading[0]
        val hz = sim.heading[2]
        val sxv = sim.side[0]
        val szv = sim.side[2]

        // Body up from lower/upper row averages.
        var upX = 0f
        var upY = 1f
        var upZ = 0f
        var lux = 0f
        var luy = 0f
        var luz = 0f
        var i = 0
            while (i < SoftBodySim.LOWER_COUNT) {
                lux += sim.pos[i * 3]; luy += sim.pos[i * 3 + 1]; luz += sim.pos[i * 3 + 2]
                i++
            }
            var uux = 0f
            var uuy = 0f
            var uuz = 0f
            i = SoftBodySim.LOWER_COUNT
            while (i < SoftBodySim.NODE_COUNT) {
                uux += sim.pos[i * 3]; uuy += sim.pos[i * 3 + 1]; uuz += sim.pos[i * 3 + 2]
                i++
            }
            var dx = uux / 15f - lux / 28f
            var dy = uuy / 15f - luy / 28f
            var dz = uuz / 15f - luz / 28f
            val len = sqrt(dx * dx + dy * dy + dz * dz)
            if (len > 1e-4f) {
                dx /= len; dy /= len; dz /= len
                upX = dx; upY = dy; upZ = dz
            }
        val hintTopX = hx * 0.35f + upX * 0.9f
        val hintTopY = upY * 0.9f
        val hintTopZ = hz * 0.35f + upZ * 0.9f

        // Hood (nose row xi=6 -> windshield base blends with xi=5/upper xi=4).
        setDetailPoint(0, 24, 1f, 24, 0f, 0f, upY * 0.02f, 0f)
        setDetailPoint(1, 25, 0.5f, 26, 0.5f, 0f, upY * 0.02f, 0f)
        setDetailPoint(2, 27, 1f, 27, 0f, 0f, upY * 0.02f, 0f)
        setDetailPoint(3, 20, 0.55f, 40, 0.45f, 0f, upY * 0.02f, 0f)
        setDetailPoint(4, 21, 0.55f, 41, 0.45f, 0f, upY * 0.02f, 0f)
        setDetailPoint(5, 23, 0.55f, 42, 0.45f, 0f, upY * 0.02f, 0f)
        // Windshield top edge = upper roof-front row xi=3.
        setDetailPoint(6, 37, 1f, 37, 0f, 0f, 0f, 0f)
        setDetailPoint(7, 38, 1f, 38, 0f, 0f, 0f, 0f)
        setDetailPoint(8, 39, 1f, 39, 0f, 0f, 0f, 0f)
        // Roof mid row xi=2.
        setDetailPoint(9, 34, 1f, 34, 0f, 0f, 0f, 0f)
        setDetailPoint(10, 35, 1f, 35, 0f, 0f, 0f, 0f)
        setDetailPoint(11, 36, 1f, 36, 0f, 0f, 0f, 0f)
        // Rear glass base (upper xi=0 blends to lower xi=1) / top (upper xi=1).
        setDetailPoint(12, 28, 0.45f, 4, 0.55f, 0f, upY * 0.02f, 0f)
        setDetailPoint(13, 29, 0.45f, 6, 0.55f, 0f, upY * 0.02f, 0f)
        setDetailPoint(14, 30, 0.45f, 7, 0.55f, 0f, upY * 0.02f, 0f)
        setDetailPoint(15, 31, 1f, 31, 0f, 0f, 0f, 0f)
        setDetailPoint(16, 32, 1f, 32, 0f, 0f, 0f, 0f)
        setDetailPoint(17, 33, 1f, 33, 0f, 0f, 0f, 0f)
        // Side windows: top edge (cabin side rows) + mid blends to lower side row.
        setDetailPoint(18, 28, 1f, 28, 0f, 0f, 0f, 0f)
        setDetailPoint(19, 31, 1f, 31, 0f, 0f, 0f, 0f)
        setDetailPoint(20, 34, 1f, 34, 0f, 0f, 0f, 0f)
        setDetailPoint(21, 37, 1f, 37, 0f, 0f, 0f, 0f)
        setDetailPoint(22, 40, 1f, 40, 0f, 0f, 0f, 0f)
        setDetailPoint(23, 28, 0.5f, 4, 0.5f, 0f, 0f, 0f)
        setDetailPoint(24, 31, 0.5f, 8, 0.5f, 0f, 0f, 0f)
        setDetailPoint(25, 34, 0.5f, 12, 0.5f, 0f, 0f, 0f)
        setDetailPoint(26, 37, 0.5f, 16, 0.5f, 0f, 0f, 0f)
        setDetailPoint(27, 40, 0.5f, 20, 0.5f, 0f, 0f, 0f)
        setDetailPoint(28, 30, 1f, 30, 0f, 0f, 0f, 0f)
        setDetailPoint(29, 33, 1f, 33, 0f, 0f, 0f, 0f)
        setDetailPoint(30, 36, 1f, 36, 0f, 0f, 0f, 0f)
        setDetailPoint(31, 39, 1f, 39, 0f, 0f, 0f, 0f)
        setDetailPoint(32, 42, 1f, 42, 0f, 0f, 0f, 0f)
        setDetailPoint(33, 30, 0.5f, 7, 0.5f, 0f, 0f, 0f)
        setDetailPoint(34, 33, 0.5f, 11, 0.5f, 0f, 0f, 0f)
        setDetailPoint(35, 36, 0.5f, 15, 0.5f, 0f, 0f, 0f)
        setDetailPoint(36, 39, 0.5f, 19, 0.5f, 0f, 0f, 0f)
        setDetailPoint(37, 42, 0.5f, 23, 0.5f, 0f, 0f, 0f)
        // Front bumper (protrudes along heading): top/bottom rows of xi=6.
        setDetailPoint(38, 24, 1f, 24, 0f, hx * 0.20f, 0f, hz * 0.20f)
        setDetailPoint(39, 25, 1f, 25, 0f, hx * 0.20f, 0f, hz * 0.20f)
        setDetailPoint(40, 26, 1f, 26, 0f, hx * 0.20f, 0f, hz * 0.20f)
        setDetailPoint(41, 27, 1f, 27, 0f, hx * 0.20f, 0f, hz * 0.20f)
        setDetailPoint(42, 24, 1f, 24, 0f, hx * 0.24f, -upY * 0.30f, hz * 0.24f)
        setDetailPoint(43, 25, 1f, 25, 0f, hx * 0.24f, -upY * 0.30f, hz * 0.24f)
        setDetailPoint(44, 26, 1f, 26, 0f, hx * 0.24f, -upY * 0.30f, hz * 0.24f)
        setDetailPoint(45, 27, 1f, 27, 0f, hx * 0.24f, -upY * 0.30f, hz * 0.24f)
        // Rear bumper: rows of xi=0.
        setDetailPoint(46, 0, 1f, 0, 0f, -hx * 0.20f, 0f, -hz * 0.20f)
        setDetailPoint(47, 1, 1f, 1, 0f, -hx * 0.20f, 0f, -hz * 0.20f)
        setDetailPoint(48, 2, 1f, 2, 0f, -hx * 0.20f, 0f, -hz * 0.20f)
        setDetailPoint(49, 3, 1f, 3, 0f, -hx * 0.20f, 0f, -hz * 0.20f)
        setDetailPoint(50, 0, 1f, 0, 0f, -hx * 0.24f, -upY * 0.30f, -hz * 0.24f)
        setDetailPoint(51, 1, 1f, 1, 0f, -hx * 0.24f, -upY * 0.30f, -hz * 0.24f)
        setDetailPoint(52, 2, 1f, 2, 0f, -hx * 0.24f, -upY * 0.30f, -hz * 0.24f)
        setDetailPoint(53, 3, 1f, 3, 0f, -hx * 0.24f, -upY * 0.30f, -hz * 0.24f)
        // Headlights.
        setDetailPoint(54, 24, 0.7f, 25, 0.3f, hx * 0.23f, upY * 0.02f, hz * 0.23f)
        setDetailPoint(55, 27, 0.7f, 26, 0.3f, hx * 0.23f, upY * 0.02f, hz * 0.23f)
        setDetailPoint(56, 24, 0.7f, 25, 0.3f, hx * 0.24f, -upY * 0.14f, hz * 0.24f)
        setDetailPoint(57, 27, 0.7f, 26, 0.3f, hx * 0.24f, -upY * 0.14f, hz * 0.24f)
        // Taillights.
        setDetailPoint(58, 0, 0.7f, 1, 0.3f, -hx * 0.23f, upY * 0.02f, -hz * 0.23f)
        setDetailPoint(59, 3, 0.7f, 2, 0.3f, -hx * 0.23f, upY * 0.02f, -hz * 0.23f)
        setDetailPoint(60, 0, 0.7f, 1, 0.3f, -hx * 0.24f, -upY * 0.14f, -hz * 0.24f)
        setDetailPoint(61, 3, 0.7f, 2, 0.3f, -hx * 0.24f, -upY * 0.14f, -hz * 0.24f)
        // Grille (kidney centre).
        setDetailPoint(62, 24, 0.35f, 25, 0.65f, hx * 0.24f, 0f, hz * 0.24f)
        setDetailPoint(63, 27, 0.35f, 26, 0.65f, hx * 0.24f, 0f, hz * 0.24f)
        setDetailPoint(64, 24, 0.35f, 25, 0.65f, hx * 0.25f, -upY * 0.16f, hz * 0.25f)
        setDetailPoint(65, 27, 0.35f, 26, 0.65f, hx * 0.25f, -upY * 0.16f, hz * 0.25f)
        // Side skirts (left = -side, right = +side), 7 points along each flank.
        setDetailPoint(66, 0, 1f, 0, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(67, 4, 1f, 4, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(68, 8, 1f, 8, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(69, 12, 1f, 12, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(70, 16, 1f, 16, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(71, 20, 1f, 20, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(72, 24, 1f, 24, 0f, -sxv * 0.05f, 0f, -szv * 0.05f)
        setDetailPoint(73, 0, 1f, 0, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(74, 4, 1f, 4, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(75, 8, 1f, 8, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(76, 12, 1f, 12, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(77, 16, 1f, 16, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(78, 20, 1f, 20, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(79, 24, 1f, 24, 0f, -sxv * 0.06f, -upY * 0.28f, -szv * 0.06f)
        setDetailPoint(80, 3, 1f, 3, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(81, 7, 1f, 7, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(82, 11, 1f, 11, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(83, 15, 1f, 15, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(84, 19, 1f, 19, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(85, 23, 1f, 23, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(86, 27, 1f, 27, 0f, sxv * 0.05f, 0f, szv * 0.05f)
        setDetailPoint(87, 3, 1f, 3, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        setDetailPoint(88, 7, 1f, 7, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        setDetailPoint(89, 11, 1f, 11, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        setDetailPoint(90, 15, 1f, 15, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        setDetailPoint(91, 19, 1f, 19, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        setDetailPoint(92, 23, 1f, 23, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        setDetailPoint(93, 27, 1f, 27, 0f, sxv * 0.06f, -upY * 0.28f, szv * 0.06f)
        // Mirrors at the A-pillar bases (upper xi=4 corners, nodes 40/42).
        setDetailPoint(94, 40, 1f, 40, 0f, -sxv * 0.24f, upY * 0.06f, -szv * 0.24f)
        setDetailPoint(95, 40, 1f, 40, 0f, -sxv * 0.24f, -upY * 0.10f, -szv * 0.24f)
        setDetailPoint(96, 40, 1f, 40, 0f, -sxv * 0.24f - hx * 0.16f, upY * 0.06f, -szv * 0.24f - hz * 0.16f)
        setDetailPoint(97, 40, 1f, 40, 0f, -sxv * 0.24f - hx * 0.16f, -upY * 0.10f, -szv * 0.24f - hz * 0.16f)
        setDetailPoint(98, 42, 1f, 42, 0f, sxv * 0.24f, upY * 0.06f, szv * 0.24f)
        setDetailPoint(99, 42, 1f, 42, 0f, sxv * 0.24f, -upY * 0.10f, szv * 0.24f)
        setDetailPoint(100, 42, 1f, 42, 0f, sxv * 0.24f - hx * 0.16f, upY * 0.06f, szv * 0.24f - hz * 0.16f)
        setDetailPoint(101, 42, 1f, 42, 0f, sxv * 0.24f - hx * 0.16f, -upY * 0.10f, szv * 0.24f - hz * 0.16f)

        // Wheel-arch trim points (per wheel: outer arc 3 + inner arc 3).
        var wiArch = 0
        while (wiArch < SoftBodySim.WHEEL_COUNT) {
            val outward = if (wiArch == 0 || wiArch == 2) -0.20f else 0.20f
            val b = 102 + wiArch * 6
            setWheelDetailPoint(b, wiArch, 0.42f, 0.08f, outward, upX, upY, upZ)
            setWheelDetailPoint(b + 1, wiArch, 0f, 0.44f, outward, upX, upY, upZ)
            setWheelDetailPoint(b + 2, wiArch, -0.42f, 0.08f, outward, upX, upY, upZ)
            setWheelDetailPoint(b + 3, wiArch, 0.34f, 0.06f, outward, upX, upY, upZ)
            setWheelDetailPoint(b + 4, wiArch, 0f, 0.36f, outward, upX, upY, upZ)
            setWheelDetailPoint(b + 5, wiArch, -0.34f, 0.06f, outward, upX, upY, upZ)
            wiArch++
        }

        detailOut = detailVerts
        var v = 0
        // Hood + roof (always drawn).
        v = detailQuad(v, 0, 1, 4, 3, 0.85f, 0.32f, 0.05f, hintTopX, hintTopY, hintTopZ)
        v = detailQuad(v, 1, 2, 5, 4, 0.85f, 0.32f, 0.05f, hintTopX, hintTopY, hintTopZ)
        v = detailQuad(v, 6, 7, 10, 9, 0.78f, 0.26f, 0.04f, hintTopX, hintTopY, hintTopZ)
        v = detailQuad(v, 7, 8, 11, 10, 0.78f, 0.26f, 0.04f, hintTopX, hintTopY, hintTopZ)
        // Glass (separate buffer, hidden in cockpit mode).
        detailOut = glassVerts
        var gv = 0
        gv = detailQuad(gv, 3, 4, 7, 6, 0.05f, 0.12f, 0.20f, hintTopX, hintTopY, hintTopZ)
        gv = detailQuad(gv, 4, 5, 8, 7, 0.05f, 0.12f, 0.20f, hintTopX, hintTopY, hintTopZ)
        gv = detailQuad(gv, 15, 16, 13, 12, 0.05f, 0.12f, 0.20f, hintTopX, hintTopY, hintTopZ)
        gv = detailQuad(gv, 16, 17, 14, 13, 0.05f, 0.12f, 0.20f, hintTopX, hintTopY, hintTopZ)
        gv = detailQuad(gv, 18, 19, 24, 23, 0.05f, 0.12f, 0.20f, -sxv, 0f, -szv)
        gv = detailQuad(gv, 19, 20, 25, 24, 0.05f, 0.12f, 0.20f, -sxv, 0f, -szv)
        gv = detailQuad(gv, 20, 21, 26, 25, 0.05f, 0.12f, 0.20f, -sxv, 0f, -szv)
        gv = detailQuad(gv, 21, 22, 27, 26, 0.05f, 0.12f, 0.20f, -sxv, 0f, -szv)
        gv = detailQuad(gv, 28, 29, 34, 33, 0.05f, 0.12f, 0.20f, sxv, 0f, szv)
        gv = detailQuad(gv, 29, 30, 35, 34, 0.05f, 0.12f, 0.20f, sxv, 0f, szv)
        gv = detailQuad(gv, 30, 31, 36, 35, 0.05f, 0.12f, 0.20f, sxv, 0f, szv)
        gv = detailQuad(gv, 31, 32, 37, 36, 0.05f, 0.12f, 0.20f, sxv, 0f, szv)
        glassVertCount = gv * STRIDE
        // Back to body details.
        detailOut = detailVerts
        // Bumpers (3 segments each).
        v = detailQuad(v, 38, 39, 43, 42, 0.08f, 0.08f, 0.09f, hx, 0f, hz)
        v = detailQuad(v, 39, 40, 44, 43, 0.08f, 0.08f, 0.09f, hx, 0f, hz)
        v = detailQuad(v, 40, 41, 45, 44, 0.08f, 0.08f, 0.09f, hx, 0f, hz)
        v = detailQuad(v, 47, 46, 50, 51, 0.08f, 0.08f, 0.09f, -hx, 0f, -hz)
        v = detailQuad(v, 48, 47, 51, 52, 0.08f, 0.08f, 0.09f, -hx, 0f, -hz)
        v = detailQuad(v, 49, 48, 52, 53, 0.08f, 0.08f, 0.09f, -hx, 0f, -hz)
        // Lights + grille.
        v = detailQuad(v, 54, 55, 57, 56, 0.95f, 0.90f, 0.55f, hx, 0f, hz)
        v = detailQuad(v, 59, 58, 60, 61, 0.85f, 0.10f, 0.10f, -hx, 0f, -hz)
        v = detailQuad(v, 62, 63, 65, 64, 0.10f, 0.10f, 0.11f, hx, 0f, hz)
        // Side skirts (6 segments per flank).
        v = detailQuad(v, 66, 67, 74, 73, 0.10f, 0.10f, 0.11f, -sxv, 0f, -szv)
        v = detailQuad(v, 67, 68, 75, 74, 0.10f, 0.10f, 0.11f, -sxv, 0f, -szv)
        v = detailQuad(v, 68, 69, 76, 75, 0.10f, 0.10f, 0.11f, -sxv, 0f, -szv)
        v = detailQuad(v, 69, 70, 77, 76, 0.10f, 0.10f, 0.11f, -sxv, 0f, -szv)
        v = detailQuad(v, 70, 71, 78, 77, 0.10f, 0.10f, 0.11f, -sxv, 0f, -szv)
        v = detailQuad(v, 71, 72, 79, 78, 0.10f, 0.10f, 0.11f, -sxv, 0f, -szv)
        v = detailQuad(v, 81, 80, 87, 88, 0.10f, 0.10f, 0.11f, sxv, 0f, szv)
        v = detailQuad(v, 82, 81, 88, 89, 0.10f, 0.10f, 0.11f, sxv, 0f, szv)
        v = detailQuad(v, 83, 82, 89, 90, 0.10f, 0.10f, 0.11f, sxv, 0f, szv)
        v = detailQuad(v, 84, 83, 90, 91, 0.10f, 0.10f, 0.11f, sxv, 0f, szv)
        v = detailQuad(v, 85, 84, 91, 92, 0.10f, 0.10f, 0.11f, sxv, 0f, szv)
        v = detailQuad(v, 86, 85, 92, 93, 0.10f, 0.10f, 0.11f, sxv, 0f, szv)
        // Mirrors.
        v = detailQuad(v, 94, 96, 97, 95, 0.08f, 0.08f, 0.09f, -sxv, 0f, -szv)
        v = detailQuad(v, 99, 98, 100, 101, 0.08f, 0.08f, 0.09f, sxv, 0f, szv)
        // Wheel-arch trim bands.
        var wiArchQ = 0
        while (wiArchQ < SoftBodySim.WHEEL_COUNT) {
            val b = 102 + wiArchQ * 6
            val leftWheel = wiArchQ == 0 || wiArchQ == 2
            val hintX = if (leftWheel) -sxv else sxv
            val hintZ = if (leftWheel) -szv else szv
            v = detailQuad(v, b, b + 1, b + 4, b + 3, 0.07f, 0.07f, 0.08f, hintX, 0f, hintZ)
            v = detailQuad(v, b + 1, b + 2, b + 5, b + 4, 0.07f, 0.07f, 0.08f, hintX, 0f, hintZ)
            wiArchQ++
        }
        detailVertCount = v * STRIDE
    }

    private fun fillWheelVerts() {
        var v = 0
        var lv = 0
        var wi = 0
        while (wi < SoftBodySim.WHEEL_COUNT) {
            val wo = wi * 3
            val px = sim.wheelPos[wo]; val py = sim.wheelPos[wo + 1]; val pz = sim.wheelPos[wo + 2]
            var fx = sim.wheelForward[wo]; var fy = sim.wheelForward[wo + 1]; var fz = sim.wheelForward[wo + 2]
            var sx = sim.wheelSide[wo]; var sy = sim.wheelSide[wo + 1]; var sz = sim.wheelSide[wo + 2]
            val spin = sim.wheelSpin[wi]
            val radius = sim.wheelRadius[wi].coerceIn(0.1f, 1f)

            var fl = sqrt(fx * fx + fy * fy + fz * fz)
            if (fl < 1e-4f) { fx = 1f; fy = 0f; fz = 0f; fl = 1f }
            fx /= fl; fy /= fl; fz /= fl
            var sl = sqrt(sx * sx + sy * sy + sz * sz)
            if (sl < 1e-4f) {
                sx = -fz; sy = 0f; sz = fx
                sl = sqrt(sx * sx + sz * sz)
                if (sl < 1e-4f) { sx = 0f; sy = 0f; sz = 1f; sl = 1f }
            }
            sx /= sl; sy /= sl; sz /= sl

            // up = side x forward
            var ux = sy * fz - sz * fy
            var uy = sz * fx - sx * fz
            var uz = sx * fy - sy * fx
            val ul = sqrt(ux * ux + uy * uy + uz * uz)
            if (ul < 1e-4f) { ux = 0f; uy = 1f; uz = 0f } else { ux /= ul; uy /= ul; uz /= ul }

            var sideIdx = 0
            while (sideIdx < 2) {
                val sideSign = if (sideIdx == 0) -1f else 1f
                val cx = px + sx * sideSign * 0.09f
                val cy = py + sy * sideSign * 0.09f
                val cz = pz + sz * sideSign * 0.09f
                val cnx = sx * sideSign; val cny = sy * sideSign; val cnz = sz * sideSign
                var i = 0
                while (i < WHEEL_SEGMENTS) {
                    val a0 = spin + i * WHEEL_STEP
                    val a1 = spin + (i + 1) * WHEEL_STEP
                    val s0 = sin(a0.toDouble()).toFloat(); val c0 = cos(a0.toDouble()).toFloat()
                    val s1 = sin(a1.toDouble()).toFloat(); val c1 = cos(a1.toDouble()).toFloat()
                    val marker = i == 0
                    val rr = if (marker) 1f else 0.06f
                    val gg = if (marker) 0.5f else 0.06f
                    val bb = if (marker) 0.05f else 0.06f
                    val n0x = fx * s0 + ux * c0; val n0y = fy * s0 + uy * c0; val n0z = fz * s0 + uz * c0
                    val n1x = fx * s1 + ux * c1; val n1y = fy * s1 + uy * c1; val n1z = fz * s1 + uz * c1
                    putVert(wheelVerts, v, cx, cy, cz, cnx, cny, cnz, 0.55f, 0.55f, 0.58f); v++
                    putVert(wheelVerts, v, cx + n0x * radius, cy + n0y * radius, cz + n0z * radius, n0x, n0y, n0z, rr, gg, bb); v++
                    putVert(wheelVerts, v, cx + n1x * radius, cy + n1y * radius, cz + n1z * radius, n1x, n1y, n1z, rr, gg, bb); v++
                    i++
                }
                sideIdx++
            }

            var k = 0
            while (k < 2) {
                val a = spin + k * 3.1415927f
                val sA = sin(a.toDouble()).toFloat(); val cA = cos(a.toDouble()).toFloat()
                putVert(spokeVerts, lv, px, py, pz, 0f, 0f, 0f, 0.9f, 0.9f, 0.9f); lv++
                putVert(spokeVerts, lv, px + (fx * sA + ux * cA) * radius, py + (fy * sA + uy * cA) * radius, pz + (fz * sA + uz * cA) * radius, 0f, 0f, 0f, 0.9f, 0.9f, 0.9f); lv++
                k++
            }
            wi++
        }
    }

    private fun drawBuffer(data: FloatArray, mode: Int, floats: Int = data.size) {
        if (floats <= 0) return
        if (floats * 4 > byteBuffer.capacity()) {
            byteBuffer = ByteBuffer.allocateDirect(floats * 4).order(ByteOrder.nativeOrder())
        }
        byteBuffer.clear()
        val fb = byteBuffer.asFloatBuffer()
        fb.put(data, 0, floats)
        fb.position(0)
        fb.limit(floats)
        G.glBindBuffer(G.GL_ARRAY_BUFFER, vbo)
        G.glBufferData(G.GL_ARRAY_BUFFER, floats * 4, fb, G.GL_DYNAMIC_DRAW)
        G.glEnableVertexAttribArray(0)
        G.glEnableVertexAttribArray(1)
        G.glEnableVertexAttribArray(2)
        G.glVertexAttribPointer(0, 3, G.GL_FLOAT, false, STRIDE * 4, 0)
        G.glVertexAttribPointer(1, 3, G.GL_FLOAT, false, STRIDE * 4, 12)
        G.glVertexAttribPointer(2, 3, G.GL_FLOAT, false, STRIDE * 4, 24)
        G.glDrawArrays(mode, 0, floats / STRIDE)
        G.glDisableVertexAttribArray(0)
        G.glDisableVertexAttribArray(1)
        G.glDisableVertexAttribArray(2)
        G.glBindBuffer(G.GL_ARRAY_BUFFER, 0)
    }

    // ------------------------------------------------------------------ static geometry (surface setup only)

    private fun addVert(list: MutableList<Float>, x: Float, y: Float, z: Float,
                        nx: Float, ny: Float, nz: Float, r: Float, g: Float, b: Float) {
        list.add(x); list.add(y); list.add(z)
        list.add(nx); list.add(ny); list.add(nz)
        list.add(r); list.add(g); list.add(b)
    }

    private fun quadNormal(p: Array<FloatArray>): FloatArray {
        val abx = p[1][0] - p[0][0]; val aby = p[1][1] - p[0][1]; val abz = p[1][2] - p[0][2]
        val acx = p[2][0] - p[0][0]; val acy = p[2][1] - p[0][1]; val acz = p[2][2] - p[0][2]
        var nx = aby * acz - abz * acy
        var ny = abz * acx - abx * acz
        var nz = abx * acy - aby * acx
        val len = sqrt(nx * nx + ny * ny + nz * nz)
        if (len > 1e-6f) { nx /= len; ny /= len; nz /= len }
        return floatArrayOf(nx, ny, nz)
    }

    private fun addQuad(list: MutableList<Float>, p: Array<FloatArray>, r: Float, g: Float, b: Float) {
        val n = quadNormal(p)
        addVert(list, p[0][0], p[0][1], p[0][2], n[0], n[1], n[2], r, g, b)
        addVert(list, p[1][0], p[1][1], p[1][2], n[0], n[1], n[2], r, g, b)
        addVert(list, p[2][0], p[2][1], p[2][2], n[0], n[1], n[2], r, g, b)
        addVert(list, p[0][0], p[0][1], p[0][2], n[0], n[1], n[2], r, g, b)
        addVert(list, p[2][0], p[2][1], p[2][2], n[0], n[1], n[2], r, g, b)
        addVert(list, p[3][0], p[3][1], p[3][2], n[0], n[1], n[2], r, g, b)
    }

    private fun addTri(list: MutableList<Float>, a: FloatArray, b: FloatArray, c: FloatArray,
                       r: Float, g: Float, bl: Float) {
        val n = quadNormal(arrayOf(a, b, c))
        addVert(list, a[0], a[1], a[2], n[0], n[1], n[2], r, g, bl)
        addVert(list, b[0], b[1], b[2], n[0], n[1], n[2], r, g, bl)
        addVert(list, c[0], c[1], c[2], n[0], n[1], n[2], r, g, bl)
    }

    private fun buildGround(): FloatArray {
        val out = ArrayList<Float>()
        val e = 85f
        addQuad(out, arrayOf(
            floatArrayOf(-e, -0.02f, -e), floatArrayOf(e, -0.02f, -e),
            floatArrayOf(e, -0.02f, e), floatArrayOf(-e, -0.02f, e)
        ), 0.20f, 0.21f, 0.23f)
        addQuad(out, arrayOf(
            floatArrayOf(-35f, -0.01f, -4.5f), floatArrayOf(45f, -0.01f, -4.5f),
            floatArrayOf(45f, -0.01f, 4.5f), floatArrayOf(-35f, -0.01f, 4.5f)
        ), 0.30f, 0.31f, 0.33f)
        var x = -34f
        while (x < 44f) {
            addQuad(out, arrayOf(
                floatArrayOf(x, 0f, -0.18f), floatArrayOf(x + 2f, 0f, -0.18f),
                floatArrayOf(x + 2f, 0f, 0.18f), floatArrayOf(x, 0f, 0.18f)
            ), 0.85f, 0.85f, 0.80f)
            x += 4f
        }

        // Red/white lane edge stripes (speed cue along the driving lane).
        var sxStripe = -34f
        var stripeIdx = 0
        while (sxStripe < 44f) {
            val red = stripeIdx % 2 == 0
            val cr = if (red) 0.85f else 0.90f
            val cg = if (red) 0.15f else 0.90f
            val cb = if (red) 0.15f else 0.90f
            addQuad(out, arrayOf(
                floatArrayOf(sxStripe, 0.002f, 4.5f), floatArrayOf(sxStripe + 2f, 0.002f, 4.5f),
                floatArrayOf(sxStripe + 2f, 0.002f, 4.9f), floatArrayOf(sxStripe, 0.002f, 4.9f)
            ), cr, cg, cb)
            addQuad(out, arrayOf(
                floatArrayOf(sxStripe, 0.002f, -4.9f), floatArrayOf(sxStripe + 2f, 0.002f, -4.9f),
                floatArrayOf(sxStripe + 2f, 0.002f, -4.5f), floatArrayOf(sxStripe, 0.002f, -4.5f)
            ), cr, cg, cb)
            sxStripe += 4f
            stripeIdx++
        }

        // Chequered start pad under the spawn point.
        for (ix in 0 until 4) {
            for (iz in 0 until 8) {
                val dark = (ix + iz) % 2 == 0
                val shade = if (dark) 0.08f else 0.92f
                val x0 = -15f + ix.toFloat()
                val z0 = -4f + iz.toFloat()
                addQuad(out, arrayOf(
                    floatArrayOf(x0, 0.003f, z0), floatArrayOf(x0 + 1f, 0.003f, z0),
                    floatArrayOf(x0 + 1f, 0.003f, z0 + 1f), floatArrayOf(x0, 0.003f, z0 + 1f)
                ), shade, shade, shade)
            }
        }

        // Landing-zone stripes after the ramp.
        var lx = 17f
        var landIdx = 0
        while (lx < 24f) {
            val orange = landIdx % 2 == 0
            val cr2 = if (orange) 0.85f else 0.25f
            val cg2 = if (orange) 0.45f else 0.25f
            val cb2 = if (orange) 0.10f else 0.27f
            addQuad(out, arrayOf(
                floatArrayOf(lx, 0.002f, -4f), floatArrayOf(lx + 1f, 0.002f, -4f),
                floatArrayOf(lx + 1f, 0.002f, 4f), floatArrayOf(lx, 0.002f, 4f)
            ), cr2, cg2, cb2)
            lx += 1.75f
            landIdx++
        }

        // Marker posts flanking the lane (visual only, outside the lane).
        val markerXs = floatArrayOf(-20f, -4f, 12f, 28f)
        for (mi in markerXs.indices) {
            val mx = markerXs[mi]
            addQuad(out, arrayOf(
                floatArrayOf(mx - 0.3f, 0f, -6f), floatArrayOf(mx + 0.3f, 0f, -6f),
                floatArrayOf(mx + 0.3f, 1.4f, -6f), floatArrayOf(mx - 0.3f, 1.4f, -6f)
            ), 0.85f, 0.45f, 0.10f)
            addQuad(out, arrayOf(
                floatArrayOf(mx - 0.3f, 1.15f, -5.98f), floatArrayOf(mx + 0.3f, 1.15f, -5.98f),
                floatArrayOf(mx + 0.3f, 1.4f, -5.98f), floatArrayOf(mx - 0.3f, 1.4f, -5.98f)
            ), 0.92f, 0.92f, 0.92f)
            addQuad(out, arrayOf(
                floatArrayOf(mx - 0.3f, 0f, 6f), floatArrayOf(mx + 0.3f, 0f, 6f),
                floatArrayOf(mx + 0.3f, 1.4f, 6f), floatArrayOf(mx - 0.3f, 1.4f, 6f)
            ), 0.85f, 0.45f, 0.10f)
            addQuad(out, arrayOf(
                floatArrayOf(mx - 0.3f, 1.15f, 5.98f), floatArrayOf(mx + 0.3f, 1.15f, 5.98f),
                floatArrayOf(mx + 0.3f, 1.4f, 5.98f), floatArrayOf(mx - 0.3f, 1.4f, 5.98f)
            ), 0.92f, 0.92f, 0.92f)
        }
        return out.toFloatArray()
    }

    private fun buildGrid(step: Float): FloatArray {
        val out = ArrayList<Float>()
        val range = 80f
        var c = -range
        while (c <= range) {
            addVert(out, c, 0f, -range, 0f, 0f, 0f, 0.45f, 0.48f, 0.52f)
            addVert(out, c, 0f, range, 0f, 0f, 0f, 0.45f, 0.48f, 0.52f)
            addVert(out, -range, 0f, c, 0f, 0f, 0f, 0.45f, 0.48f, 0.52f)
            addVert(out, range, 0f, c, 0f, 0f, 0f, 0.45f, 0.48f, 0.52f)
            c += step
        }
        return out.toFloatArray()
    }

    private fun boxCorners(o: Int): Array<FloatArray> {
        val x0 = SoftBodySim.BOX_DATA[o]; val y0 = SoftBodySim.BOX_DATA[o + 1]; val z0 = SoftBodySim.BOX_DATA[o + 2]
        val x1 = SoftBodySim.BOX_DATA[o + 3]; val y1 = SoftBodySim.BOX_DATA[o + 4]; val z1 = SoftBodySim.BOX_DATA[o + 5]
        return arrayOf(
            floatArrayOf(x0, y0, z0), floatArrayOf(x1, y0, z0), floatArrayOf(x1, y0, z1), floatArrayOf(x0, y0, z1),
            floatArrayOf(x0, y1, z0), floatArrayOf(x1, y1, z0), floatArrayOf(x1, y1, z1), floatArrayOf(x0, y1, z1)
        )
    }

    private fun buildScene(): FloatArray {
        val out = ArrayList<Float>()
        for (idx in 0 until SoftBodySim.BOX_COUNT) {
            val c = boxCorners(idx * 6)
            var r = 0.45f; var g = 0.45f; var b = 0.48f
            when (idx % 4) {
                0 -> { r = 0.55f; g = 0.38f; b = 0.20f }
                1 -> { r = 0.45f; g = 0.45f; b = 0.48f }
                2 -> { r = 0.70f; g = 0.45f; b = 0.10f }
                else -> { r = 0.35f; g = 0.50f; b = 0.55f }
            }
            val tr = if (r * 1.25f > 1f) 1f else r * 1.25f
            val tg = if (g * 1.25f > 1f) 1f else g * 1.25f
            val tb = if (b * 1.25f > 1f) 1f else b * 1.25f
            addQuad(out, arrayOf(c[4], c[5], c[6], c[7]), tr, tg, tb)
            addQuad(out, arrayOf(c[0], c[1], c[5], c[4]), r, g, b)
            addQuad(out, arrayOf(c[3], c[7], c[6], c[2]), r * 0.85f, g * 0.85f, b * 0.85f)
            addQuad(out, arrayOf(c[0], c[4], c[7], c[3]), r * 0.7f, g * 0.7f, b * 0.7f)
            addQuad(out, arrayOf(c[1], c[2], c[6], c[5]), r * 0.7f, g * 0.7f, b * 0.7f)
        }

        // Ramp with striped top, side cheeks and back wall.
        val x0 = SoftBodySim.RAMP_X0; val x1 = SoftBodySim.RAMP_X1
        val z0 = SoftBodySim.RAMP_Z0; val z1 = SoftBodySim.RAMP_Z1
        val hgt = SoftBodySim.RAMP_HEIGHT
        val strips = 8
        for (i in 0 until strips) {
            val xa = x0 + (x1 - x0) * i / strips
            val xb = x0 + (x1 - x0) * (i + 1) / strips
            val orange = i % 2 == 0
            val r = if (orange) 0.85f else 0.30f
            val g = if (orange) 0.45f else 0.31f
            val b = if (orange) 0.10f else 0.33f
            addQuad(out, arrayOf(
                floatArrayOf(xa, sim.rampHeightAt(xa), z0), floatArrayOf(xb, sim.rampHeightAt(xb), z0),
                floatArrayOf(xb, sim.rampHeightAt(xb), z1), floatArrayOf(xa, sim.rampHeightAt(xa), z1)
            ), r, g, b)
        }
        val a = floatArrayOf(x0, 0f, z0); val bb = floatArrayOf(x0, 0f, z1)
        val cc = floatArrayOf(x1, hgt, z1); val d = floatArrayOf(x1, hgt, z0)
        val e = floatArrayOf(x1, 0f, z0); val f = floatArrayOf(x1, 0f, z1)
        addTri(out, a, d, e, 0.40f, 0.22f, 0.08f)
        addTri(out, bb, f, cc, 0.40f, 0.22f, 0.08f)
        addQuad(out, arrayOf(d, cc, f, e), 0.50f, 0.28f, 0.10f)
        return out.toFloatArray()
    }

    private fun buildEdges(): FloatArray {
        val out = ArrayList<Float>()
        fun edge(p: FloatArray, q: FloatArray) {
            addVert(out, p[0], p[1], p[2], 0f, 0f, 0f, 0.95f, 0.95f, 0.95f)
            addVert(out, q[0], q[1], q[2], 0f, 0f, 0f, 0.95f, 0.95f, 0.95f)
        }
        val eu = intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3)
        val ev = intArrayOf(1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7)
        for (idx in 0 until SoftBodySim.BOX_COUNT) {
            val c = boxCorners(idx * 6)
            var k = 0
            while (k < eu.size) {
                edge(c[eu[k]], c[ev[k]])
                k++
            }
        }
        val x0 = SoftBodySim.RAMP_X0; val x1 = SoftBodySim.RAMP_X1
        val z0 = SoftBodySim.RAMP_Z0; val z1 = SoftBodySim.RAMP_Z1
        val hgt = SoftBodySim.RAMP_HEIGHT
        edge(floatArrayOf(x0, 0f, z0), floatArrayOf(x1, hgt, z0))
        edge(floatArrayOf(x0, 0f, z1), floatArrayOf(x1, hgt, z1))
        edge(floatArrayOf(x1, hgt, z0), floatArrayOf(x1, hgt, z1))
        edge(floatArrayOf(x1, hgt, z0), floatArrayOf(x1, 0f, z0))
        edge(floatArrayOf(x1, hgt, z1), floatArrayOf(x1, 0f, z1))
        return out.toFloatArray()
    }

    // ------------------------------------------------------------------ shaders (setup only)

    private fun createProgram(): Int {
        val vs = """
            #version 300 es
            layout(location = 0) in vec3 aPos;
            layout(location = 1) in vec3 aNormal;
            layout(location = 2) in vec3 aColor;
            uniform mat4 uMvp;
            out vec3 vWorld;
            out vec3 vNormal;
            out vec3 vColor;
            void main() {
                vWorld = aPos;
                vNormal = aNormal;
                vColor = aColor;
                gl_Position = uMvp * vec4(aPos, 1.0);
            }
        """.trimIndent()
        val fs = """
            #version 300 es
            precision mediump float;
            in vec3 vWorld;
            in vec3 vNormal;
            in vec3 vColor;
            uniform vec3 uCamPos;
            out vec4 fragColor;
            void main() {
                vec3 base = vColor;
                if (dot(vNormal, vNormal) < 0.01) {
                    fragColor = vec4(base, 1.0);
                    return;
                }
                vec3 n = normalize(vNormal);
                if (!gl_FrontFacing) n = -n;
                vec3 l = normalize(vec3(-0.45, 0.8, 0.35));
                vec3 v = normalize(uCamPos - vWorld);
                float diff = max(dot(n, l), 0.0);
                vec3 h = normalize(l + v);
                float spec = pow(max(dot(n, h), 0.0), 32.0) * 0.35;
                vec3 col = base * (0.35 + 0.65 * diff) + spec;
                fragColor = vec4(col, 1.0);
            }
        """.trimIndent()
        val vShader = compileShader(G.GL_VERTEX_SHADER, vs)
        val fShader = compileShader(G.GL_FRAGMENT_SHADER, fs)
        val prog = G.glCreateProgram()
        G.glAttachShader(prog, vShader)
        G.glAttachShader(prog, fShader)
        G.glLinkProgram(prog)
        val status = IntArray(1)
        G.glGetProgramiv(prog, G.GL_LINK_STATUS, status, 0)
        if (status[0] != G.GL_TRUE) Log.e(TAG, "link failed: ${G.glGetProgramInfoLog(prog)}")
        G.glDeleteShader(vShader)
        G.glDeleteShader(fShader)
        return prog
    }

    private fun compileShader(type: Int, src: String): Int {
        val sh = G.glCreateShader(type)
        G.glShaderSource(sh, src)
        G.glCompileShader(sh)
        val status = IntArray(1)
        G.glGetShaderiv(sh, G.GL_COMPILE_STATUS, status, 0)
        if (status[0] != G.GL_TRUE) Log.e(TAG, "compile failed: ${G.glGetShaderInfoLog(sh)}")
        return sh
    }
}
