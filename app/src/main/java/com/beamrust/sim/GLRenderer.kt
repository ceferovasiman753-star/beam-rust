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

    private var program = 0
    private var vbo = 0
    private var uMvp = -1
    private var uCamPos = -1
    private var uPointSize = -1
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
    private var beamVerts = FloatArray(0)
    private var faceVerts = FloatArray(0)
    private var pointVerts = FloatArray(0)
    private var wheelVerts = FloatArray(0)
    private var spokeVerts = FloatArray(0)
    private val beamRestOrig = HashMap<Int, Float>()

    // Camera.
    private val camPos = FloatArray(3)
    private val camTarget = FloatArray(3)
    private var snapCamera = true

    private var lastFrameNs = 0L
    private var lastSpeed = -1

    companion object {
        private const val TAG = "BeamRust-GL"
        private const val STRIDE = 9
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
        uPointSize = G.glGetUniformLocation(program, "uPointSize")
        val buffers = IntArray(1)
        G.glGenBuffers(1, buffers, 0)
        vbo = buffers[0]

        groundVerts = buildGround()
        gridHighVerts = buildGrid(2f)
        gridLowVerts = buildGrid(5f)
        sceneVerts = buildScene()
        edgeVerts = buildEdges()

        beamRestOrig.clear()
        var i = 0
        while (i < sim.beamCount) {
            val a = sim.beamA[i]
            val b = sim.beamB[i]
            val lo = if (a < b) a else b
            val hi = if (a < b) b else a
            beamRestOrig[lo * 100000 + hi] = sim.beamRestOrig[i]
            i++
        }

        beamVerts = FloatArray(sim.beamCount * 2 * STRIDE)
        faceVerts = FloatArray(sim.faceIndexCount * STRIDE)
        pointVerts = FloatArray(SoftBodySim.NODE_COUNT * STRIDE)
        wheelVerts = FloatArray(SoftBodySim.WHEEL_COUNT * 2 * WHEEL_SEGMENTS * 3 * STRIDE)
        spokeVerts = FloatArray(SoftBodySim.WHEEL_COUNT * 2 * 2 * STRIDE)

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
            snapCamera = true
        }

        val throttle = if (input.gas) 1f else 0f
        val brake = if (input.brake) 1f else 0f
        var steer = 0f
        if (input.left) steer += 1f
        if (input.right) steer -= 1f
        sim.setInput(throttle, brake, steer)
        sim.step(dt)

        val kmh = abs(sim.forwardSpeed * 3.6f).roundToInt()
        if (kmh != lastSpeed) {
            lastSpeed = kmh
            onSpeedKmh(kmh)
        }

        updateCamera(dt)
        Matrix.perspectiveM(proj, 0, 60f, surfaceW.toFloat() / surfaceH.toFloat(), 0.1f, 400f)
        Matrix.setLookAtM(
            view, 0,
            camPos[0], camPos[1], camPos[2],
            camTarget[0], camTarget[1], camTarget[2],
            0f, 1f, 0f
        )
        Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

        G.glClear(G.GL_COLOR_BUFFER_BIT or G.GL_DEPTH_BUFFER_BIT)
        G.glUseProgram(program)
        G.glUniformMatrix4fv(uMvp, 1, false, mvp, 0)
        G.glUniform3f(uCamPos, camPos[0], camPos[1], camPos[2])
        G.glUniform1f(uPointSize, 9f * density)

        drawBuffer(groundVerts, G.GL_TRIANGLES)
        drawBuffer(if (highQuality) gridHighVerts else gridLowVerts, G.GL_LINES)
        drawBuffer(sceneVerts, G.GL_TRIANGLES)
        if (highQuality) drawBuffer(edgeVerts, G.GL_LINES)

        if (highQuality) {
            fillFaceVerts()
            drawBuffer(faceVerts, G.GL_TRIANGLES)
        }
        fillBeamVerts()
        drawBuffer(beamVerts, G.GL_LINES)
        if (highQuality) {
            fillPointVerts()
            drawBuffer(pointVerts, G.GL_POINTS)
        }
        fillWheelVerts()
        drawBuffer(wheelVerts, G.GL_TRIANGLES)
        drawBuffer(spokeVerts, G.GL_LINES)

        G.glUseProgram(0)
    }

    private fun updateCamera(dt: Float) {
        val hx = sim.heading[0]
        val hz = sim.heading[2]
        val desiredX = sim.centerX - hx * 10f
        val desiredY = sim.centerY + 4.2f
        val desiredZ = sim.centerZ - hz * 10f
        val targetX = sim.centerX + hx * 3f
        val targetY = sim.centerY + 0.7f
        val targetZ = sim.centerZ + hz * 3f

        if (snapCamera) {
            camPos[0] = desiredX; camPos[1] = desiredY; camPos[2] = desiredZ
            camTarget[0] = targetX; camTarget[1] = targetY; camTarget[2] = targetZ
            snapCamera = false
            return
        }
        val kp = (1.0 - exp(-4.0 * dt.toDouble())).toFloat()
        val kt = (1.0 - exp(-9.0 * dt.toDouble())).toFloat()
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
        val rest = beamRestOrig[lo * 100000 + hi] ?: return 0f
        if (rest <= 1e-5f) return 0f
        val ao = a * 3; val bo = b * 3
        val dx = sim.pos[ao] - sim.pos[bo]
        val dy = sim.pos[ao + 1] - sim.pos[bo + 1]
        val dz = sim.pos[ao + 2] - sim.pos[bo + 2]
        val len = sqrt(dx * dx + dy * dy + dz * dz)
        return abs(len - rest) / rest
    }

    private fun fillBeamVerts() {
        var i = 0
        var v = 0
        while (i < sim.beamCount) {
            val a = sim.beamA[i]
            val b = sim.beamB[i]
            val t = (edgeStrain(a, b) / 0.35f).coerceIn(0f, 1f)
            val r = 0.15f + 0.85f * t
            val g = 0.15f - 0.10f * t
            val bl = 0.18f * (1f - t)
            val ao = a * 3; val bo = b * 3
            putVert(beamVerts, v, sim.pos[ao], sim.pos[ao + 1], sim.pos[ao + 2], 0f, 0f, 0f, r, g, bl); v++
            putVert(beamVerts, v, sim.pos[bo], sim.pos[bo + 1], sim.pos[bo + 2], 0f, 0f, 0f, r, g, bl); v++
            i++
        }
    }

    private fun fillFaceVerts() {
        var v = 0
        var f = 0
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
            val r = 0.85f + 0.15f * t
            val g = 0.32f - 0.27f * t
            val bl = 0.05f * (1f - t)
            putVert(faceVerts, v, ax, ay, az, nx, ny, nz, r, g, bl); v++
            putVert(faceVerts, v, sim.pos[bo], sim.pos[bo + 1], sim.pos[bo + 2], nx, ny, nz, r, g, bl); v++
            putVert(faceVerts, v, sim.pos[co], sim.pos[co + 1], sim.pos[co + 2], nx, ny, nz, r, g, bl); v++
            f += 3
        }
    }

    private fun fillPointVerts() {
        var i = 0
        while (i < SoftBodySim.NODE_COUNT) {
            val o = i * 3
            putVert(pointVerts, i, sim.pos[o], sim.pos[o + 1], sim.pos[o + 2], 0f, 0f, 0f, 1f, 1f, 1f)
            i++
        }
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

    private fun drawBuffer(data: FloatArray, mode: Int) {
        val floats = data.size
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
            uniform float uPointSize;
            out vec3 vWorld;
            out vec3 vNormal;
            out vec3 vColor;
            void main() {
                vWorld = aPos;
                vNormal = aNormal;
                vColor = aColor;
                gl_Position = uMvp * vec4(aPos, 1.0);
                gl_PointSize = uPointSize;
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
