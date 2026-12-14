package com.beamrust.sim

import android.opengl.GLES30 as G
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.sin
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * OpenGL ES 3.0 renderer.
 *
 * Each frame: forwards touch input to the Rust core, steps the soft-body
 * simulation, pulls a snapshot of the deformed lattice back through JNI and
 * draws ground / ramp / obstacles / car panels / beams / wheels.
 * A smooth third-person chase camera follows the car heading from Rust.
 *
 * Graphics modes:
 *  - High: filled, deformation-tinted car panels, dense grid, node markers,
 *    obstacle edges.
 *  - Low:  wireframe beams only, coarse grid, no markers (fast on weak GPUs).
 */
class SimRenderer(
    private val sim: NativeSim,
    private val input: InputState,
    private val density: Float,
    private val onSpeedKmh: (Int) -> Unit
) : GLSurfaceView.Renderer {

    @Volatile var highQuality: Boolean = true
    @Volatile var resetRequested: Boolean = false

    private var program = 0
    private var vbo = 0
    private var uMvp = -1
    private var uPointSize = -1
    private var surfaceW = 1
    private var surfaceH = 1

    private val proj = FloatArray(16)
    private val view = FloatArray(16)
    private val mvp = FloatArray(16)

    // Reused upload buffer (stride: position xyz + colour rgba = 7 floats).
    private var byteBuffer: ByteBuffer = ByteBuffer.allocateDirect(1 shl 18).order(ByteOrder.nativeOrder())

    // Static geometry (built once per surface, grid rebuilt on quality toggle).
    private var groundTris = FloatArray(0)
    @Volatile private var gridLines = FloatArray(0)
    private var sceneTris = FloatArray(0)
    private var sceneEdges = FloatArray(0)

    // Topology fetched once from Rust.
    private var nodeCount = 0
    private var beamCount = 0
    private var beamIndices = IntArray(0)
    private var faces = IntArray(0)
    private val beamRestOrig = HashMap<Int, Float>()

    // Per-frame snapshots / dynamic buffers.
    private var nodePos = FloatArray(0)
    private var beamRestNow = FloatArray(0)
    private val wheelData = FloatArray(4 * 11)
    private val chassis = FloatArray(10)
    private var beamVerts = FloatArray(0)
    private var faceVerts = FloatArray(0)
    private var pointVerts = FloatArray(0)
    private var wheelVerts = FloatArray(0)
    private var spokeVerts = FloatArray(0)

    // Camera state.
    private val camPos = floatArrayOf(-22f, 5.2f, 0f)
    private val camTarget = floatArrayOf(-9f, 1.4f, 0f)
    private var snapCamera = true

    private var lastFrameNs = 0L
    private var lastSpeed = -1

    fun setHighQuality(high: Boolean) {
        highQuality = high
        gridLines = buildGrid(high)
    }

    // ------------------------------------------------------------------ setup

    override fun onSurfaceCreated(gl: javax.microedition.khronos.opengles.GL10?, config: javax.microedition.khronos.egl.EGLConfig?) {
        G.glClearColor(0.53f, 0.70f, 0.86f, 1.0f)
        G.glEnable(G.GL_DEPTH_TEST)
        G.glDisable(G.GL_CULL_FACE)
        program = createProgram()
        uMvp = G.glGetUniformLocation(program, "uMvp")
        uPointSize = G.glGetUniformLocation(program, "uPointSize")
        val buffers = IntArray(1)
        G.glGenBuffers(1, buffers, 0)
        vbo = buffers[0]

        loadSceneFromNative()
        loadTopology()
        groundTris = buildGround()
        gridLines = buildGrid(highQuality)
    }

    override fun onSurfaceChanged(gl: javax.microedition.khronos.opengles.GL10?, width: Int, height: Int) {
        surfaceW = width.coerceAtLeast(1)
        surfaceH = height.coerceAtLeast(1)
        G.glViewport(0, 0, surfaceW, surfaceH)
    }

    private fun loadTopology() {
        nodeCount = sim.nodeCount()
        beamCount = sim.beamCount()
        if (nodeCount <= 0 || beamCount <= 0) {
            Log.w(TAG, "Native topology unavailable (nodeCount=$nodeCount beamCount=$beamCount)")
            return
        }
        nodePos = FloatArray(nodeCount * 3)
        beamIndices = IntArray(beamCount * 2)
        sim.getBeamIndices(beamIndices)
        val rest0 = FloatArray(beamCount)
        sim.getBeamRest(rest0)
        beamRestOrig.clear()
        for (i in 0 until beamCount) {
            val a = beamIndices[i * 2]
            val b = beamIndices[i * 2 + 1]
            beamRestOrig[beamKey(a, b)] = rest0[i]
        }
        val fc = sim.faceIndexCount()
        faces = IntArray(fc)
        if (fc > 0) sim.getFaces(faces)
        beamRestNow = FloatArray(beamCount)
        beamVerts = FloatArray(beamCount * 2 * VERTEX_FLOATS)
        faceVerts = FloatArray(fc * VERTEX_FLOATS)
        pointVerts = FloatArray(nodeCount * VERTEX_FLOATS)
        wheelVerts = FloatArray(4 * WHEEL_SEGMENTS * 2 * 3 * VERTEX_FLOATS)
        spokeVerts = FloatArray(4 * 2 * 2 * VERTEX_FLOATS)
    }

    private fun loadSceneFromNative() {
        val data = FloatArray(MAX_SCENE_FLOATS)
        val ok = sim.getScene(data)
        val boxes: List<FloatArray>
        val ramp: FloatArray
        if (ok && data[0] >= 1f) {
            val count = data[0].toInt()
            ramp = floatArrayOf(data[1], data[2], data[3], data[4], data[5])
            val list = ArrayList<FloatArray>()
            for (i in 0 until count) {
                val o = 7 + i * 6
                if (o + 6 <= data.size) {
                    list.add(floatArrayOf(data[o], data[o + 1], data[o + 2], data[o + 3], data[o + 4], data[o + 5]))
                }
            }
            boxes = list
        } else {
            // Fallback mirrors rust/src/scene.rs (used only if the .so is missing).
            ramp = floatArrayOf(8f, 16f, -3f, 3f, 3f)
            boxes = listOf(
                floatArrayOf(4f, 0f, -9f, 6f, 3f, -7f),
                floatArrayOf(-2f, 0f, -6f, -1f, 1f, -5f),
                floatArrayOf(-7f, 0f, 7f, -5f, 1.2f, 9f),
                floatArrayOf(11f, 0f, 8f, 15f, 1f, 9f),
                floatArrayOf(20f, 0f, 6f, 22f, 2.5f, 8f),
                floatArrayOf(25f, 0f, -4f, 26f, 2f, 4f),
                floatArrayOf(-14f, 0f, -12f, -12f, 4f, -10f),
                floatArrayOf(2f, 0f, 12f, 4f, 1.5f, 14f)
            )
        }
        sceneTris = buildSceneTris(boxes, ramp)
        sceneEdges = buildSceneEdges(boxes, ramp)
    }

    // ------------------------------------------------------------------ frame

    override fun onDrawFrame(gl: javax.microedition.khronos.opengles.GL10?) {
        val now = System.nanoTime()
        val dt = if (lastFrameNs == 0L) 1f / 60f else ((now - lastFrameNs) / 1e9f).coerceIn(0f, 0.05f)
        lastFrameNs = now

        if (resetRequested) {
            resetRequested = false
            sim.reset()
            snapCamera = true
        }

        val throttle = if (input.gas) 1f else 0f
        val brake = if (input.brake) 1f else 0f
        val steer = (if (input.left) 1f else 0f) + (if (input.right) -1f else 0f)
        sim.setInput(throttle, brake, steer)
        sim.step(dt)

        // Snapshot the deformed car.
        var centreX = -12f; var centreY = 1.4f; var centreZ = 0f
        var hx = 1f; var hz = 0f
        var hasCar = false
        if (sim.isReady && nodeCount > 0) {
            sim.getNodes(nodePos)
            sim.getBeamRest(beamRestNow)
            sim.getWheels(wheelData)
            sim.getChassis(chassis)
            centreX = chassis[0]; centreY = chassis[1]; centreZ = chassis[2]
            hx = chassis[3]; hz = chassis[5]
            val hl = sqrt(hx * hx + hz * hz)
            if (hl > 1e-4f) { hx /= hl; hz /= hl } else { hx = 1f; hz = 0f }
            hasCar = true
            val kmh = abs(chassis[9] * 3.6f).roundToInt()
            if (kmh != lastSpeed) {
                lastSpeed = kmh
                onSpeedKmh(kmh)
            }
        }

        updateCamera(dt, centreX, centreY, centreZ, hx, hz)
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
        G.glUniform1f(uPointSize, 9f * density)

        drawBuffer(groundTris, groundTris.size, G.GL_TRIANGLES)
        if (gridLines.isNotEmpty()) drawBuffer(gridLines, gridLines.size, G.GL_LINES)
        drawBuffer(sceneTris, sceneTris.size, G.GL_TRIANGLES)
        if (highQuality && sceneEdges.isNotEmpty()) drawBuffer(sceneEdges, sceneEdges.size, G.GL_LINES)

        if (hasCar) {
            fillBeamVerts()
            if (highQuality) {
                fillFaceVerts()
                fillPointVerts()
                drawBuffer(faceVerts, faceVerts.size, G.GL_TRIANGLES)
            }
            drawBuffer(beamVerts, beamVerts.size, G.GL_LINES)
            if (highQuality) drawBuffer(pointVerts, pointVerts.size, G.GL_POINTS)
            fillWheelVerts()
            drawBuffer(wheelVerts, wheelVerts.size, G.GL_TRIANGLES)
            drawBuffer(spokeVerts, spokeVerts.size, G.GL_LINES)
        }
        G.glUseProgram(0)
    }

    private fun updateCamera(dt: Float, cx: Float, cy: Float, cz: Float, hx: Float, hz: Float) {
        val desiredX = cx - hx * 10f
        val desiredY = cy + 4.2f
        val desiredZ = cz - hz * 10f
        val tx = cx + hx * 3f
        val ty = cy + 0.7f
        val tz = cz + hz * 3f
        if (snapCamera) {
            camPos[0] = desiredX; camPos[1] = desiredY; camPos[2] = desiredZ
            camTarget[0] = tx; camTarget[1] = ty; camTarget[2] = tz
            snapCamera = false
            return
        }
        val kp = (1.0 - exp(-4.0 * dt)).toFloat()
        val kt = (1.0 - exp(-9.0 * dt)).toFloat()
        camPos[0] += (desiredX - camPos[0]) * kp
        camPos[1] += (desiredY - camPos[1]) * kp
        camPos[2] += (desiredZ - camPos[2]) * kp
        camTarget[0] += (tx - camTarget[0]) * kt
        camTarget[1] += (ty - camTarget[1]) * kt
        camTarget[2] += (tz - camTarget[2]) * kt
    }

    // ------------------------------------------------------------------ drawing helpers

    private fun drawBuffer(data: FloatArray, floatCount: Int, mode: Int) {
        if (floatCount <= 0) return
        if (floatCount * 4 > byteBuffer.capacity()) {
            byteBuffer = ByteBuffer.allocateDirect(floatCount * 4).order(ByteOrder.nativeOrder())
        }
        byteBuffer.clear()
        val fb = byteBuffer.asFloatBuffer()
        fb.put(data, 0, floatCount)
        fb.position(0)
        fb.limit(floatCount)
        G.glBindBuffer(G.GL_ARRAY_BUFFER, vbo)
        G.glBufferData(G.GL_ARRAY_BUFFER, floatCount * 4, fb, G.GL_DYNAMIC_DRAW)
        G.glEnableVertexAttribArray(0)
        G.glEnableVertexAttribArray(1)
        G.glVertexAttribPointer(0, 3, G.GL_FLOAT, false, VERTEX_FLOATS * 4, 0)
        G.glVertexAttribPointer(1, 4, G.GL_FLOAT, false, VERTEX_FLOATS * 4, VERTEX_FLOATS * 4 - 16)
        G.glDrawArrays(mode, 0, floatCount / VERTEX_FLOATS)
        G.glDisableVertexAttribArray(0)
        G.glDisableVertexAttribArray(1)
        G.glBindBuffer(G.GL_ARRAY_BUFFER, 0)
    }

    private fun putVert(out: FloatArray, vertIndex: Int, x: Float, y: Float, z: Float, r: Float, g: Float, b: Float, a: Float = 1f) {
        val o = vertIndex * VERTEX_FLOATS
        out[o] = x; out[o + 1] = y; out[o + 2] = z
        out[o + 3] = r; out[o + 4] = g; out[o + 5] = b; out[o + 6] = a
    }

    private fun nodeX(i: Int) = nodePos[i * 3]
    private fun nodeY(i: Int) = nodePos[i * 3 + 1]
    private fun nodeZ(i: Int) = nodePos[i * 3 + 2]

    private fun edgeStrain(a: Int, b: Int): Float {
        val rest = beamRestOrig[beamKey(a, b)] ?: return 0f
        if (rest <= 1e-5f) return 0f
        val dx = nodeX(a) - nodeX(b); val dy = nodeY(a) - nodeY(b); val dz = nodeZ(a) - nodeZ(b)
        val len = sqrt(dx * dx + dy * dy + dz * dz)
        return abs(len - rest) / rest
    }

    /** Orange bodywork -> yellow -> red as strain grows (visible damage). */
    private fun strainColour(strain: Float, out: FloatArray, off: Int) {
        val t = (strain / 0.35f).coerceIn(0f, 1f)
        out[off] = 0.85f + 0.15f * t
        out[off + 1] = 0.32f - 0.27f * t
        out[off + 2] = 0.05f * (1f - t)
    }

    private fun fillBeamVerts() {
        for (i in 0 until beamCount) {
            val a = beamIndices[i * 2]; val b = beamIndices[i * 2 + 1]
            val s = edgeStrain(a, b)
            val t = (s / 0.35f).coerceIn(0f, 1f)
            val r = 0.15f + 0.85f * t; val g = 0.15f - 0.10f * t; val bl = 0.18f * (1f - t)
            putVert(beamVerts, i * 2, nodeX(a), nodeY(a), nodeZ(a), r, g, bl)
            putVert(beamVerts, i * 2 + 1, nodeX(b), nodeY(b), nodeZ(b), r, g, bl)
        }
    }

    private fun fillFaceVerts() {
        var v = 0
        for (f in faces.indices step 3) {
            val a = faces[f]; val b = faces[f + 1]; val c = faces[f + 2]
            val s = maxOf(edgeStrain(a, b), edgeStrain(b, c), edgeStrain(c, a))
            val col = FloatArray(3)
            strainColour(s, col, 0)
            putVert(faceVerts, v++, nodeX(a), nodeY(a), nodeZ(a), col[0], col[1], col[2], 0.92f)
            putVert(faceVerts, v++, nodeX(b), nodeY(b), nodeZ(b), col[0], col[1], col[2], 0.92f)
            putVert(faceVerts, v++, nodeX(c), nodeY(c), nodeZ(c), col[0], col[1], col[2], 0.92f)
        }
    }

    private fun fillPointVerts() {
        for (i in 0 until nodeCount) {
            putVert(pointVerts, i, nodeX(i), nodeY(i), nodeZ(i), 1f, 1f, 1f)
        }
    }

    private fun fillWheelVerts() {
        var v = 0
        var lv = 0
        for (w in 0 until 4) {
            val o = w * 11
            val px = wheelData[o]; val py = wheelData[o + 1]; val pz = wheelData[o + 2]
            var fx = wheelData[o + 3]; var fy = wheelData[o + 4]; var fz = wheelData[o + 5]
            var sx = wheelData[o + 6]; var sy = wheelData[o + 7]; var sz = wheelData[o + 8]
            val spin = wheelData[o + 9]
            val radius = wheelData[o + 10].coerceIn(0.1f, 1f)
            var fl = sqrt(fx * fx + fy * fy + fz * fz)
            if (fl < 1e-4f) { fx = 1f; fy = 0f; fz = 0f; fl = 1f }
            fx /= fl; fy /= fl; fz /= fl
            var sl = sqrt(sx * sx + sy * sy + sz * sz)
            if (sl < 1e-4f) { sx = -fz; sy = 0f; sz = fx; sl = sqrt(sx * sx + sz * sz).coerceAtLeast(1e-4f) }
            sx /= sl; sy /= sl; sz /= sl
            // up = side x forward
            var ux = sy * fz - sz * fy
            var uy = sz * fx - sx * fz
            var uz = sx * fy - sy * fx
            val ul = sqrt(ux * ux + uy * uy + uz * uz)
            if (ul < 1e-4f) { ux = 0f; uy = 1f; uz = 0f } else { ux /= ul; uy /= ul; uz /= ul }

            for (sideSign in floatArrayOf(-1f, 1f)) {
                val cx = px + sx * sideSign * 0.09f
                val cy = py + sy * sideSign * 0.09f
                val cz = pz + sz * sideSign * 0.09f
                for (i in 0 until WHEEL_SEGMENTS) {
                    val a0 = spin + i * (2.0 * PI / WHEEL_SEGMENTS).toFloat()
                    val a1 = spin + (i + 1) * (2.0 * PI / WHEEL_SEGMENTS).toFloat()
                    val marker = i == 0
                    val rr = if (marker) 1f else 0.06f
                    val gg = if (marker) 0.5f else 0.06f
                    val bb = if (marker) 0.05f else 0.06f
                    putVert(wheelVerts, v++, cx, cy, cz, 0.55f, 0.55f, 0.58f)
                    putVert(wheelVerts, v++, cx + (fx * sin(a0) + ux * cos(a0)) * radius, cy + (fy * sin(a0) + uy * cos(a0)) * radius, cz + (fz * sin(a0) + uz * cos(a0)) * radius, rr, gg, bb)
                    putVert(wheelVerts, v++, cx + (fx * sin(a1) + ux * cos(a1)) * radius, cy + (fy * sin(a1) + uy * cos(a1)) * radius, cz + (fz * sin(a1) + uz * cos(a1)) * radius, rr, gg, bb)
                }
            }
            // Spokes showing rotation.
            for (k in 0 until 2) {
                val a = spin + k * PI.toFloat()
                val dx = (fx * sin(a) + ux * cos(a)) * radius
                val dy = (fy * sin(a) + uy * cos(a)) * radius
                val dz = (fz * sin(a) + uz * cos(a)) * radius
                putVert(spokeVerts, lv++, px, py, pz, 0.9f, 0.9f, 0.9f)
                putVert(spokeVerts, lv++, px + dx, py + dy, pz + dz, 0.9f, 0.9f, 0.9f)
            }
        }
    }

    // ------------------------------------------------------------------ static geometry builders

    private fun addVert(list: MutableList<Float>, x: Float, y: Float, z: Float, r: Float, g: Float, b: Float, a: Float = 1f) {
        list.add(x); list.add(y); list.add(z); list.add(r); list.add(g); list.add(b); list.add(a)
    }

    private fun addQuad(list: MutableList<Float>, p: Array<FloatArray>, r: Float, g: Float, b: Float) {
        // p = a, b, c, d -> triangles a,b,c and a,c,d
        addVert(list, p[0][0], p[0][1], p[0][2], r, g, b)
        addVert(list, p[1][0], p[1][1], p[1][2], r, g, b)
        addVert(list, p[2][0], p[2][1], p[2][2], r, g, b)
        addVert(list, p[0][0], p[0][1], p[0][2], r, g, b)
        addVert(list, p[2][0], p[2][1], p[2][2], r, g, b)
        addVert(list, p[3][0], p[3][1], p[3][2], r, g, b)
    }

    private fun addTri(list: MutableList<Float>, a: FloatArray, b: FloatArray, c: FloatArray, r: Float, g: Float, bcol: Float) {
        addVert(list, a[0], a[1], a[2], r, g, bcol)
        addVert(list, b[0], b[1], b[2], r, g, bcol)
        addVert(list, c[0], c[1], c[2], r, g, bcol)
    }

    private fun buildGround(): FloatArray {
        val out = ArrayList<Float>()
        val e = 85f
        addQuad(
            out,
            arrayOf(floatArrayOf(-e, -0.02f, -e), floatArrayOf(e, -0.02f, -e), floatArrayOf(e, -0.02f, e), floatArrayOf(-e, -0.02f, e)),
            0.20f, 0.21f, 0.23f
        )
        // Driving lane strip.
        addQuad(
            out,
            arrayOf(floatArrayOf(-35f, -0.01f, -4.5f), floatArrayOf(45f, -0.01f, -4.5f), floatArrayOf(45f, -0.01f, 4.5f), floatArrayOf(-35f, -0.01f, 4.5f)),
            0.30f, 0.31f, 0.33f
        )
        // Centre dashes.
        var x = -34f
        while (x < 44f) {
            addQuad(
                out,
                arrayOf(floatArrayOf(x, 0.0f, -0.18f), floatArrayOf(x + 2f, 0.0f, -0.18f), floatArrayOf(x + 2f, 0.0f, 0.18f), floatArrayOf(x, 0.0f, 0.18f)),
                0.85f, 0.85f, 0.8f
            )
            x += 4f
        }
        return out.toFloatArray()
    }

    private fun buildGrid(high: Boolean): FloatArray {
        val out = ArrayList<Float>()
        val step = if (high) 2f else 5f
        val range = 80f
        var c = -range
        while (c <= range) {
            addVert(out, c, 0.0f, -range, 0.45f, 0.48f, 0.52f, 0.5f)
            addVert(out, c, 0.0f, range, 0.45f, 0.48f, 0.52f, 0.5f)
            addVert(out, -range, 0.0f, c, 0.45f, 0.48f, 0.52f, 0.5f)
            addVert(out, range, 0.0f, c, 0.45f, 0.48f, 0.52f, 0.5f)
            c += step
        }
        return out.toFloatArray()
    }

    private fun boxCorners(b: FloatArray): Array<FloatArray> {
        val x0 = b[0]; val y0 = b[1]; val z0 = b[2]; val x1 = b[3]; val y1 = b[4]; val z1 = b[5]
        return arrayOf(
            floatArrayOf(x0, y0, z0), floatArrayOf(x1, y0, z0), floatArrayOf(x1, y0, z1), floatArrayOf(x0, y0, z1),
            floatArrayOf(x0, y1, z0), floatArrayOf(x1, y1, z0), floatArrayOf(x1, y1, z1), floatArrayOf(x0, y1, z1)
        )
    }

    private fun buildSceneTris(boxes: List<FloatArray>, ramp: FloatArray): FloatArray {
        val out = ArrayList<Float>()
        val palette = arrayOf(
            floatArrayOf(0.55f, 0.38f, 0.20f),
            floatArrayOf(0.45f, 0.45f, 0.48f),
            floatArrayOf(0.70f, 0.45f, 0.10f),
            floatArrayOf(0.35f, 0.50f, 0.55f)
        )
        for ((idx, b) in boxes.withIndex()) {
            val col = palette[idx % palette.size]
            val c = boxCorners(b)
            addQuad(out, arrayOf(c[4], c[5], c[6], c[7]), col[0] * 1.25f, col[1] * 1.25f, col[2] * 1.25f) // top
            addQuad(out, arrayOf(c[0], c[1], c[5], c[4]), col[0], col[1], col[2])
            addQuad(out, arrayOf(c[3], c[7], c[6], c[2]), col[0] * 0.85f, col[1] * 0.85f, col[2] * 0.85f)
            addQuad(out, arrayOf(c[0], c[4], c[7], c[3]), col[0] * 0.7f, col[1] * 0.7f, col[2] * 0.7f)
            addQuad(out, arrayOf(c[1], c[2], c[6], c[5]), col[0] * 0.7f, col[1] * 0.7f, col[2] * 0.7f)
        }
        // Ramp: striped inclined top + side cheeks + back wall.
        val x0 = ramp[0]; val x1 = ramp[1]; val z0 = ramp[2]; val z1 = ramp[3]; val hgt = ramp[4]
        fun rh(x: Float): Float = ((x - x0) / (x1 - x0)).coerceIn(0f, 1f) * hgt
        val strips = 8
        for (i in 0 until strips) {
            val xa = x0 + (x1 - x0) * i / strips
            val xb = x0 + (x1 - x0) * (i + 1) / strips
            val orange = i % 2 == 0
            val r = if (orange) 0.85f else 0.30f
            val g = if (orange) 0.45f else 0.31f
            val bl = if (orange) 0.10f else 0.33f
            addQuad(
                out,
                arrayOf(
                    floatArrayOf(xa, rh(xa), z0), floatArrayOf(xb, rh(xb), z0),
                    floatArrayOf(xb, rh(xb), z1), floatArrayOf(xa, rh(xa), z1)
                ), r, g, bl
            )
        }
        val a = floatArrayOf(x0, 0f, z0); val bb = floatArrayOf(x0, 0f, z1)
        val cc = floatArrayOf(x1, hgt, z1); val d = floatArrayOf(x1, hgt, z0)
        val e = floatArrayOf(x1, 0f, z0); val f = floatArrayOf(x1, 0f, z1)
        addTri(out, a, d, e, 0.40f, 0.22f, 0.08f)
        addTri(out, bb, f, cc, 0.40f, 0.22f, 0.08f)
        addQuad(out, arrayOf(d, cc, f, e), 0.50f, 0.28f, 0.10f)
        return out.toFloatArray()
    }

    private fun buildSceneEdges(boxes: List<FloatArray>, ramp: FloatArray): FloatArray {
        val out = ArrayList<Float>()
        fun edge(a: FloatArray, b: FloatArray) {
            addVert(out, a[0], a[1], a[2], 0.95f, 0.95f, 0.95f, 0.8f)
            addVert(out, b[0], b[1], b[2], 0.95f, 0.95f, 0.95f, 0.8f)
        }
        val pairs = arrayOf(0 to 1, 1 to 2, 2 to 3, 3 to 0, 4 to 5, 5 to 6, 6 to 7, 7 to 4, 0 to 4, 1 to 5, 2 to 6, 3 to 7)
        for (b in boxes) {
            val c = boxCorners(b)
            for ((u, v) in pairs) edge(c[u], c[v])
        }
        val x0 = ramp[0]; val x1 = ramp[1]; val z0 = ramp[2]; val z1 = ramp[3]; val hgt = ramp[4]
        edge(floatArrayOf(x0, 0f, z0), floatArrayOf(x1, hgt, z0))
        edge(floatArrayOf(x0, 0f, z1), floatArrayOf(x1, hgt, z1))
        edge(floatArrayOf(x1, hgt, z0), floatArrayOf(x1, hgt, z1))
        edge(floatArrayOf(x1, hgt, z0), floatArrayOf(x1, 0f, z0))
        edge(floatArrayOf(x1, hgt, z1), floatArrayOf(x1, 0f, z1))
        return out.toFloatArray()
    }

    // ------------------------------------------------------------------ shader

    private fun createProgram(): Int {
        val vs = """
            #version 300 es
            layout(location = 0) in vec3 aPos;
            layout(location = 1) in vec4 aColor;
            uniform mat4 uMvp;
            uniform float uPointSize;
            out vec4 vColor;
            void main() {
                vColor = aColor;
                gl_Position = uMvp * vec4(aPos, 1.0);
                gl_PointSize = uPointSize;
            }
        """.trimIndent()
        val fs = """
            #version 300 es
            precision mediump float;
            in vec4 vColor;
            out vec4 fragColor;
            void main() { fragColor = vColor; }
        """.trimIndent()
        val vShader = compileShader(G.GL_VERTEX_SHADER, vs)
        val fShader = compileShader(G.GL_FRAGMENT_SHADER, fs)
        val prog = G.glCreateProgram()
        G.glAttachShader(prog, vShader)
        G.glAttachShader(prog, fShader)
        G.glLinkProgram(prog)
        val status = IntArray(1)
        G.glGetProgramiv(prog, G.GL_LINK_STATUS, status, 0)
        if (status[0] != G.GL_TRUE) {
            Log.e(TAG, "program link failed: ${G.glGetProgramInfoLog(prog)}")
        }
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
        if (status[0] != G.GL_TRUE) {
            Log.e(TAG, "shader compile failed: ${G.glGetShaderInfoLog(sh)}")
        }
        return sh
    }

    companion object {
        private const val TAG = "BeamRust-GL"
        private const val VERTEX_FLOATS = 7
        private const val WHEEL_SEGMENTS = 14
        private const val MAX_SCENE_FLOATS = 256

        private fun beamKey(a: Int, b: Int): Int {
            val lo = minOf(a, b); val hi = maxOf(a, b)
            return lo * 100000 + hi
        }
    }
}
