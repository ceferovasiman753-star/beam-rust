package com.beamrust.sim

import android.util.Log

/**
 * JNI bridge to the Rust soft-body core (`libbeamrust.so`).
 *
 * The native functions must be named
 * `Java_com_beamrust_sim_NativeSim_nativeXxx` on the Rust side.
 * All functions take the opaque simulation handle returned by [nativeCreate]
 * (0 means "library unavailable", every call becomes a safe no-op).
 */
class NativeSim {

    private var handle: Long = 0L

    val isReady: Boolean get() = handle != 0L

    init {
        if (isLibraryLoaded) {
            try {
                handle = nativeCreate()
            } catch (t: Throwable) {
                Log.e(TAG, "nativeCreate failed", t)
                handle = 0L
            }
        }
    }

    fun destroy() {
        if (handle != 0L) {
            try {
                nativeDestroy(handle)
            } catch (t: Throwable) {
                Log.w(TAG, "nativeDestroy failed", t)
            }
            handle = 0L
        }
    }

    fun reset() {
        if (handle != 0L) nativeReset(handle)
    }

    /** throttle 0..1, brake 0..1 (brakes, or reverses when stopped), steer -1..1 (+ = left). */
    fun setInput(throttle: Float, brake: Float, steer: Float) {
        if (handle != 0L) nativeSetInput(handle, throttle, brake, steer)
    }

    fun step(dt: Float) {
        if (handle != 0L) nativeStep(handle, dt)
    }

    fun nodeCount(): Int = if (handle != 0L) nativeGetNodeCount(handle) else 0
    fun beamCount(): Int = if (handle != 0L) nativeGetBeamCount(handle) else 0
    fun faceIndexCount(): Int = if (handle != 0L) nativeGetFaceIndexCount(handle) else 0

    fun getNodes(out: FloatArray) {
        if (handle != 0L) nativeGetNodes(handle, out)
    }

    fun getBeamIndices(out: IntArray) {
        if (handle != 0L) nativeGetBeamIndices(handle, out)
    }

    fun getBeamRest(out: FloatArray) {
        if (handle != 0L) nativeGetBeamRest(handle, out)
    }

    fun getFaces(out: IntArray) {
        if (handle != 0L) nativeGetFaces(handle, out)
    }

    /** 4 wheels x 11 floats: pos(3), forward(3), side(3), spin, radius. */
    fun getWheels(out: FloatArray) {
        if (handle != 0L) nativeGetWheels(handle, out)
    }

    /** centre(3), heading(3), side(3), forwardSpeed(1) = 10 floats. */
    fun getChassis(out: FloatArray) {
        if (handle != 0L) nativeGetChassis(handle, out)
    }

    fun getScene(out: FloatArray): Boolean {
        if (handle == 0L) return false
        nativeGetScene(handle, out)
        return true
    }

    private external fun nativeCreate(): Long
    private external fun nativeDestroy(handle: Long)
    private external fun nativeReset(handle: Long)
    private external fun nativeSetInput(handle: Long, throttle: Float, brake: Float, steer: Float)
    private external fun nativeStep(handle: Long, dt: Float)
    private external fun nativeGetNodeCount(handle: Long): Int
    private external fun nativeGetNodes(handle: Long, out: FloatArray)
    private external fun nativeGetBeamCount(handle: Long): Int
    private external fun nativeGetBeamIndices(handle: Long, out: IntArray)
    private external fun nativeGetBeamRest(handle: Long, out: FloatArray)
    private external fun nativeGetFaceIndexCount(handle: Long): Int
    private external fun nativeGetFaces(handle: Long, out: IntArray)
    private external fun nativeGetWheels(handle: Long, out: FloatArray)
    private external fun nativeGetChassis(handle: Long, out: FloatArray)
    private external fun nativeGetScene(handle: Long, out: FloatArray)

    companion object {
        private const val TAG = "BeamRust-Native"

        private val isLibraryLoaded: Boolean = try {
            System.loadLibrary("beamrust")
            true
        } catch (t: Throwable) {
            Log.e(TAG, "libbeamrust.so not loaded (arm64-v8a build required)", t)
            false
        }
    }
}
