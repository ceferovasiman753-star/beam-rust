package com.beamrust.sim

/** Hold-state for on-screen / keyboard controls, shared UI thread -> GL thread. */
class InputState {
    @Volatile var gas = false
    @Volatile var brake = false
    @Volatile var left = false
    @Volatile var right = false

    /** Swipe steering axis: -1 (full right) .. +1 (full left), set by finger drag. */
    @Volatile var steerAxis = 0f

    fun clear() {
        gas = false
        brake = false
        left = false
        right = false
        steerAxis = 0f
    }
}
