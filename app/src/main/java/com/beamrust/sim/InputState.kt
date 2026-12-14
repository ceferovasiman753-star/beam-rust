package com.beamrust.sim

/** Hold-state for on-screen / keyboard controls, shared UI thread -> GL thread. */
class InputState {
    @Volatile var gas = false
    @Volatile var brake = false
    @Volatile var left = false
    @Volatile var right = false

    fun clear() {
        gas = false
        brake = false
        left = false
        right = false
    }
}
