package com.beamrust.sim

/**
 * Mutable control state shared between the UI thread (touch buttons,
 * keyboard) and the GL thread (which forwards it to the Rust core).
 * Fields are volatile because they are written and read on different threads.
 */
class InputState {
    @Volatile var gas: Boolean = false
    @Volatile var brake: Boolean = false
    @Volatile var left: Boolean = false
    @Volatile var right: Boolean = false

    fun clear() {
        gas = false
        brake = false
        left = false
        right = false
    }
}
