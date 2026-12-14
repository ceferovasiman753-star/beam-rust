package com.beamrust.sim

import android.app.Activity
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView
import android.widget.Toast

/**
 * Single-activity shell: GLSurfaceView (game) + touch controls overlay.
 *
 * Buttons are hold-to-actuate: ACTION_DOWN sets the matching [InputState]
 * flag, ACTION_UP/CANCEL clears it. The renderer forwards the flags to
 * the Rust core every frame and also honours WASD / arrow keys.
 */
class MainActivity : Activity() {

    private lateinit var glView: GLSurfaceView
    private lateinit var speedText: TextView
    private lateinit var btnQuality: Button
    private val input = InputState()
    private var sim: NativeSim? = null
    private var renderer: SimRenderer? = null
    private var lastSpeedShown = -1

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        glView = findViewById(R.id.glView)
        speedText = findViewById(R.id.speedText)
        btnQuality = findViewById(R.id.btnQuality)

        val nativeSim = NativeSim()
        sim = nativeSim
        if (!nativeSim.isReady) {
            Toast.makeText(this, "Native physics lib unavailable (arm64-v8a)", Toast.LENGTH_LONG).show()
        }

        val density = resources.displayMetrics.density
        val rend = SimRenderer(nativeSim, input, density) { kmh ->
            if (kmh != lastSpeedShown) {
                lastSpeedShown = kmh
                glView.post { speedText.text = "$kmh km/h" }
            }
        }
        renderer = rend

        glView.setEGLContextClientVersion(3)
        glView.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        glView.setRenderer(rend)
        // Continuous rendering: the Rust core advances with real frame time.

        bindHoldButton(R.id.btnGas) { input.gas = it }
        bindHoldButton(R.id.btnBrake) { input.brake = it }
        bindHoldButton(R.id.btnLeft) { input.left = it }
        bindHoldButton(R.id.btnRight) { input.right = it }

        findViewById<Button>(R.id.btnReset).setOnClickListener {
            rend.resetRequested = true
        }
        btnQuality.setOnClickListener {
            val high = !rend.highQuality
            rend.setHighQuality(high)
            btnQuality.text = if (high) "Graphics: High" else "Graphics: Low"
            glView.requestRender()
        }
    }

    private fun bindHoldButton(id: Int, setter: (Boolean) -> Unit) {
        val button = findViewById<Button>(id)
        button.setOnTouchListener { view, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    view.isPressed = true
                    setter(true)
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    view.isPressed = false
                    setter(false)
                }
            }
            true
        }
    }

    override fun onPause() {
        super.onPause()
        input.clear()
        if (::glView.isInitialized) glView.onPause()
    }

    override fun onResume() {
        super.onResume()
        if (::glView.isInitialized) glView.onResume()
    }

    override fun onDestroy() {
        sim?.destroy()
        sim = null
        super.onDestroy()
    }

    // Keyboard driving (emulator / hardware keyboard): WASD + arrows.
    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        when (keyCode) {
            KeyEvent.KEYCODE_W, KeyEvent.KEYCODE_DPAD_UP -> input.gas = true
            KeyEvent.KEYCODE_S, KeyEvent.KEYCODE_DPAD_DOWN -> input.brake = true
            KeyEvent.KEYCODE_A, KeyEvent.KEYCODE_DPAD_LEFT -> input.left = true
            KeyEvent.KEYCODE_D, KeyEvent.KEYCODE_DPAD_RIGHT -> input.right = true
            KeyEvent.KEYCODE_R -> renderer?.resetRequested = true
            else -> return super.onKeyDown(keyCode, event)
        }
        return true
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent?): Boolean {
        when (keyCode) {
            KeyEvent.KEYCODE_W, KeyEvent.KEYCODE_DPAD_UP -> input.gas = false
            KeyEvent.KEYCODE_S, KeyEvent.KEYCODE_DPAD_DOWN -> input.brake = false
            KeyEvent.KEYCODE_A, KeyEvent.KEYCODE_DPAD_LEFT -> input.left = false
            KeyEvent.KEYCODE_D, KeyEvent.KEYCODE_DPAD_RIGHT -> input.right = false
            else -> return super.onKeyUp(keyCode, event)
        }
        return true
    }
}
