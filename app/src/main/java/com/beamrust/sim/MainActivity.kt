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

/**
 * Single-activity shell: GLSurfaceView + hold-to-actuate touch controls.
 * GAS / BRAKE / left / right set flags in [InputState] while pressed;
 * Reset and the Low/High graphics toggle are plain clicks.
 * WASD / arrow keys also drive (emulator & hardware keyboards).
 */
class MainActivity : Activity() {

    private lateinit var glView: GLSurfaceView
    private lateinit var speedText: TextView
    private lateinit var btnQuality: Button
    private lateinit var btnCamera: Button
    private lateinit var btnCamReset: Button
    private val input = InputState()
    private var renderer: GLRenderer? = null
    private var lastSpeedShown = -1

    // Swipe-steering gesture state (tracked pointer on the steer area).
    private var swipePointerId = -1
    private var swipeStartX = 0f
    private var swipeWidthPx = 200f

    // Camera-swipe gesture state (separate tracked pointer on the cam area).
    private var camPointerId = -1
    private var camLastX = 0f
    private var camLastY = 0f

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        setContentView(R.layout.activity_main)

        glView = findViewById(R.id.glView)
        speedText = findViewById(R.id.speedText)
        btnQuality = findViewById(R.id.btnQuality)
        btnCamera = findViewById(R.id.btnCamera)
        btnCamReset = findViewById(R.id.btnCamReset)
        swipeWidthPx = resources.displayMetrics.density * 150f

        val sim = SoftBodySim()
        val rend = GLRenderer(sim, input, resources.displayMetrics.density) { kmh ->
            if (kmh != lastSpeedShown) {
                lastSpeedShown = kmh
                speedText.post { speedText.text = "$kmh km/h" }
            }
        }
        renderer = rend

        glView.setEGLContextClientVersion(3)
        glView.setEGLConfigChooser(8, 8, 8, 8, 16, 0)
        glView.setRenderer(rend)

        bindHoldButton(R.id.btnGas) { input.gas = it }
        bindHoldButton(R.id.btnBrake) { input.brake = it }
        bindSwipeSteering()
        bindCameraSwipe()

        findViewById<Button>(R.id.btnReset).setOnClickListener {
            rend.resetRequested = true
        }
        btnCamera.setOnClickListener {
            cycleCamera()
        }
        btnCamReset.setOnClickListener {
            rend.resetCamLook()
        }
        btnQuality.setOnClickListener {
            rend.highQuality = !rend.highQuality
            btnQuality.text = if (rend.highQuality) "Graphics: High" else "Graphics: Low"
            glView.requestRender()
        }
    }

    private fun cycleCamera() {
        val rend = renderer ?: return
        val mode = (rend.cameraMode + 1) % 3
        rend.applyCameraMode(mode)
        btnCamera.text = when (mode) {
            0 -> "CAMERA: CHASE"
            1 -> "CAMERA: INTERIOR"
            else -> "CAMERA: HOOD"
        }
        glView.requestRender()
    }

    /**
     * Swipe steering on the transparent bottom area: drag left/right to
     * steer proportionally, release to centre (renderer smooths it).
     * Pedal buttons are separate views on top, so gas/brake can be held
     * with other fingers at the same time (multitouch-safe).
     */
    /**
     * Camera look-around swipe on the upper screen area: dragging turns
     * the view (orbit in chase mode, look direction in cockpit/hood).
     * Tracked by pointer id on its own view, so it never conflicts with
     * steering swipes or held pedals (multitouch-safe).
     */
    private fun bindCameraSwipe() {
        val area = findViewById<View>(R.id.camArea)
        area.setOnTouchListener { view, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    if (camPointerId == -1) {
                        camPointerId = event.getPointerId(0)
                        camLastX = event.x
                        camLastY = event.y
                    }
                }
                MotionEvent.ACTION_MOVE -> {
                    if (camPointerId != -1) {
                        var idx = -1
                        var p = 0
                        while (p < event.pointerCount) {
                            if (event.getPointerId(p) == camPointerId) idx = p
                            p++
                        }
                        if (idx >= 0) {
                            val x = event.getX(idx)
                            val y = event.getY(idx)
                            val dx = x - camLastX
                            val dy = y - camLastY
                            camLastX = x
                            camLastY = y
                            // Drag right -> look right; drag down -> look down.
                            renderer?.addCamLook(dx * 0.0045f, dy * 0.0045f)
                        }
                    }
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    val idx = event.actionIndex
                    if (event.getPointerId(idx) == camPointerId) {
                        camPointerId = -1
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    camPointerId = -1
                }
            }
            true
        }
    }

    private fun bindSwipeSteering() {
        val area = findViewById<View>(R.id.steerArea)
        area.setOnTouchListener { view, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    if (swipePointerId == -1) {
                        swipePointerId = event.getPointerId(0)
                        swipeStartX = event.x
                        input.steerAxis = 0f
                    }
                }
                MotionEvent.ACTION_MOVE -> {
                    if (swipePointerId != -1) {
                        var idx = -1
                        var p = 0
                        while (p < event.pointerCount) {
                            if (event.getPointerId(p) == swipePointerId) idx = p
                            p++
                        }
                        if (idx >= 0) {
                            val dx = event.getX(idx) - swipeStartX
                            // Swipe right -> steer right (-1); swipe left -> left (+1).
                            input.steerAxis = (-dx / swipeWidthPx).coerceIn(-1f, 1f)
                        }
                    }
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    val idx = event.actionIndex
                    if (event.getPointerId(idx) == swipePointerId) {
                        swipePointerId = -1
                        input.steerAxis = 0f
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    swipePointerId = -1
                    input.steerAxis = 0f
                }
            }
            true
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
        swipePointerId = -1
        camPointerId = -1
        input.clear()
        if (::glView.isInitialized) glView.onPause()
    }

    override fun onResume() {
        super.onResume()
        if (::glView.isInitialized) glView.onResume()
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        when (keyCode) {
            KeyEvent.KEYCODE_W, KeyEvent.KEYCODE_DPAD_UP -> input.gas = true
            KeyEvent.KEYCODE_S, KeyEvent.KEYCODE_DPAD_DOWN -> input.brake = true
            KeyEvent.KEYCODE_A, KeyEvent.KEYCODE_DPAD_LEFT -> input.left = true
            KeyEvent.KEYCODE_D, KeyEvent.KEYCODE_DPAD_RIGHT -> input.right = true
            KeyEvent.KEYCODE_R -> renderer?.resetRequested = true
            KeyEvent.KEYCODE_C -> cycleCamera()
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
