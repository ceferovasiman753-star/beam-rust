# BeamRust — 3D soft-body car simulator for Android

A BeamNG.drive-inspired sandbox built with **pure Kotlin + OpenGL ES 3.0**:
no game engines, no NDK, no Rust, no third-party dependencies — a standard
Android Gradle project (`compileSdk 34`, `minSdk 24`) that any cloud CI can
build on the first try.

## Soft-body physics (`SoftBodySim.kt`)

- Body as a **27-node mass–spring lattice** (~100 beams) on primitive
  `FloatArray`s, solved with a Position Based Dynamics solver at 120 Hz
  substeps — unconditionally stable, unlike raw force springs.
- Per-beam **stiffness, damping and a plastic-deformation threshold**:
  hard impacts permanently stretch rest lengths and soften beams
  (visible crumpling), extreme strain breaks beams.
- **Four wheels** with raycast-style spring/damper suspension, friction-circle
  clamped tyre grip, engine drive, braking and reverse-when-stopped.
- Node collisions against the ground, the launch ramp (inclined plane)
  and concrete boxes/barriers.
- **Zero allocation in the game loop**: all state lives in preallocated
  primitive arrays; stepping and rendering create no objects per frame.

## Graphics & controls

- Test polygon: striped launch ramp, tall crates, barriers and a landing wall.
- Lambert diffuse + Phong specular lighting in OpenGL ES 3.0 shaders.
- Smooth third-person chase camera following the car's heading.
- Hold-to-press touch buttons: **GAS**, **BRAKE**, **◀ / ▶**, **Reset**,
  speedometer, and a **Graphics: High/Low** toggle
  (High = filled damage-tinted panels + node markers + dense grid + edges,
  Low = wireframe beams + coarse grid).
- Car panels/beams are tinted by live beam strain (orange → yellow → red)
  so deformation reads at a glance. WASD/arrows work on keyboards too.

## Build

Every push to `main` runs `.github/workflows/build.yml`
(`ubuntu-latest`, JDK 17, `setup-gradle`) which builds the debug APK and
uploads `app/build/outputs/apk/debug/app-debug.apk` as an artifact.

Local build: `./gradlew assembleDebug`

## Layout

```
app/src/main/java/com/beamrust/sim/
  MainActivity.kt   activity + touch/keyboard controls
  GLRenderer.kt     OpenGL ES 3.0 scene, lighting, camera (zero-alloc frame)
  SoftBodySim.kt    soft-body physics core (primitive arrays only)
  InputState.kt     shared control flags
.github/workflows/build.yml   CI: build + upload APK artifact
```
