# BeamRust — 3D soft-body car simulator for Android

A BeamNG.drive-inspired sandbox built with **pure Kotlin + OpenGL ES 3.0**:
no game engines, no NDK, no Rust, no third-party dependencies — a standard
Android Gradle project (`compileSdk 34`, `minSdk 24`) that any cloud CI can
build on the first try.

## Soft-body physics (`SoftBodySim.kt`)

- Body as a **43-node mass–spring lattice** (~170 beams, sedan
  silhouette with long hood and trunk) on primitive
  `FloatArray`s, solved with a Position Based Dynamics solver at 120 Hz
  substeps — unconditionally stable, unlike raw force springs.
- **Shape matching** to a rigid factory reference (per-node strength
  weakened by accumulated damage, with per-iteration/per-substep caps
  on beam and shape-matching corrections) keeps the body from
  accordioning under acceleration/braking while real dents persist;
  per-component velocity caps and a soft height limiter stop launch
  glitches; per-beam
  **stiffness, damping and a plastic-deformation threshold**.
  Impacts are measured (approach speed along the contact normal):
  light taps do not dent, hard hits yield the contact zone, drag
  neighbouring nodes inward, permanently creep rest lengths (clamped
  to 0.55x-1.35x of factory so the lattice can crumple but never
  explode), and bottoming-out leaves lasting suspension sag.
  Extreme strain breaks beams. Reset restores everything.
- **Four wheels** with raycast-style spring/damper suspension, friction-circle
  clamped tyre grip, engine drive, braking and reverse-when-stopped.
- Node collisions against the ground, the launch ramp (inclined plane)
  and concrete boxes/barriers.
- **Zero allocation in the game loop**: all state lives in preallocated
  primitive arrays; stepping and rendering create no objects per frame.

## Graphics & controls

- Test polygon: striped launch ramp, tall crates, barriers and a landing wall.
- Lambert diffuse + Phong specular lighting in OpenGL ES 3.0 shaders.
- Recognisable car: hood, windshield/rear glass, roof, side windows,
  bumpers, grille, headlights/taillights, side skirts, mirrors and four
  steering/rolling wheels — every panel vertex is blended from live
  soft-body nodes, so the whole skin dents with the lattice.
- Three cameras (HUD button or `C` key): smooth speed-aware chase cam,
  cockpit cam glued to the (deforming) roof with impact shake and
  the windshield glass hidden so the road stays visible, plus a
  low hood cam. Dragging a finger on the upper screen freely looks
  around in every mode; **Reset View** re-centres it.
- **Swipe steering**: drag a finger left/right on the lower screen to
  steer proportionally; releasing centres the wheel smoothly. GAS/BRAKE
  pedals, Reset, camera and graphics buttons sit on top of the swipe
  area, so multitouch (pedal + swipe at once) works. Arrows/WASD too.
- Speedometer and a **Graphics: High/Low** toggle
  (High = filled damage-tinted panels + detail skin +
  dense grid + edges, Low = plain body panels + coarse grid).
  No wireframe overlay or node markers are ever drawn.
- Car panels/beams are tinted by live beam strain and accumulated
  damage (orange → yellow → red) so deformation reads at a glance.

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
