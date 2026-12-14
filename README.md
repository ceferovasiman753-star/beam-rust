# BeamRust — 3D soft-body car simulator for Android

A minimal BeamNG.drive-inspired sandbox: the **vehicle physics core is written
in Rust** (compiled to `libbeamrust.so` for `arm64-v8a` via `cargo-ndk` + JNI),
the **Android shell is plain Kotlin + OpenGL ES 3.0** with no heavy engines
or third-party UI libraries, keeping the APK small and cloud builds fast.

## Soft-body physics (Rust, `rust/src/physics.rs`)

- **Mass–spring lattice body**: 27 nodes (lower frame + cabin) joined by
  ~120 beams, solved with a Position Based Dynamics distance-constraint
  solver (14 iterations × up to 120 Hz substeps).
- **Per-beam stiffness and damping** (frame rails stiff, diagonals softer).
- **Plastic deformation**: when a beam's strain exceeds its threshold its
  rest length permanently creeps and its stiffness drops — the bodywork
  really crumples and stays crumpled. Extreme strain breaks the beam.
- **4-wheel suspension**: raycast-style spring/damper at each lower corner
  with tyre grip (friction-circle clamped), engine drive, braking and
  reverse-when-stopped.
- **Collisions**: nodes collide with the ground plane, the launch ramp
  (inclined plane) and solid obstacle boxes.

## Scene & controls (Kotlin, OpenGL ES 3.0)

- Test polygon with a striped launch ramp, crates, barriers and a landing wall.
- Smooth third-person chase camera driven by the car's Rust heading.
- Touch controls (hold): **GAS**, **BRAKE** (brakes, reverses when stopped),
  **◀ / ▶**, **Reset**, speedometer, and a **Graphics: High/Low** toggle
  (High = filled deformation-tinted panels + node markers + dense grid,
  Low = wireframe beams + coarse grid).
- Panel/beams are coloured by live beam strain in the renderer, so damage
  shows up as orange → yellow → red.

## Build

Every `git push` to `main` triggers `.github/workflows/build-apk.yml`, which
installs Rust + `cargo-ndk` + Android SDK/NDK 26, runs the Rust unit tests,
cross-compiles the native library for `arm64-v8a`, builds a debug APK with
Gradle and uploads it as a workflow artifact.

Local build (requires Android SDK/NDK, Rust and `cargo-ndk`):

```bash
cargo test --manifest-path rust/Cargo.toml
cargo ndk -t arm64-v8a -o app/src/main/jniLibs build --release --manifest-path rust/Cargo.toml
./gradlew assembleDebug
```

## Layout

```
rust/        physics core (scene.rs, physics.rs, JNI bridge in lib.rs)
app/         Kotlin + OpenGL ES 3.0 Android app
.github/workflows/build-apk.yml   CI: test -> .so -> APK artifact
```
