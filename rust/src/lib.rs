//! JNI bridge between Kotlin (`com.beamrust.sim.NativeSim`) and the
//! pure-Rust soft-body physics core in `physics.rs`.
//!
//! All entry points follow the Android/JNI naming scheme:
//! `Java_com_beamrust_sim_NativeSim_<fn>` for instance methods.
//! The opaque `Sim` pointer travels through Kotlin as a `Long` handle.

pub mod physics;
pub mod scene;

use jni::objects::{JFloatArray, JIntArray, JObject};
use jni::sys::{jfloat, jint, jlong};
use jni::JNIEnv;
use physics::Sim;

unsafe fn sim_mut(handle: jlong) -> Option<&'static mut Sim> {
    if handle == 0 {
        None
    } else {
        Some(&mut *(handle as *mut Sim))
    }
}

fn write_floats(env: &mut JNIEnv, out: &JFloatArray, data: &[f32]) {
    if let Ok(len) = env.get_array_length(out) {
        let n = (len as usize).min(data.len());
        if n > 0 {
            let _ = env.set_float_array_region(out, 0, &data[..n]);
        }
    }
}

fn write_ints(env: &mut JNIEnv, out: &JIntArray, data: &[i32]) {
    if let Ok(len) = env.get_array_length(out) {
        let n = (len as usize).min(data.len());
        if n > 0 {
            let _ = env.set_int_array_region(out, 0, &data[..n]);
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeCreate(
    _env: JNIEnv,
    _this: JObject,
) -> jlong {
    let sim = Box::new(Sim::new());
    Box::into_raw(sim) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeDestroy(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) {
    if handle != 0 {
        unsafe {
            drop(Box::from_raw(handle as *mut Sim));
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeReset(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        sim.reset();
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeSetInput(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
    throttle: jfloat,
    brake: jfloat,
    steer: jfloat,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        sim.set_input(throttle, brake, steer);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeStep(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
    dt: jfloat,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        sim.step(dt);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetNodeCount(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) -> jint {
    match unsafe { sim_mut(handle) } {
        Some(sim) => sim.node_count() as jint,
        None => 0,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetNodes(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JFloatArray,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        let data = sim.nodes_flat();
        write_floats(&mut env, &out, &data);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetBeamCount(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) -> jint {
    match unsafe { sim_mut(handle) } {
        Some(sim) => sim.beam_count() as jint,
        None => 0,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetBeamIndices(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JIntArray,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        let data = sim.beam_indices_flat();
        write_ints(&mut env, &out, &data);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetBeamRest(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JFloatArray,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        let data = sim.beam_rest_flat();
        write_floats(&mut env, &out, &data);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetFaceIndexCount(
    _env: JNIEnv,
    _this: JObject,
    handle: jlong,
) -> jint {
    match unsafe { sim_mut(handle) } {
        Some(sim) => sim.face_index_count() as jint,
        None => 0,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetFaces(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JIntArray,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        let data = sim.faces_flat();
        write_ints(&mut env, &out, &data);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetWheels(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JFloatArray,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        let data = sim.wheels_flat();
        write_floats(&mut env, &out, &data);
    }
}

#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetChassis(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JFloatArray,
) {
    if let Some(sim) = unsafe { sim_mut(handle) } {
        let data = sim.chassis_flat();
        write_floats(&mut env, &out, &data);
    }
}

/// Static scene data; layout documented in `scene::scene_data`.
#[no_mangle]
pub extern "system" fn Java_com_beamrust_sim_NativeSim_nativeGetScene(
    mut env: JNIEnv,
    _this: JObject,
    handle: jlong,
    out: JFloatArray,
) {
    let _ = handle; // scene is static; handle accepted for a uniform API
    let data = scene::scene_data();
    write_floats(&mut env, &out, &data);
}
