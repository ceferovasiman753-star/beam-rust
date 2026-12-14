# Native entry points are looked up by name (Java_com_beamrust_sim_...).
# Keep JNI methods and their class from being shrunk/renamed/obfuscated.
-keep class com.beamrust.sim.NativeSim {
    <methods>;
}
-keepclasseswithmembernames class * {
    native <methods>;
}
