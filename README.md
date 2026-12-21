# Skyforge F-15

A single-file C++ / SDL2 / OpenGL ES 2 flight simulator for Android: an F-15 with a fully modelled cockpit
(moving stick and throttle, HUD, MFDs, gauges), a 6-DOF flight model, procedural terrain, towns, clouds and an airfield.

## Get the APK (built by GitHub)
1. Open the **Actions** tab, pick the latest *Build Android APK* run, download the **Skyforge-F15-apk** artifact, **or**
2. grab `Skyforge-F15.apk` from the **Releases** page (rolling *latest* pre-release).
3. Copy it to the phone, allow "install unknown apps", install. Landscape, full screen.

Every push to `main` rebuilds it (about 5-8 minutes). The APK is built with `-O3` for arm64-v8a.
It is signed with the debug key in `tools/skyforge-debug.keystore` so that new builds install over old ones;
that key is public, so do not use this APK for a store release.

## Play in Cxxdroid instead
Open `app/jni/src/skyforge.cpp` in Cxxdroid (SDL2 + GLESv2). The APK is noticeably faster because Cxxdroid does not optimise by default.

## Controls
| | |
|---|---|
| Stick | drag anywhere on the right half of the screen |
| Throttle | slider on the left; top notch = afterburner |
| Rudder / brake | RUD L, RUD R, BRAKE pads |
| Buttons | VIEW, ASSIST (fly-by-wire on/off), INV (invert pitch), RESET, AIR (air start), PAUSE, GEAR, FLAP, SPBK, MFD L, MFD R, HUD |
| Keyboard | W/S pitch, A/D roll, Q/E rudder, Shift/Ctrl throttle, Space brake, C view, R reset, G gear, F flaps, B speed brake, P pause |

Takeoff: full throttle, at about 170 kt pull back gently, raise the gear once climbing.
Landing: gear and flaps down, about 150 kt, around 800 fpm descent, flare gently, brakes.

## Flight model notes
* Rigid body, RK4 at a fixed 240 Hz, independent of frame rate.
* Mach dependent lift and wave drag, afterburner thrust, fuel burn, spring/damper landing gear with tyre friction.
* ASSIST mode is a fly-by-wire law running at the same fixed rate: stick commands pitch rate and roll rate, a centred stick holds flight path, bank under 30 degrees self-levels, g and angle-of-attack limiters, auto-coordination. ASSIST off = raw surfaces.

## Performance knobs (top of `skyforge.cpp`)
`RENDER_SCALE` (3D resolution, FXAA-upscaled), `RING_COUNT`, `RING_HALF`, `CLOUD_COUNT`, `TARGET_FPS`, `QUALITY_START`.
The game lowers quality by itself if it cannot hold the target frame rate.

## Build locally
`tools/fetch_sdl.sh` downloads SDL2 into the project, then `gradle assembleRelease` (JDK 17, Android SDK + NDK).


## v2: physics rework + airliners
- Aircraft: F-15, Airbus A320, Boeing 737-800, Boeing 747-400 (PLANE button cycles them).
- Per-aircraft data-driven flight model: dynamic-inversion fly-by-wire, input smoothing with expo curves,
  oleo-strut landing gear computed from geometry, ground effect, engine spool, reverse thrust (REVERSE), autopilot (AUTOPILOT: holds altitude, heading and speed).
- Longer 3.5 km runway with a clear approach.
