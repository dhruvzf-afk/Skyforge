// =====================================================================
//  SKYFORGE F-15  -  Flight Simulator  BETA 0.3   (OpenGL ES 2 shader renderer)
//  C++ / SDL2  (made for Cxxdroid, tuned for the iQOO 15R)
//
//  AIRCRAFT : F-15 Eagle in Air Superiority Gray camouflage - lofted fuselage,
//             rectangular intakes with ramps, twin engines + afterburner flames,
//             twin canted fins, AIM-9/AIM-120 missiles, animated all-moving
//             stabilators (differential), rudders, speed brake, retracting gear.
//  COCKPIT  : you sit INSIDE it.  3D control stick tilts with your finger,
//             throttle levers slide, gear handle moves.  Tilted instrument panel
//             with 2 MFDs (attitude ball / engine page / moving map), airspeed,
//             altimeter, Mach and vertical-speed dials, warning lights, a
//             conformal HUD on a glass combiner, canopy glass with reflections.
//  PHYSICS  : 6-DOF rigid body, RK4 @ 240 Hz, Mach-dependent lift & wave drag,
//             real stall, twin-engine thrust + afterburner with altitude lapse,
//             fuel burn, spring/damper gear + tyre friction, brakes, and a
//             fly-by-wire flight-control system (ASSIST) with g / alpha limiters.
//  WORLD    : procedural terrain (forests, farmland, rock, snow, lakes), 4 towns
//             with street grids and houses, airfield, windsock, fuel tanks, lit
//             clouds + moving cloud shadows, height fog, ACES tonemapping.
//
//  TOUCH    : left slider = throttle (top notch = AFTERBURNER)
//             right side drag = stick (pitch/roll)   RUD L / RUD R / BRAKE
//             top-right buttons: VIEW ASSIST INV RESET AIR PAUSE GEAR FLAP SPBK
//                                MFD L  MFD R  HUD(declutter)
//             In the cockpit you can also tap the gear handle and the flap /
//             speed-brake switches on the panel.
//  KEYS     : W/S pitch  A/D roll  Q/E rudder  Shift/Ctrl throttle  Space brake
//             C view  R reset  G gear  F flaps  B speed brake  P pause
//  TIP      : throttle to the top notch (AB), at ~170 kt (315 km/h) pull the
//             stick down gently, then raise the gear (GEAR) once climbing.
//  LINK     : SDL2 + GLESv2 (same as your 3D test room).
// =====================================================================
#if __has_include(<SDL2/SDL.h>)
#include <SDL2/SDL.h>
#else
#include <SDL.h>              // SDL source tree (Android build)
#endif
#if __has_include(<SDL2/SDL_opengles2.h>)
#include <SDL2/SDL_opengles2.h>
#elif __has_include(<SDL_opengles2.h>)
#include <SDL_opengles2.h>
#else
#include <GLES2/gl2.h>
#endif
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <string>

// ---------------------- quality knobs (lower if slow) ----------------
static const int    RING_COUNT = 7;      // terrain LOD rings
static const int    RING_HALF  = 48;     // cells per ring = 2*HALF per side
static const double RING_CS0   = 4.0;    // finest cell size (m)
static const double RING_MUL   = 2.0;    // each ring is 2x coarser (reach ~18 km)
static const int    FUS_RING   = 56;     // fuselage smoothness
static const int    WING_AF    = 18;     // airfoil points per surface
static const int    WING_SPAN  = 20;     // stations along a wing
static const int    CLOUD_COUNT= 44;
static const int    MSAA       = 0;      // window MSAA (0 = off: the render-scale pass already does FXAA)
static const double RENDER_SCALE = 0.90;   // 3D resolution relative to the screen (auto-lowered if the frame rate drops)
static const double TARGET_FPS = 60.0;   // frame limiter (display may be 120/144 Hz)
static const int    QUALITY_START = 0;   // 0 = full, 1 = no cloud shadows + lighter trees + lower res, 2 = no trees (auto-drops if < 60 fps)
// ---------------------------------------------------------------------

static const double PI = 3.14159265358979323846;

// ============================ MATH ===================================
struct V3 { double x, y, z; };
static inline V3 operator+(V3 a, V3 b) { return V3{a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V3 operator-(V3 a, V3 b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V3 operator*(V3 a, double s) { return V3{a.x * s, a.y * s, a.z * s}; }
static inline V3 operator-(V3 a) { return V3{-a.x, -a.y, -a.z}; }
static inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V3 cross(V3 a, V3 b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline double len(V3 a) { return sqrt(dot(a, a)); }
static inline V3 norm(V3 a) { double l = len(a); return l > 1e-12 ? a * (1.0 / l) : V3{0, 0, 0}; }
static inline double clampd(double v, double a, double b) { return v < a ? a : (v > b ? b : v); }
static inline double lerp(double a, double b, double t) { return a + (b - a) * t; }
static inline double smooth01(double t) { t = clampd(t, 0, 1); return t * t * (3 - 2 * t); }
static inline double sstep(double a, double b, double x) { return smooth01((x - a) / (b - a)); }

struct Q { double w, x, y, z; };
static inline Q qmul(Q a, Q b) {
    return Q{a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
             a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
             a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
             a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
static inline Q qconj(Q a) { return Q{a.w, -a.x, -a.y, -a.z}; }
static inline Q qnorm(Q a) {
    double l = sqrt(a.w * a.w + a.x * a.x + a.y * a.y + a.z * a.z);
    return Q{a.w / l, a.x / l, a.y / l, a.z / l};
}
static inline V3 qrot(Q q, V3 v) {
    V3 u{q.x, q.y, q.z};
    V3 t = cross(u, v) * 2.0;
    return v + t * q.w + cross(u, t);
}

// ============================ NOISE / TERRAIN ========================
static inline double hash2(int x, int y) {
    unsigned h = (unsigned)x * 374761393u + (unsigned)y * 668265263u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= h >> 16;
    return (h & 0xFFFFFF) / 16777215.0;
}
static double vnoise(double x, double y) {
    int xi = (int)floor(x), yi = (int)floor(y);
    double fx = x - xi, fy = y - yi;
    double u = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
    double v = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
    double a = hash2(xi, yi), b = hash2(xi + 1, yi), c = hash2(xi, yi + 1), d = hash2(xi + 1, yi + 1);
    return lerp(lerp(a, b, u), lerp(c, d, u), v);
}
static double fbm(double x, double y, int oct) {
    double s = 0, a = 0.5, n = 0;
    for (int i = 0; i < oct; i++) {
        s += a * vnoise(x, y); n += a;
        x = x * 2.03 + 17.1; y = y * 2.03 + 9.7; a *= 0.5;
    }
    return s / n;
}
static const double RWY_LEN = 3500.0, RWY_HW = 30.0;    // runway length and half width (m)
static const double RWY_X0 = -300, RWY_X1 = 3800;       // flat airfield zone
static const double BASE_Y = 12.0;                    // land baseline; lakes sink below 0 = water level
// raw terrain: lakes are below 0 (rendered as water).  Physics uses terrainH (>= 0).
static double terrainBase(double x, double z) {
    double dx = fmax(fmax(RWY_X0 - x, x - RWY_X1), 0.0), dz = fabs(z);
    double d = sqrt(dx * dx * 0.05 + dz * dz);                  // flat zone stretched along the runway axis: a clear approach path
    double flat = sstep(250, 1800, d);
    if (flat <= 0) return BASE_Y;
    double n = fbm(x * 0.00045 + 3.7, z * 0.00045 + 8.1, 4);
    double m = fmax(0.0, n - 0.47) * 2.2;
    double lakeN = fbm(x * 0.0009 + 51.3, z * 0.0009 + 27.9, 3);
    double lake = sstep(0.41, 0.32, lakeN);
    double hills = 1500.0 * m * m + 45.0 * fbm(x * 0.0035, z * 0.0035, 3);
    double h = hills * (1.0 - lake) - 26.0 * lake;
    return BASE_Y + h * flat;
}
struct Town { double x, z, r, h; };
static Town g_towns[4];
static int g_nTowns = 0;
static double terrainRaw(double x, double z) {
    double h = terrainBase(x, z);
    for (int i = 0; i < g_nTowns; i++) {                       // towns sit on flattened plateaus
        double dx = x - g_towns[i].x, dz = z - g_towns[i].z;
        if (dx > 420 || dx < -420 || dz > 420 || dz < -420) continue;
        double w = 1.0 - sstep(g_towns[i].r * 0.85, g_towns[i].r * 1.35, sqrt(dx * dx + dz * dz));
        if (w > 0) h = lerp(h, g_towns[i].h, w);
    }
    return h;
}
static inline double terrainH(double x, double z) { double h = terrainRaw(x, z); return h > 0 ? h : 0.0; }

// ---- town sites: moderately flat, dry patches a few km from the airfield (deterministic) ----
static void findTowns() {
    struct Cand { double x, z, d, h; };
    std::vector<Cand> cs;
    g_nTowns = 0;
    for (double d = 3200; d <= 10500; d += 400)
        for (int a = 0; a < 36; a++) {
            double th = 2 * PI * a / 36 + d * 0.0013, x = 1800 + d * cos(th), z = d * sin(th);
            double mn = 1e9, mx = -1e9, sum = 0;
            for (int k = 0; k < 13; k++) {
                double rr = k == 0 ? 0 : (k < 7 ? 130 : 280), ph = k * 1.0472;
                double h = terrainBase(x + rr * cos(ph), z + rr * sin(ph));
                mn = fmin(mn, h); mx = fmax(mx, h); sum += h;
            }
            if (mn > 4.0 && mx - mn < 26.0 && mx < 220.0) cs.push_back(Cand{x, z, d, sum / 13});
        }
    for (size_t i = 0; i < cs.size() && g_nTowns < 4; i++) {
        bool ok = true;
        for (int k = 0; k < g_nTowns; k++) if (hypot(cs[i].x - g_towns[k].x, cs[i].z - g_towns[k].z) < 2300) ok = false;
        if (ok) { g_towns[g_nTowns] = Town{cs[i].x, cs[i].z, 250.0, cs[i].h}; g_nTowns++; }
    }
}

// ============================ AIRCRAFT TYPES + FLIGHT MODEL ===========================
// 6-DOF rigid body, RK4 @ 240 Hz.  Every aircraft is described by one AcType record (mass, inertia, aero, engines, gear,
// control-law limits); the same flight model flies the F-15 and the airliners.
// body axes: x forward, y up, z right.  w.x = roll(+right wing down), w.y = yaw(+nose left), w.z = pitch(+nose up)
struct Ctl { double elev = 0, ail = 0, rud = 0, thr = 0, ab = 0, brake = 0, flap = 0, spbrk = 0, gear = 1, rev = 0; };
struct St { V3 p, v; Q q; V3 w; };      // pos(world) vel(world) att(body->world) rates(body)
struct Dv { V3 dp, dv; Q dq; V3 dw; };

static const int MAXG = 5, MAXSK = 18;
struct AcType {
    const char* name; const char* tag; bool fighter; int nEng;
    double mass0, fuelMax, fuel0;                               // empty mass (incl. payload), tank capacity, start fuel (kg)
    double S, b, c, Ixx, Iyy, Izz;                              // wing area, span, mean chord, inertias (roll, yaw, pitch)
    double T0, Tab, thrIdle, tsfc, ffIdle;                      // static thrust per engine (N), afterburner thrust (N), idle fraction, fuel per newton-second, idle fuel flow
    double spoolUp, spoolDn, revFrac;                           // engine time constants (s), reverse thrust fraction
    double CL0, CLa, aStall, CLflap, CD0, CDflap, CDgear, CDsb, kInd, CYb, mcrit;
    double cm0, cmA, cmQ, elevEff, clB, clP, clR, ailEff, cnB, cnR, rudEff, washV;
    int nGear; V3 gear[MAXG]; double share[MAXG]; double gStatic, gStroke, muRoll, muBrake, steerMax;
    int nSkid; V3 skid[MAXSK];
    double qMax, pMax, nzMax, nzMin, aLim, Kq, Kp, bankLvl, bankMax, vCtl, vG, expo, cmdTc;
    double vRot, vApp, vCruise; int flapSteps; bool hasAB;
    double chaseD, chaseH, wingY;                               // chase camera distance / height, wing height over wheel contact (ground effect)
    double gK[MAXG], gC[MAXG], gCr[MAXG];                       // derived: oleo spring and damping per leg
};
static AcType TYPES[4];
static const AcType* AT = &TYPES[0];
static int g_type = 0;

static void deriveGear(AcType& t) {
    const double g = 9.81;
    // load share from geometry: the CG is the origin, so the nose leg carries xm/(xn - xm) of the weight
    double xm = 0; int nm = 0;
    for (int i = 1; i < t.nGear; i++) { xm += t.gear[i].x; nm++; }
    xm /= nm;
    double ns = clampd(-xm / (t.gear[0].x - xm), 0.03, 0.4);
    t.share[0] = ns;
    for (int i = 1; i < t.nGear; i++) t.share[i] = (1.0 - ns) / nm;
    for (int i = 0; i < t.nGear; i++) {
        double load = (t.mass0 + t.fuel0) * g * t.share[i];
        double m = load / g;
        t.gK[i] = load / t.gStatic;
        t.gC[i] = 2.0 * 0.45 * sqrt(t.gK[i] * m);
        t.gCr[i] = 2.0 * 0.85 * sqrt(t.gK[i] * m);
    }
}
static void initTypes() {
    AcType& f = TYPES[0];
    f.name = "F-15 EAGLE"; f.tag = "F15"; f.fighter = true; f.nEng = 2;
    f.mass0 = 13200; f.fuelMax = 6100; f.fuel0 = 5200;
    f.S = 56.5; f.b = 13.05; f.c = 5.37; f.Ixx = 36000; f.Iyy = 200000; f.Izz = 190000;
    f.T0 = 65200; f.Tab = 81000; f.thrIdle = 0.05; f.tsfc = 0; f.ffIdle = 0.15;
    f.spoolUp = 0.6; f.spoolDn = 0.5; f.revFrac = 0;
    f.CL0 = 0.04; f.CLa = 3.5; f.aStall = 0.50; f.CLflap = 0.28; f.CD0 = 0.0215; f.CDflap = 0.014; f.CDgear = 0.016; f.CDsb = 0.042;
    f.kInd = 0.13; f.CYb = 1.0; f.mcrit = 0.9;
    f.cm0 = 0.02; f.cmA = -0.55; f.cmQ = -9.0; f.elevEff = 0.62; f.clB = -0.06; f.clP = -0.40; f.clR = -0.03; f.ailEff = 0.105;
    f.cnB = -0.10; f.cnR = -0.30; f.rudEff = 0.075; f.washV = 40.0;
    f.nGear = 3; f.gear[0] = {4.10, -2.05, 0}; f.gear[1] = {-1.30, -2.05, -1.40}; f.gear[2] = {-1.30, -2.05, 1.40};
    f.share[0] = 0.10; f.share[1] = 0.45; f.share[2] = 0.45;
    f.gStatic = 0.22; f.gStroke = 0.55; f.muRoll = 0.02; f.muBrake = 0.5; f.steerMax = 0.5;
    static const V3 SK[14] = {{9.2, -0.15, 0}, {2.0, -1.0, -1.45}, {2.0, -1.0, 1.45}, {-9.9, -0.5, -0.9}, {-9.9, -0.5, 0.9},
                              {-4.8, 0.15, -6.5}, {-4.8, 0.15, 6.5}, {-7.0, -0.1, -4.3}, {-7.0, -0.1, 4.3},
                              {-6.6, 3.55, -2.3}, {-6.6, 3.55, 2.3}, {0.5, -1.0, 0}, {-5.0, -0.9, 0}, {3.5, 1.6, 0}};
    f.nSkid = 14; for (int i = 0; i < 14; i++) f.skid[i] = SK[i];
    f.qMax = 0.60; f.pMax = 3.4; f.nzMax = 9.0; f.nzMin = -3.0; f.aLim = 0.46; f.Kq = 7.0; f.Kp = 9.0; f.bankLvl = 0.52; f.bankMax = 9; f.vCtl = 45; f.vG = 75;
    f.expo = 0.60; f.cmdTc = 0.06; f.vRot = 82; f.vApp = 75; f.vCruise = 250; f.flapSteps = 1; f.hasAB = true;
    f.chaseD = 13; f.chaseH = 3.5; f.wingY = 1.5;

    // ---------------- Airbus A320 (CFM56-5B, loaded about 62 t) ----------------
    AcType& a = TYPES[1];
    a.name = "AIRBUS A320"; a.tag = "A320"; a.fighter = false; a.nEng = 2;
    a.mass0 = 53600; a.fuelMax = 19000; a.fuel0 = 9000;
    a.S = 122.6; a.b = 35.8; a.c = 4.29; a.Ixx = 5.0e6; a.Iyy = 1.3e7; a.Izz = 1.0e7;
    a.T0 = 117000; a.Tab = 0; a.thrIdle = 0.07; a.tsfc = 1.15e-5; a.ffIdle = 0.12;
    a.spoolUp = 2.4; a.spoolDn = 1.8; a.revFrac = 0.35;
    a.CL0 = 0.12; a.CLa = 5.0; a.aStall = 0.27; a.CLflap = 0.95; a.CD0 = 0.0225; a.CDflap = 0.075; a.CDgear = 0.022; a.CDsb = 0.060;
    a.kInd = 0.040; a.CYb = 0.95; a.mcrit = 0.78;
    a.cm0 = 0.035; a.cmA = -0.9; a.cmQ = -22.0; a.elevEff = 1.0; a.clB = -0.10; a.clP = -0.50; a.clR = 0.02; a.ailEff = 0.10;
    a.cnB = -0.12; a.cnR = -0.35; a.rudEff = 0.085; a.washV = 0;
    a.nGear = 3; a.gear[0] = {11.8, -3.65, 0}; a.gear[1] = {-1.1, -3.65, -3.8}; a.gear[2] = {-1.1, -3.65, 3.8};
    a.share[0] = 0.08; a.share[1] = 0.46; a.share[2] = 0.46;
    a.gStatic = 0.30; a.gStroke = 0.80; a.muRoll = 0.016; a.muBrake = 0.45; a.steerMax = 0.38;
    static const V3 SA[12] = {{14.2, -0.9, 0}, {2.5, -2.3, -1.2}, {2.5, -2.3, 1.2}, {-12.0, -2.2, 0}, {-19.5, -0.45, 0}, {-23.0, 0.4, 0},
                              {2.0, -3.1, -5.75}, {2.0, -3.1, 5.75}, {-3.0, 0.9, -17.9}, {-3.0, 0.9, 17.9}, {0.5, 2.2, -8}, {0.5, 2.2, 8}};
    a.nSkid = 12; for (int i = 0; i < 12; i++) a.skid[i] = SA[i];
    a.qMax = 0.10; a.pMax = 0.26; a.nzMax = 2.5; a.nzMin = -1.0; a.aLim = 0.24; a.Kq = 2.6; a.Kp = 3.2; a.bankLvl = 0.58; a.bankMax = 1.17; a.vCtl = 55; a.vG = 85;
    a.expo = 0.40; a.cmdTc = 0.25; a.vRot = 72; a.vApp = 70; a.vCruise = 230; a.flapSteps = 3; a.hasAB = false;
    a.chaseD = 45; a.chaseH = 9; a.wingY = 2.0;

    // ---------------- Boeing 737-800 (CFM56-7B, loaded about 62 t) ----------------
    AcType& e = TYPES[2];
    e = a; e.name = "BOEING 737-800"; e.tag = "B738";
    e.mass0 = 53400; e.fuelMax = 20800; e.fuel0 = 9000;
    e.S = 124.6; e.b = 35.8; e.c = 3.96; e.Ixx = 5.1e6; e.Iyy = 1.35e7; e.Izz = 1.05e7;
    e.T0 = 121000; e.CLa = 4.9; e.aStall = 0.28; e.CLflap = 1.0; e.CD0 = 0.0235; e.kInd = 0.042; e.mcrit = 0.79;
    e.gear[0] = {11.2, -3.5, 0}; e.gear[1] = {-1.0, -3.5, -3.5}; e.gear[2] = {-1.0, -3.5, 3.5};
    e.elevEff = 1.0; e.cmA = -0.85;
    e.qMax = 0.11; e.pMax = 0.30; e.vRot = 74; e.vApp = 72; e.vCruise = 232; e.chaseD = 44;
    e.nSkid = 12; { static const V3 SB[12] = {{13.8, -0.8, 0}, {2.4, -2.2, -1.2}, {2.4, -2.2, 1.2}, {-12.0, -2.1, 0}, {-19.8, -0.3, 0}, {-22.6, 0.4, 0},
                    {2.0, -2.9, -5.7}, {2.0, -2.9, 5.7}, {-2.8, 0.9, -17.9}, {-2.8, 0.9, 17.9}, {0.5, 2.2, -8}, {0.5, 2.2, 8}};
                    for (int i = 0; i < 12; i++) e.skid[i] = SB[i]; }

    // ---------------- Boeing 747-400 (PW4056, loaded about 330 t) ----------------
    AcType& j = TYPES[3];
    j.name = "BOEING 747-400"; j.tag = "B744"; j.fighter = false; j.nEng = 4;
    j.mass0 = 230000; j.fuelMax = 175000; j.fuel0 = 100000;
    j.S = 511; j.b = 64.4; j.c = 8.3; j.Ixx = 8.0e7; j.Iyy = 2.4e8; j.Izz = 1.8e8;
    j.T0 = 252000; j.Tab = 0; j.thrIdle = 0.06; j.tsfc = 1.05e-5; j.ffIdle = 0.20;
    j.spoolUp = 3.4; j.spoolDn = 2.4; j.revFrac = 0.30;
    j.CL0 = 0.15; j.CLa = 4.6; j.aStall = 0.26; j.CLflap = 1.25; j.CD0 = 0.0210; j.CDflap = 0.070; j.CDgear = 0.021; j.CDsb = 0.055;
    j.kInd = 0.047; j.CYb = 0.95; j.mcrit = 0.85;
    j.cm0 = 0.04; j.cmA = -0.95; j.cmQ = -26.0; j.elevEff = 1.0; j.clB = -0.11; j.clP = -0.50; j.clR = 0.02; j.ailEff = 0.095;
    j.cnB = -0.13; j.cnR = -0.38; j.rudEff = 0.085; j.washV = 0;
    j.nGear = 5; j.gear[0] = {25.5, -5.2, 0}; j.gear[1] = {-1.2, -5.2, -5.6}; j.gear[2] = {-1.2, -5.2, 5.6};
    j.gear[3] = {-2.4, -5.2, -2.3}; j.gear[4] = {-2.4, -5.2, 2.3};
    j.share[0] = 0.06; j.share[1] = 0.235; j.share[2] = 0.235; j.share[3] = 0.235; j.share[4] = 0.235;
    j.gStatic = 0.38; j.gStroke = 0.95; j.muRoll = 0.017; j.muBrake = 0.42; j.steerMax = 0.32;
    static const V3 SJ[14] = {{30.2, -1.5, 0}, {20.0, -2.0, 0}, {-8.0, -3.0, 0}, {-26.0, -0.6, 0}, {-34.0, 0.2, 0}, {-36.0, 1.0, 0},
                              {2.0, -4.85, -12.6}, {2.0, -4.85, 12.6}, {-3.0, -3.8, -25.4}, {-3.0, -3.8, 25.4}, {-8.0, 2.5, -31.8}, {-8.0, 2.5, 31.8}, {-3, 3.5, -12}, {-3, 3.5, 12}};
    j.nSkid = 14; for (int i = 0; i < 14; i++) j.skid[i] = SJ[i];
    j.qMax = 0.075; j.pMax = 0.20; j.nzMax = 2.5; j.nzMin = -1.0; j.aLim = 0.22; j.Kq = 2.0; j.Kp = 2.4; j.bankLvl = 0.58; j.bankMax = 1.17; j.vCtl = 65; j.vG = 90;
    j.expo = 0.45; j.cmdTc = 0.35; j.vRot = 84; j.vApp = 78; j.vCruise = 250; j.flapSteps = 3; j.hasAB = false;
    j.chaseD = 75; j.chaseH = 14; j.wingY = 3.0;
    for (int i = 0; i < 4; i++) deriveGear(TYPES[i]);
}

static St ac;
static Ctl ctl;
static bool crashed = false, paused = false;
static V3 SUN;
static double g_fuel = 5200.0, g_gearPos = 1.0;
static double g_nz = 1.0, g_mach = 0, g_alphaDeg = 0, g_rpm = 0.3, g_abFx = 0;
static bool g_onGround = false;
static double g_touchSink = 0;      // vertical speed at the last touchdown (m/s), for the HUD message

// International Standard Atmosphere
static inline double isaT(double h) { return h < 11000 ? 288.15 - 0.0065 * h : 216.65; }
static inline double isaRho(double h) {
    if (h < 11000) return 1.225 * pow(isaT(h) / 288.15, 4.2559);
    return 0.3639 * exp(-(h - 11000) / 6341.6);
}
static inline double soundSpeed(double alt) { return 20.05 * sqrt(isaT(alt)); }

static double massNow() { return AT->mass0 + g_fuel; }

static void forces(const St& s, const Ctl& c, V3& F, V3& M) {
    const AcType& T = *AT;
    Q qi = qconj(s.q);
    V3 vb = qrot(qi, s.v);
    double V = len(vb), Vm = fmax(V, 0.5);
    double alpha = atan2(-vb.y, vb.x);
    double beta = asin(clampd(vb.z / Vm, -1, 1));
    double alt = fmax(s.p.y - BASE_Y, 0.0);
    double rho = isaRho(alt);
    double M_ = V / soundSpeed(alt);
    double qd = 0.5 * rho * V * V;
    double qs = qd * T.S;
    double gnd = terrainH(s.p.x, s.p.z);
    double hAgl = s.p.y - gnd;
    const bool nearGnd = hAgl < 70.0 + T.b;                       // skip all contact sampling when clearly airborne
    // ---- ground effect: induced drag falls and lift rises within about one span of the ground
    double hw = fmax(hAgl + T.gear[1].y + T.wingY, 0.3);          // wing height above the ground
    double hb = 16.0 * hw / T.b;
    double ge = 1.0 / (1.0 + hb * hb);                           // 0 high up .. ~1 on the ground
    // ---- lift / drag
    double CLa, CD0, kI, asx;
    if (T.fighter) {
        double mf = 1.0 + 0.10 * sstep(0.8, 1.0, M_) - 0.42 * sstep(1.0, 2.3, M_);
        CLa = T.CLa * mf;
        CD0 = T.CD0 + 0.011 * sstep(0.9, 1.1, M_) - 0.004 * sstep(1.4, 2.4, M_) + T.CDgear * c.gear + T.CDflap * c.flap + T.CDsb * c.spbrk;
        kI = T.kInd + 0.10 * sstep(1.0, 1.8, M_);
        asx = T.aStall + 0.07 * c.flap;
    } else {
        double mm = fmin(M_, 0.86);
        CLa = T.CLa / sqrt(fmax(1.0 - mm * mm, 0.25));          // Prandtl-Glauert
        double dm = fmax(M_ - T.mcrit, 0.0);
        CD0 = T.CD0 + T.CDgear * c.gear + T.CDflap * c.flap + T.CDsb * c.spbrk + 22.0 * dm * dm * dm + 3.0 * dm * dm;
        kI = T.kInd;
        asx = T.aStall - 0.03 * c.flap;
    }
    double sig = 1.0 / (1.0 + exp(-(fabs(alpha) - asx) * 22.0));
    double CLlin = T.CL0 + T.CLflap * c.flap + CLa * clampd(alpha, -0.55, 0.55);
    CLlin *= 1.0 + 0.10 * ge;
    double CLps = 0.95 * sin(2 * alpha);
    double CL = (1 - sig) * CLlin + sig * CLps;
    if (!T.fighter) CL *= 1.0 - 0.30 * c.spbrk;                  // spoilers dump lift
    double CD = CD0 + kI * (1.0 - 0.55 * ge) * CL * CL + sig * 1.1 * sin(alpha) * sin(alpha);
    double sa = sin(alpha), ca = cos(alpha);
    V3 Fb{qs * CL * sa, qs * CL * ca, -qs * T.CYb * beta};
    Fb = Fb - (vb * (1.0 / Vm)) * (qs * CD);
    // ---- engines: lapse with density and Mach, spool-up handled by ctl.thr
    double thrMax;
    double rr = rho / 1.225;
    double fuelOK = g_fuel > 0 ? 1.0 : 0.0;
    double Teng;
    if (T.fighter) {
        double rhoF = pow(rr, 0.78);
        double ram = clampd(1.0 + 0.5 * M_ - 0.12 * M_ * M_, 0.6, 1.6);
        thrMax = (c.thr * T.T0 * T.nEng + c.ab * T.Tab) * rhoF * ram;
    } else {
        double lapse = pow(rr, 0.72) * clampd(1.0 - 0.55 * M_ + 0.08 * M_ * M_, 0.25, 1.0);
        double lvl = T.thrIdle + (1.0 - T.thrIdle) * c.thr;
        thrMax = lvl * T.T0 * T.nEng * lapse;
    }
    Teng = thrMax * fuelOK;
    if (c.rev > 0.5 && g_onGround && !T.fighter) Teng = -T.revFrac * T.T0 * T.nEng * (0.15 + 0.85 * c.thr) * fuelOK * clampd(V / 25.0, 0.0, 1.0);
    Fb.x += Teng;
    // ---- landing gear first (needs the world-space velocity), summed into F/M below
    F = qrot(s.q, Fb);
    F.y -= (T.mass0 + g_fuel) * 9.81;

    // ---- moments
    double Vd = fmax(V, 12.0);
    double pr = s.w.x, yr = s.w.y, qr = s.w.z;
    double Cm = T.cm0 + T.cmA * sin(clampd(alpha, -1.0, 1.0)) + T.cmQ * qr * T.c / (2 * Vd);
    double Cl = T.clB * beta + T.clP * pr * T.b / (2 * Vd) + T.clR * yr * T.b / (2 * Vd);
    double Cn = T.cnB * beta + T.cnR * yr * T.b / (2 * Vd);
    double ctlQ = 0.5 * rho * (V * V + T.washV * T.washV * c.thr) * T.S;
    double stall = 1.0 - 0.6 * sig;                                           // controls weaken past stall
    M.z = qs * T.c * Cm + ctlQ * T.c * T.elevEff * c.elev * stall;
    M.x = qs * T.b * Cl + ctlQ * T.b * T.ailEff * c.ail * stall;
    M.y = qs * T.b * Cn + ctlQ * T.b * (-T.rudEff * c.rud + 0.012 * c.ail) * stall;
    // engine asymmetric / pitching effects are neglected (no engine-out modelling)

    // ---- landing gear (only when down): oleo spring/damper + tyre friction, steerable nose wheel
    bool touch = false;
    if (nearGnd && c.gear > 0.85) {
        for (int i = 0; i < T.nGear; i++) {
            V3 r = T.gear[i];
            V3 pw = s.p + qrot(s.q, r);
            double depth = terrainH(pw.x, pw.z) - pw.y;
            if (depth <= 0) continue;
            touch = true;
            V3 vw = s.v + qrot(s.q, cross(s.w, r));
            double Cd = vw.y < 0 ? T.gC[i] : T.gCr[i];                // stiffer on rebound: no bouncing
            double N = T.gK[i] * depth - Cd * vw.y;
            if (depth > T.gStroke) N += 6.0 * T.gK[i] * (depth - T.gStroke);   // bottomed out
            N = clampd(N, 0, 40.0 * T.gK[i] * T.gStatic);
            V3 Fw{0, N, 0};
            double vs0 = T.fighter ? 14.0 : 9.0;
            double steer = (i == 0) ? c.rud * T.steerMax / (1.0 + (len(s.v) / vs0) * (len(s.v) / vs0)) : 0.0;   // tiller authority fades with speed
            V3 f = qrot(s.q, V3{cos(steer), 0, sin(steer)}); f.y = 0;
            V3 sd = qrot(s.q, V3{-sin(steer), 0, cos(steer)}); sd.y = 0;
            double lf = len(f), ls = len(sd);
            if (lf > 1e-6 && ls > 1e-6) {
                f = f * (1 / lf); sd = sd * (1 / ls);
                double vf = dot(vw, f), vs = dot(vw, sd);
                double mu = T.muRoll + ((i > 0) ? c.brake * T.muBrake : 0.0);
                double slipV = T.fighter ? 0.30 : 0.45;
                Fw = Fw + f * (-N * mu * tanh(vf / 0.6)) + sd * (-N * 0.95 * tanh(vs / slipV));
            }
            F = F + Fw;
            M = M + cross(r, qrot(qi, Fw));
        }
    }
    g_onGround = g_onGround || touch;
    // ---- body scrape points: stiff skid
    for (int i = 0; nearGnd && i < T.nSkid; i++) {
        V3 r = T.skid[i];
        V3 pw = s.p + qrot(s.q, r);
        double depth = terrainH(pw.x, pw.z) - pw.y;
        if (depth <= 0) continue;
        V3 vw = s.v + qrot(s.q, cross(s.w, r));
        double kS = 12.0 * T.gK[0] * 0.5 + 3.0e5;
        double N = clampd(kS * depth - 0.1 * kS * vw.y, 0, 60.0 * T.gK[0] * T.gStatic);
        V3 Fw{-N * 0.5 * tanh(vw.x / 0.4), N, -N * 0.5 * tanh(vw.z / 0.4)};
        F = F + Fw;
        M = M + cross(r, qrot(qi, Fw));
    }
}

static Dv deriv(const St& s, const Ctl& c) {
    V3 F, M;
    forces(s, c, F, M);
    Dv d;
    double mass = massNow();
    d.dp = s.v;
    d.dv = F * (1.0 / mass);
    Q wq{0, s.w.x, s.w.y, s.w.z};
    Q t = qmul(s.q, wq);
    d.dq = Q{0.5 * t.w, 0.5 * t.x, 0.5 * t.y, 0.5 * t.z};
    const double Ixx = AT->Ixx, Iyy = AT->Iyy, Izz = AT->Izz;
    V3 Iw{Ixx * s.w.x, Iyy * s.w.y, Izz * s.w.z};
    V3 g = cross(s.w, Iw);
    d.dw = V3{(M.x - g.x) / Ixx, (M.y - g.y) / Iyy, (M.z - g.z) / Izz};
    return d;
}
static St addS(const St& s, const Dv& d, double h) {
    St r;
    r.p = s.p + d.dp * h; r.v = s.v + d.dv * h;
    r.q = qnorm(Q{s.q.w + d.dq.w * h, s.q.x + d.dq.x * h, s.q.y + d.dq.y * h, s.q.z + d.dq.z * h});
    r.w = s.w + d.dw * h;
    return r;
}
static void rk4(double h) {
    St s0 = ac;
    g_onGround = false;
    Dv k1 = deriv(ac, ctl);
    Dv k2 = deriv(addS(ac, k1, h * 0.5), ctl);
    Dv k3 = deriv(addS(ac, k2, h * 0.5), ctl);
    Dv k4 = deriv(addS(ac, k3, h), ctl);
    double hs = h / 6.0;
    ac.p = ac.p + (k1.dp + k2.dp * 2.0 + k3.dp * 2.0 + k4.dp) * hs;
    ac.v = ac.v + (k1.dv + k2.dv * 2.0 + k3.dv * 2.0 + k4.dv) * hs;
    ac.w = ac.w + (k1.dw + k2.dw * 2.0 + k3.dw * 2.0 + k4.dw) * hs;
    ac.q.w += (k1.dq.w + 2 * k2.dq.w + 2 * k3.dq.w + k4.dq.w) * hs;
    ac.q.x += (k1.dq.x + 2 * k2.dq.x + 2 * k3.dq.x + k4.dq.x) * hs;
    ac.q.y += (k1.dq.y + 2 * k2.dq.y + 2 * k3.dq.y + k4.dq.y) * hs;
    ac.q.z += (k1.dq.z + 2 * k2.dq.z + 2 * k3.dq.z + k4.dq.z) * hs;
    ac.q = qnorm(ac.q);
    // remember the sink rate at the moment of first wheel contact (for the landing report)
    static bool wasOn = false;
    if (g_onGround && !wasOn) g_touchSink = -s0.v.y;
    wasOn = g_onGround;
    // g-load (specific force along body up axis) from the velocity change, fuel burn
    V3 acc = (ac.v - s0.v) * (1.0 / h);
    V3 sf = acc + V3{0, 9.81, 0};
    double nz = dot(sf, qrot(ac.q, V3{0, 1, 0})) / 9.81;
    g_nz += (nz - g_nz) * 0.05;
    double alt = fmax(ac.p.y - BASE_Y, 0.0), rho = isaRho(alt);
    double burn;
    if (AT->fighter) burn = AT->ffIdle + 1.75 * ctl.thr + 6.6 * ctl.ab;
    else {
        double rr = rho / 1.225, M_ = len(ac.v) / soundSpeed(alt);
        double lapse = pow(rr, 0.72) * clampd(1.0 - 0.55 * M_ + 0.08 * M_ * M_, 0.25, 1.0);
        double lvl = AT->thrIdle + (1.0 - AT->thrIdle) * ctl.thr;
        burn = AT->ffIdle * AT->nEng * 0.5 + AT->tsfc * lvl * AT->T0 * AT->nEng * lapse * (0.55 + 0.45 * M_);
    }
    g_fuel = fmax(0.0, g_fuel - burn * h);
}
static bool checkCrash() {
    const AcType& T = *AT;
    double speed = len(ac.v);
    if (ac.p.y - terrainH(ac.p.x, ac.p.z) > 70.0 + T.b) return false;
    for (int i = 0; i < T.nGear + T.nSkid; i++) {          // touching a lake = ditching = crash
        V3 pw = ac.p + qrot(ac.q, i < T.nGear ? T.gear[i] : T.skid[i - T.nGear]);
        if (terrainRaw(pw.x, pw.z) < -0.2 && pw.y < 0.05) return true;
    }
    if (ctl.gear > 0.85) {                              // gear bottomed far past its stroke = structural failure
        for (int i = 0; i < T.nGear; i++) {
            V3 pw = ac.p + qrot(ac.q, T.gear[i]);
            if (terrainH(pw.x, pw.z) - pw.y > T.gStroke * 1.7) return true;
        }
    }
    if (speed > 15.0) {                                 // body contact: a belly landing / scrape is survivable unless it is a hard, steep impact
        for (int i = 0; i < T.nSkid; i++) {
            V3 pw = ac.p + qrot(ac.q, T.skid[i]);
            if (terrainH(pw.x, pw.z) - pw.y > 0.12 && (ac.v.y < -6.0 || terrainH(pw.x, pw.z) - pw.y > 0.9)) return true;
        }
    }
    return false;
}
static double g_startX = 0;
static void resetSim() {
    const AcType& T = *AT;
    double gy = -T.gear[1].y;
    ac.p = V3{g_startX, BASE_Y + gy - T.gStatic, 0}; ac.v = V3{0, 0, 0}; ac.q = Q{1, 0, 0, 0}; ac.w = V3{0, 0, 0};
    ctl = Ctl(); ctl.gear = 1; g_gearPos = 1; g_fuel = T.fuel0; g_nz = 1; crashed = false;
}
static void resetAir() {
    const AcType& T = *AT;
    double a = T.fighter ? 0.07 : 0.045;
    double alt = T.fighter ? 1800 : 3000;
    ac.p = V3{T.fighter ? 300.0 : 600.0, BASE_Y + alt, 0}; ac.v = V3{T.vCruise * (T.fighter ? 0.76 : 0.66), 0, 0};
    ac.q = Q{cos(a * 0.5), 0, 0, sin(a * 0.5)}; ac.w = V3{0, 0, 0};
    ctl = Ctl(); ctl.gear = 0; ctl.thr = T.fighter ? 0.8 : 0.30; g_gearPos = 0; g_fuel = T.fuel0; g_nz = 1; crashed = false;
}
static void airData(double& V, double& alpha, double& beta) {
    V3 vb = qrot(qconj(ac.q), ac.v);
    V = len(vb);
    alpha = atan2(-vb.y, vb.x);
    beta = asin(clampd(vb.z / fmax(V, 0.5), -1, 1));
    g_mach = V / soundSpeed(fmax(ac.p.y - BASE_Y, 0.0));
    g_alphaDeg = V > 3.0 ? alpha * 180.0 / PI : 0.0;
}

// ---------------- fly-by-wire (ASSIST) + autopilot ----------------
// The control law is "dynamic inversion": the stick asks for a pitch / roll rate, and the surface deflection needed for that is
// computed from the aircraft's actual control power at the current dynamic pressure.  That keeps the response the same from
// take-off speed to cruise and stops the high-gain oscillations a fixed gain gives at low speed.
// stick (-1..1): sEl>0 = pull (nose up), sAil>0 = roll right, sRud>0 = nose right
static double g_pitchHold = 0;
static bool g_gMode = false;                 // true = flight-path hold (airborne), false = pitch hold (ground / rotation)
static double g_trimI = 0;                   // elevator trim integrator (removes steady flight-path error as speed changes)
static bool g_ap = false;                    // autopilot: wings-level / heading hold, altitude hold, auto-throttle speed hold
static double g_apAlt = 0, g_apHdg = 0, g_apSpd = 0; static bool g_apHdgOK = false;
static double wrapPi(double a) { while (a > PI) a -= 2 * PI; while (a < -PI) a += 2 * PI; return a; }
static void flyByWire(double sEl, double sAil, double sRud, bool assist, double dt, double& oEl, double& oAil, double& oRud) {
    const AcType& T = *AT;
    double V, alpha, beta; airData(V, alpha, beta);
    V3 fwd = qrot(ac.q, V3{1, 0, 0}), upv = qrot(ac.q, V3{0, 1, 0}), rgt = qrot(ac.q, V3{0, 0, 1});
    double pitch = asin(clampd(fwd.y, -1, 1)), bank = atan2(-rgt.y, upv.y), hdg = atan2(fwd.z, fwd.x);
    double gam = asin(clampd(ac.v.y / fmax(V, 1.0), -1, 1));
    double aglv = ac.p.y - terrainH(ac.p.x, ac.p.z) - 2.0;
    if (!assist) { oEl = sEl; oAil = sAil; oRud = sRud; g_pitchHold = pitch; g_gMode = false; g_trimI = 0; g_ap = false; return; }
    bool wantG = V > T.vG && aglv > 4.0;
    if (wantG && !g_gMode) g_pitchHold = gam;                              // capture current flight path on entering the air
    g_gMode = wantG;
    if (!wantG) g_ap = false;
    double alt = ac.p.y - BASE_Y;
    double rho = isaRho(fmax(alt, 0.0));
    double Vc = fmax(V, T.vCtl);
    double qc = 0.5 * rho * (Vc * Vc + T.washV * T.washV * ctl.thr);
    double effP = fmax(qc * T.S * T.c * T.elevEff / T.Izz, 0.3);           // rad/s^2 of pitch acceleration per unit elevator
    double effR = fmax(qc * T.S * T.b * T.ailEff / T.Ixx, 0.1);
    double effY = fmax(qc * T.S * T.b * T.rudEff / T.Iyy, 0.05);
    // ---- pitch
    double qr = ac.w.z, qCmd;
    double Vq = fmax(V, 40.0);
    double qUp = fmin(T.qMax, 9.81 * (T.nzMax - 1.0) / Vq), qDn = fmin(T.qMax * 0.6, 9.81 * (1.0 - T.nzMin) / Vq * 0.6);
    bool stickEl = fabs(sEl) > 0.03;
    if (stickEl) {
        qCmd = sEl > 0 ? sEl * qUp : sEl * qDn;
        g_pitchHold = g_gMode ? gam : pitch;
        g_trimI *= (1.0 - 2.0 * dt);
        g_apAlt = alt;
    } else {
        if (g_ap && g_gMode) {                                              // altitude hold: fly the vertical speed that closes the error
            double vsC = clampd(0.10 * (g_apAlt - alt), -8.0, 8.0);
            g_pitchHold = asin(clampd(vsC / Vq, -0.15, 0.15));
        }
        if (g_gMode && g_gearPos > 0.5 && aglv < (T.fighter ? 16.0 : 22.0) && V < T.vApp * 1.6) {          // landing assist: round out to a gentle sink rate
            double sinkT = 0.55 + 0.22 * fmax(aglv, 0.0);
            g_pitchHold = fmax(g_pitchHold, -asin(clampd(sinkT / Vq, 0, 0.3)));
        }
        if (!g_gMode) {
            if (g_onGround) g_pitchHold = pitch;
            else g_pitchHold = clampd(g_pitchHold, 0.05, 0.2);                                       // just above the runway: hold a slight nose-up attitude
        }
        double err = clampd(g_pitchHold - (g_gMode ? gam : pitch), -0.35, 0.35);
        if (g_gMode) g_trimI = clampd(g_trimI + 0.6 * err * dt, -0.35, 0.35);
        qCmd = (g_gMode ? 1.3 : 1.5) * err;
        if (fabs(bank) < 1.3) qCmd += (9.81 / Vq) * tan(bank) * sin(bank);   // keep the nose up in a banked turn
    }
    double el = T.Kq * (qCmd - qr) / effP + g_trimI;
    double lim = 1.0;
    lim = fmin(lim, clampd((T.nzMax - g_nz) / 1.0, 0, 1));
    lim = fmin(lim, clampd((T.aLim - alpha) / 0.07, 0, 1));
    if (el > 0) el *= lim; else el *= clampd((g_nz - T.nzMin) / 1.0, 0, 1);
    if (alpha > T.aLim + 0.04) el -= (alpha - T.aLim - 0.04) * 6.0;        // stall protection push
    oEl = clampd(el, -1, 1);
    // ---- roll: stick commands roll rate; centred = wings level below the hold angle, bank hold above it
    double pr = ac.w.x;
    double pcmd = sAil * T.pMax;
    bool stickAil = fabs(sAil) > 0.04;
    if (stickAil) g_apHdgOK = false;
    if (!stickAil) {
        if (g_ap && g_gMode) {                                              // heading hold: capture once the wings are level
            if (!g_apHdgOK && fabs(bank) < 0.06 && fabs(pr) < 0.03) { g_apHdg = hdg; g_apHdgOK = true; }
            if (g_apHdgOK) {
                double bc = clampd(1.5 * wrapPi(g_apHdg - hdg), -0.44, 0.44);
                pcmd = clampd(1.2 * (bc - bank), -T.pMax * 0.6, T.pMax * 0.6);
            } else pcmd = clampd(-1.3 * bank, -T.pMax * 0.5, T.pMax * 0.5);
        } else if (fabs(bank) < T.bankLvl) pcmd = clampd(-1.3 * bank, -T.pMax * 0.45, T.pMax * 0.45);   // below the hold angle the jet levels itself, above it holds the bank
        else pcmd = 0;
    } else if (!T.fighter && ((sAil > 0 && bank > T.bankMax) || (sAil < 0 && bank < -T.bankMax))) pcmd = 0;   // airliner bank-angle protection
    double ail = T.Kp * (pcmd - pr) / effR;
    oAil = clampd(ail, -1, 1);
    // ---- yaw: auto-coordination + yaw damper
    double rud = sRud;
    if (V > 25) rud += (T.fighter ? 2.0 : 1.2) * ac.w.y / effY + (T.fighter ? 0.6 : 1.0) * beta;   // yaw damper + coordination
    oRud = clampd(rud, -1, 1);
}


// ============================ MESH BUILDING ==========================
struct MV { V3 p, n; float r, g, b, sp; };
struct Mesh { std::vector<MV> v; std::vector<int> idx; };
static Mesh mBody, mGlass, mStabL, mStabR, mRudL, mRudR, mSpbk, mNoseGear, mMainL, mMainR, mCockpit, mStick, mThrottle,
            mGearHandle, mPilot, mWorld, mHudGlass;

static void setCol(Mesh& M, int base, int n, float r, float g, float b, float sp) {
    for (int i = base; i < base + n && i < (int)M.v.size(); i++) { M.v[i].r = r; M.v[i].g = g; M.v[i].b = b; M.v[i].sp = sp; }
}
// grid of rings (nJ stations x nK points).  closed = ring wraps around.  Normals from the surface, flipped to point away from ctr[j].
static int addGridX(Mesh& M, const std::vector<V3>& pos, const std::vector<V3>& ctr, int nJ, int nK, bool closed) {
    int base = (int)M.v.size();
    for (int j = 0; j < nJ; j++)
        for (int k = 0; k < nK; k++) {
            V3 P = pos[j * nK + k];
            int k0 = closed ? (k + nK - 1) % nK : (k > 0 ? k - 1 : 0), k1 = closed ? (k + 1) % nK : (k < nK - 1 ? k + 1 : nK - 1);
            V3 dk = pos[j * nK + k1] - pos[j * nK + k0];
            int j0 = j > 0 ? j - 1 : 0, j1 = j < nJ - 1 ? j + 1 : nJ - 1;
            V3 dj = pos[j1 * nK + k] - pos[j0 * nK + k];
            V3 n = cross(dk, dj);
            double l = len(n);
            V3 out = P - ctr[j];
            if (l < 1e-9) { double lo = len(out); n = lo > 1e-9 ? out * (1 / lo) : V3{1, 0, 0}; }
            else { n = n * (1.0 / l); if (dot(n, out) < 0) n = -n; }
            MV m; m.p = P; m.n = n; m.r = m.g = m.b = 0.8f; m.sp = 0.2f;
            M.v.push_back(m);
        }
    int nk = closed ? nK : nK - 1;
    for (int j = 0; j < nJ - 1; j++)
        for (int k = 0; k < nk; k++) {
            int k1 = (k + 1) % nK;
            int a = base + j * nK + k, b = base + j * nK + k1, c = base + (j + 1) * nK + k, d = base + (j + 1) * nK + k1;
            M.idx.push_back(a); M.idx.push_back(b); M.idx.push_back(c);
            M.idx.push_back(b); M.idx.push_back(d); M.idx.push_back(c);
        }
    return base;
}
static int addGrid(Mesh& M, const std::vector<V3>& pos, const std::vector<V3>& ctr, int nJ, int nK) { return addGridX(M, pos, ctr, nJ, nK, true); }

// super-elliptic section loft along x
struct Sec { double x, hw, hh, yc, zc, n; };
static int loftSec(Mesh& M, const std::vector<Sec>& S, int nK, double a0 = 0, double a1 = 2 * PI, bool closed = true) {
    int nJ = (int)S.size();
    std::vector<V3> pos(nJ * nK), ctr(nJ);
    for (int j = 0; j < nJ; j++) {
        const Sec& s = S[j];
        ctr[j] = V3{s.x, s.yc, s.zc};
        double e = 2.0 / s.n;
        for (int k = 0; k < nK; k++) {
            double th = closed ? a0 + (a1 - a0) * k / nK : a0 + (a1 - a0) * k / (nK - 1);
            double c = cos(th), sn = sin(th);
            double px = (c < 0 ? -1 : 1) * pow(fabs(c), e), py = (sn < 0 ? -1 : 1) * pow(fabs(sn), e);
            pos[j * nK + k] = V3{s.x, s.yc + s.hh * py, s.zc + s.hw * px};
        }
    }
    return addGridX(M, pos, ctr, nJ, nK, closed);
}
static void afK(int k, int nAf, double& xc, int& sg) {
    if (k <= nAf) { double u = (double)(nAf - k) / nAf; xc = 0.5 * (1 - cos(PI * u)); sg = -1; }
    else { double u = (double)(k - nAf) / nAf; xc = 0.5 * (1 - cos(PI * u)); sg = +1; }
}
static double afThick(double x) {
    return 5.0 * (0.2969 * sqrt(x) - 0.1260 * x - 0.3516 * x * x + 0.2843 * x * x * x - 0.1015 * x * x * x * x);
}
// airfoil-section loft: root LE point P0, span direction D, length L, chord/thickness taper
static int loft(Mesh& M, V3 P0, V3 D, double L, double c0, double c1, double sweep,
                double t0, double t1, V3 ta, int nSpan, int nAf, double camber = 0.03, bool roundTip = true) {
    int ring = 2 * nAf, nJ = nSpan + 1;
    std::vector<V3> pos(nJ * ring), ctr(nJ);
    for (int j = 0; j < nJ; j++) {
        double s = (double)j / nSpan;
        double tipS = 1.0;
        if (roundTip && s > 0.90) { double u = (s - 0.90) / 0.10; tipS = sqrt(fmax(0.0, 1 - u * u)); }
        double ch = lerp(c0, c1, s) * (0.30 + 0.70 * tipS);
        double th = lerp(t0, t1, s) * (0.25 + 0.75 * tipS);
        V3 LE = P0 + D * (L * s) + V3{sweep * s, 0, 0};
        ctr[j] = LE + V3{-0.4 * ch, 0, 0};
        for (int k = 0; k < ring; k++) {
            double xc; int sg; afK(k, nAf, xc, sg);
            double y = sg * th * afThick(xc) + camber * 4 * xc * (1 - xc);
            pos[j * ring + k] = LE + V3{-xc * ch, 0, 0} + ta * (y * ch);
        }
    }
    return addGrid(M, pos, ctr, nJ, ring);
}
static void addFan(Mesh& M, V3 c, V3 nrm, V3 u, V3 v, double rad, int seg, float r, float g, float b, float sp) {
    int base = (int)M.v.size();
    MV m; m.n = nrm; m.r = r; m.g = g; m.b = b; m.sp = sp;
    m.p = c; M.v.push_back(m);
    for (int k = 0; k < seg; k++) {
        double th = 2 * PI * k / seg;
        m.p = c + (u * cos(th) + v * sin(th)) * rad; M.v.push_back(m);
    }
    for (int k = 0; k < seg; k++) {
        M.idx.push_back(base); M.idx.push_back(base + 1 + k); M.idx.push_back(base + 1 + (k + 1) % seg);
    }
}
// tapered cylinder / cone from A to B
static void addTaper(Mesh& M, V3 A, V3 B, double r0, double r1, int seg, float cr, float cg, float cb, float sp, bool caps) {
    V3 ax = norm(B - A);
    V3 u = norm(cross(ax, fabs(ax.y) < 0.9 ? V3{0, 1, 0} : V3{1, 0, 0}));
    V3 v = cross(ax, u);
    std::vector<V3> pos(2 * seg), ctr(2);
    ctr[0] = A; ctr[1] = B;
    for (int j = 0; j < 2; j++)
        for (int k = 0; k < seg; k++) {
            double th = 2 * PI * k / seg;
            pos[j * seg + k] = (j ? B : A) + (u * cos(th) + v * sin(th)) * (j ? r1 : r0);
        }
    int base = addGrid(M, pos, ctr, 2, seg);
    setCol(M, base, 2 * seg, cr, cg, cb, sp);
    if (caps) {
        if (r0 > 1e-4) addFan(M, A, -ax, u, v, r0, seg, cr, cg, cb, sp);
        if (r1 > 1e-4) addFan(M, B, ax, u, v, r1, seg, cr, cg, cb, sp);
    }
}
static void addCyl(Mesh& M, V3 A, V3 B, double rad, int seg, float cr, float cg, float cb, bool caps) { addTaper(M, A, B, rad, rad, seg, cr, cg, cb, 0.15f, caps); }
static void addQuadFace(Mesh& M, V3 a, V3 b, V3 c, V3 d, V3 n, float r, float g, float bl, float sp) {
    int base = (int)M.v.size();
    V3 P[4] = {a, b, c, d};
    for (int i = 0; i < 4; i++) { MV m; m.p = P[i]; m.n = n; m.r = r; m.g = g; m.b = bl; m.sp = sp; M.v.push_back(m); }
    M.idx.push_back(base); M.idx.push_back(base + 1); M.idx.push_back(base + 2);
    M.idx.push_back(base); M.idx.push_back(base + 2); M.idx.push_back(base + 3);
}
// axis-aligned box centred c with half-sizes h
static void addBox(Mesh& M, V3 c, V3 h, float r, float g, float b, float sp) {
    double x0 = c.x - h.x, x1 = c.x + h.x, y0 = c.y - h.y, y1 = c.y + h.y, z0 = c.z - h.z, z1 = c.z + h.z;
    addQuadFace(M, V3{x0, y0, z1}, V3{x1, y0, z1}, V3{x1, y1, z1}, V3{x0, y1, z1}, V3{0, 0, 1}, r, g, b, sp);
    addQuadFace(M, V3{x1, y0, z0}, V3{x0, y0, z0}, V3{x0, y1, z0}, V3{x1, y1, z0}, V3{0, 0, -1}, r, g, b, sp);
    addQuadFace(M, V3{x1, y0, z1}, V3{x1, y0, z0}, V3{x1, y1, z0}, V3{x1, y1, z1}, V3{1, 0, 0}, r, g, b, sp);
    addQuadFace(M, V3{x0, y0, z0}, V3{x0, y0, z1}, V3{x0, y1, z1}, V3{x0, y1, z0}, V3{-1, 0, 0}, r, g, b, sp);
    addQuadFace(M, V3{x0, y1, z1}, V3{x1, y1, z1}, V3{x1, y1, z0}, V3{x0, y1, z0}, V3{0, 1, 0}, r, g, b, sp);
    addQuadFace(M, V3{x0, y0, z0}, V3{x1, y0, z0}, V3{x1, y0, z1}, V3{x0, y0, z1}, V3{0, -1, 0}, r, g, b, sp);
}
static void addSphere(Mesh& M, V3 c, double rx, double ry, double rz, int seg, int rings, float r, float g, float b, float sp) {
    std::vector<V3> pos((rings + 1) * seg), ctr(rings + 1);
    for (int j = 0; j <= rings; j++) {
        double ph = PI * j / rings; ctr[j] = c + V3{0, 0, 0};
        for (int k = 0; k < seg; k++) {
            double th = 2 * PI * k / seg;
            pos[j * seg + k] = c + V3{rx * cos(ph), ry * sin(ph) * cos(th), rz * sin(ph) * sin(th)};
        }
    }
    int base = addGrid(M, pos, ctr, rings + 1, seg);
    setCol(M, base, (rings + 1) * seg, r, g, b, sp);
}
static void paintRange(Mesh& M, int base, int n, float r, float g, float b, float sp) { setCol(M, base, n, r, g, b, sp); }

// ---- colours (sRGB-ish; shader linearises).  PAINT is flagged in the shader for camouflage + panel lines.
static const float PR = 0.500f, PG = 0.540f, PB = 0.585f;
static const float DARKR = 0.045f, DARKG = 0.045f, DARKB = 0.05f;

// ====================== F-15 EXTERIOR ======================
// body axes: +x nose, +y up, +z right.  length 19.4 m, span 13.05 m.
static void buildF15() {
    Mesh& M = mBody;
    int b0;
    // ---- fuselage (nose -> rear), super-elliptic sections
    std::vector<Sec> fs = {
        {9.30, 0.010, 0.010, -0.02, 0, 2.0}, {9.15, 0.075, 0.075, -0.03, 0, 2.0}, {8.80, 0.180, 0.175, -0.04, 0, 2.0},
        {8.30, 0.310, 0.300, -0.05, 0, 2.0}, {7.70, 0.430, 0.420, -0.05, 0, 2.0}, {7.00, 0.530, 0.520, -0.05, 0, 2.0},
        {6.40, 0.600, 0.600, -0.03, 0, 2.1}, {5.80, 0.660, 0.690, 0.00, 0, 2.2}, {5.20, 0.730, 0.780, 0.00, 0, 2.3},
        {4.40, 0.800, 0.860, 0.00, 0, 2.4}, {3.50, 0.880, 0.910, 0.00, 0, 2.5}, {2.50, 0.980, 0.950, 0.00, 0, 2.6},
        {1.40, 1.150, 0.950, 0.00, 0, 2.7}, {0.30, 1.350, 0.930, 0.00, 0, 2.8}, {-1.0, 1.560, 0.900, -0.02, 0, 2.9},
        {-2.6, 1.700, 0.850, -0.04, 0, 3.0}, {-4.5, 1.730, 0.780, -0.06, 0, 3.0}, {-6.4, 1.670, 0.700, -0.08, 0, 3.0},
        {-8.0, 1.500, 0.580, -0.10, 0, 3.0}, {-8.8, 1.280, 0.500, -0.10, 0, 3.0}};
    b0 = loftSec(M, fs, 80);
    int nF = (int)fs.size() * 80;
    setCol(M, b0, nF, PR, PG, PB, 0.30f);
    for (size_t j = 0; j < fs.size(); j++)
        for (int k = 0; k < 80; k++) {
            MV& m = M.v[b0 + j * 80 + k];
            if (fs[j].x > 7.0) { m.r = 0.20f; m.g = 0.21f; m.b = 0.22f; m.sp = 0.55f; }            // radome (dark gray)
            if (fs[j].x < -8.5) { m.r = 0.12f; m.g = 0.11f; m.b = 0.10f; m.sp = 0.3f; }
        }
    addFan(M, V3{-8.9, -0.10, 0}, V3{-1, 0, 0}, V3{0, 0, 1}, V3{0, 1, 0}, 0.5, 20, 0.10f, 0.10f, 0.11f, 0.2f);
    // ---- intakes (rectangular scoops) with dark mouths and lips
    for (int sd = -1; sd <= 1; sd += 2) {
        std::vector<Sec> in = {{3.85, 0.50, 0.60, -0.46, sd * 1.52, 4.5}, {3.30, 0.54, 0.62, -0.46, sd * 1.52, 4.2},
                               {2.00, 0.58, 0.64, -0.46, sd * 1.55, 3.6}, {0.30, 0.62, 0.66, -0.44, sd * 1.52, 3.2},
                               {-1.2, 0.66, 0.66, -0.42, sd * 1.40, 3.0}, {-2.4, 0.60, 0.60, -0.40, sd * 1.30, 3.0}};
        int ib = loftSec(M, in, 36);
        setCol(M, ib, (int)in.size() * 36, PR, PG, PB, 0.30f);
        for (int k = 0; k < 36; k++) { MV& m = M.v[ib + k]; m.r = 0.55f; m.g = 0.56f; m.b = 0.58f; m.sp = 0.7f; }   // bright lip
        addBox(M, V3{3.78, -0.46, sd * 1.52}, V3{0.06, 0.52, 0.42}, 0.012f, 0.012f, 0.014f, 0.0f);                 // dark throat
        addBox(M, V3{3.40, -0.12, sd * 1.52}, V3{0.45, 0.02, 0.46}, 0.15f, 0.16f, 0.17f, 0.4f);                    // ramp plate
        addBox(M, V3{3.55, -0.46, sd * 0.90}, V3{0.50, 0.55, 0.012}, PR, PG, PB, 0.25f);                          // splitter
    }
    // ---- engine nozzles (twin) + tail details
    for (int sd = -1; sd <= 1; sd += 2) {
        addTaper(M, V3{-8.0, -0.12, sd * 0.95}, V3{-9.2, -0.12, sd * 0.95}, 0.80, 0.74, 28, 0.30f, 0.30f, 0.32f, 0.6f, false);
        addTaper(M, V3{-9.2, -0.12, sd * 0.95}, V3{-10.15, -0.12, sd * 0.95}, 0.74, 0.62, 28, 0.20f, 0.17f, 0.15f, 0.5f, false);
        addFan(M, V3{-10.14, -0.12, sd * 0.95}, V3{-1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}, 0.58, 24, 0.03f, 0.03f, 0.035f, 0.1f);
        for (int p = 0; p < 16; p++) {                                                                               // nozzle petals
            double th = 2 * PI * p / 16;
            addBox(M, V3{-9.7, -0.12 + 0.70 * cos(th), sd * 0.95 + 0.70 * sin(th)}, V3{0.45, 0.02, 0.02}, 0.40f, 0.38f, 0.36f, 0.4f);
        }
    }
    addTaper(M, V3{-8.5, -0.22, 0}, V3{-9.9, -0.22, 0}, 0.30, 0.20, 14, PR, PG, PB, 0.3f, true);                  // tail sting
    addCyl(M, V3{-8.6, -0.65, 0}, V3{-10.3, -0.95, 0}, 0.03, 8, 0.15f, 0.15f, 0.16f, true);                       // arrester hook
    // ---- wings (mid/high mounted, 45 deg LE sweep, slight anhedral)
    for (int sd = -1; sd <= 1; sd += 2) {
        V3 D = norm(V3{0, -0.018, (double)sd});
        int nSp = WING_SPAN, nAf = WING_AF;
        int wb = loft(M, V3{1.75, 0.28, sd * 0.95}, D, 5.65 / fabs(D.z), 5.9, 1.75, -5.4, 0.075, 0.048, V3{0, 1, 0}, nSp, nAf, 0.02);
        int wn = (nSp + 1) * 2 * nAf;
        setCol(M, wb, wn, PR, PG, PB, 0.30f);
        for (int j = 0; j <= nSp; j++)
            for (int k = 0; k < 2 * nAf; k++) {
                MV& m = M.v[wb + j * 2 * nAf + k];
                double xc; int sg; afK(k, nAf, xc, sg);
                if (xc > 0.78 && j > 2) { m.r = 0.45f; m.g = 0.48f; m.b = 0.52f; }                                    // flap/aileron tone
                if (xc < 0.04) { m.r = 0.58f; m.g = 0.58f; m.b = 0.60f; m.sp = 0.5f; }                                 // LE
            }
        // pylon + AIM-9 under each wing
        addBox(M, V3{-0.3, -0.12, sd * 2.7}, V3{0.45, 0.12, 0.025}, 0.35f, 0.36f, 0.38f, 0.3f);
        addTaper(M, V3{1.4, -0.34, sd * 2.7}, V3{-1.5, -0.34, sd * 2.7}, 0.065, 0.065, 12, 0.80f, 0.80f, 0.82f, 0.5f, true);
        addTaper(M, V3{1.5, -0.34, sd * 2.7}, V3{1.9, -0.34, sd * 2.7}, 0.0, 0.065, 12, 0.10f, 0.10f, 0.11f, 0.4f, false);
        for (int f = 0; f < 4; f++) { double a = f * PI / 2 + PI / 4; addBox(M, V3{-1.3, -0.34 + 0.12 * cos(a), sd * 2.7 + 0.12 * sin(a)}, V3{0.16, 0.002 + 0.06 * fabs(sin(a)), 0.002 + 0.06 * fabs(cos(a))}, 0.30f, 0.30f, 0.32f, 0.3f); }
        addTaper(M, V3{1.1, 0.0, sd * 1.05}, V3{1.7, 0.0, sd * 1.05}, 0.03, 0.03, 8, 0.05f, 0.05f, 0.05f, 0.2f, true);   // gun port
    }
    // ---- twin vertical fins (canted 2 deg), pods on tips
    for (int sd = -1; sd <= 1; sd += 2) {
        V3 D = norm(V3{0, 1, sd * 0.035});
        double c0 = 4.6, c1 = 1.9, sw = -2.3, Lf = 3.35 / D.y;
        double fr = 0.72;                                                         // main fin chord fraction (rudder behind)
        int fb = loft(M, V3{-3.6, 0.35, sd * 1.92}, D, Lf, c0 * fr, c1 * fr, sw, 0.075, 0.05, V3{0, 0, (double)sd}, 18, 12, 0.0);
        setCol(M, fb, 19 * 24, PR, PG, PB, 0.30f);
        addTaper(M, V3{-4.8, 3.72, sd * 2.0}, V3{-6.8, 3.72, sd * 2.0}, 0.08, 0.07, 12, 0.32f, 0.33f, 0.35f, 0.5f, true);  // tip pod
        addBox(M, V3{-3.7, 0.50, sd * 1.80}, V3{0.8, 0.2, 0.01}, PR, PG, PB, 0.3f);                                           // root fairing
    }
    // ---- missiles: 4 x AIM-120 at the fuselage corners
    for (int sd = -1; sd <= 1; sd += 2)
        for (int r = 0; r < 2; r++) {
            double z = sd * (0.52 + 0.60 * r), y = -1.02 - 0.0 * r;
            if (r == 1) y = -0.98;
            addTaper(M, V3{1.9, y, z}, V3{-1.8, y, z}, 0.085, 0.085, 12, 0.82f, 0.83f, 0.85f, 0.5f, true);
            addTaper(M, V3{1.9, y, z}, V3{2.5, y, z}, 0.085, 0.0, 12, 0.10f, 0.10f, 0.12f, 0.4f, false);
            for (int f = 0; f < 4; f++) { double a = f * PI / 2 + PI / 4; addBox(M, V3{-1.55, y + 0.1 * cos(a), z + 0.1 * sin(a)}, V3{0.2, 0.002 + 0.055 * fabs(sin(a)), 0.002 + 0.055 * fabs(cos(a))}, 0.25f, 0.25f, 0.27f, 0.3f); }
        }
    // ---- spine / avionics details, antennas, pitot, canopy sill
    addTaper(M, V3{9.25, -0.02, 0}, V3{10.55, -0.02, 0}, 0.018, 0.004, 8, 0.50f, 0.50f, 0.52f, 0.6f, true);           // pitot boom
    addBox(M, V3{0.2, 0.95, 0}, V3{0.3, 0.03, 0.05}, 0.30f, 0.30f, 0.32f, 0.3f);                                      // antenna blade
    addBox(M, V3{-5.8, 0.72, 0}, V3{0.3, 0.04, 0.04}, 0.30f, 0.30f, 0.32f, 0.3f);
    addBox(M, V3{3.7, 0.84, 0}, V3{1.95, 0.02, 0.66}, 0.10f, 0.10f, 0.11f, 0.3f);                                      // canopy deck (dark seal)

    // navigation lights (emissive: sp = 2)
    addBox(M, V3{-4.7, 0.17, -6.46}, V3{0.07, 0.03, 0.05}, 1.0f, 0.05f, 0.05f, 2.0f);
    addBox(M, V3{-4.7, 0.17, 6.46}, V3{0.07, 0.03, 0.05}, 0.05f, 1.0f, 0.15f, 2.0f);
    addBox(M, V3{-10.1, 0.45, 0}, V3{0.06, 0.03, 0.03}, 1.0f, 1.0f, 0.95f, 2.0f);
    // ====== canopy glass (open shell) ======
    {
        std::vector<Sec> cs = {{5.62, 0.46, 0.015, 0.84, 0, 2.2}, {5.25, 0.52, 0.17, 0.84, 0, 2.3}, {4.75, 0.57, 0.38, 0.84, 0, 2.4},
                               {4.15, 0.60, 0.55, 0.84, 0, 2.4}, {3.50, 0.60, 0.60, 0.84, 0, 2.4}, {2.80, 0.58, 0.55, 0.84, 0, 2.4},
                               {2.15, 0.52, 0.42, 0.84, 0, 2.4}, {1.60, 0.42, 0.27, 0.84, 0, 2.4}, {1.15, 0.30, 0.10, 0.84, 0, 2.4}};
        int gb = loftSec(mGlass, cs, 28, 0, PI, false);
        setCol(mGlass, gb, (int)cs.size() * 28, 0.2f, 0.25f, 0.3f, 0.9f);
        // frame: arch bows + rails
        auto arch = [&](double x, double hw, double hh, double yc) {
            const int N = 22; V3 prev{};
            for (int i = 0; i <= N; i++) {
                double th = PI * i / N; V3 p{x, yc + hh * sin(th), hw * cos(th)};
                if (i) addCyl(M, prev, p, 0.024, 6, 0.13f, 0.13f, 0.14f, false);
                prev = p;
            }
        };
        arch(5.55, 0.465, 0.03, 0.84); arch(4.80, 0.565, 0.36, 0.84); arch(3.05, 0.59, 0.585, 0.84); arch(1.75, 0.46, 0.34, 0.84);
        for (int sd = -1; sd <= 1; sd += 2) { addCyl(M, V3{5.55, 0.855, sd * 0.465}, V3{1.2, 0.86, sd * 0.30}, 0.03, 8, 0.12f, 0.12f, 0.13f, false); }
        }
    // ====== pilot (visible from outside) ======
    {
        Mesh& P = mPilot;
        addSphere(P, V3{4.22, 1.10, 0}, 0.135, 0.145, 0.125, 18, 12, 0.62f, 0.64f, 0.66f, 0.8f);                      // helmet
        addSphere(P, V3{4.30, 1.07, 0}, 0.05, 0.07, 0.11, 12, 8, 0.03f, 0.03f, 0.035f, 0.95f);                         // visor
        addBox(P, V3{3.95, 0.66, 0}, V3{0.17, 0.28, 0.27}, 0.25f, 0.30f, 0.22f, 0.1f);                                 // torso (flight suit)
        addBox(P, V3{4.15, 0.62, -0.27}, V3{0.20, 0.06, 0.06}, 0.25f, 0.30f, 0.22f, 0.1f);                             // arms
        addBox(P, V3{4.15, 0.62, 0.27}, V3{0.20, 0.06, 0.06}, 0.25f, 0.30f, 0.22f, 0.1f);
        addBox(P, V3{3.65, 0.95, 0}, V3{0.10, 0.62, 0.22}, 0.08f, 0.08f, 0.09f, 0.1f);                                 // ejection seat
    }
    // ====== animated surfaces ======
    for (int sd = -1; sd <= 1; sd += 2) {
        Mesh& S = sd < 0 ? mStabL : mStabR;
        V3 D = norm(V3{0, 0.0, (double)sd});
        int sb = loft(S, V3{-5.4, -0.15, sd * 1.72}, D, 2.75, 3.0, 1.2, -2.4, 0.06, 0.04, V3{0, 1, 0}, 14, 14, 0.0);
        setCol(S, sb, 15 * 28, PR, PG, PB, 0.30f);
        for (int j = 0; j < 15; j++) for (int k = 0; k < 28; k++) { MV& m = S.v[sb + j * 28 + k]; double xc; int sg; afK(k, 14, xc, sg); if (xc < 0.04) { m.r = 0.58f; m.g = 0.58f; m.b = 0.60f; } }
        // rudder
        Mesh& R = sd < 0 ? mRudL : mRudR;
        double c0 = 4.6, c1 = 1.9, sw = -2.3, fr = 0.72;
        V3 Dv = norm(V3{0, 1, sd * 0.035});
        int rb = loft(R, V3{-3.6 - fr * c0, 0.35, sd * 1.92}, Dv, 3.35 / Dv.y, (1 - fr) * c0, (1 - fr) * c1, sw - fr * (c1 - c0), 0.075, 0.05, V3{0, 0, (double)sd}, 14, 8, 0.0);
        setCol(R, rb, 15 * 16, PR, PG, PB, 0.30f);
    }
    // speed brake
    addBox(mSpbk, V3{-2.25, 0.82, 0}, V3{1.05, 0.02, 0.55}, 0.46f, 0.49f, 0.53f, 0.3f);
    addBox(mSpbk, V3{-2.25, 0.795, 0}, V3{1.0, 0.012, 0.5}, 0.08f, 0.08f, 0.09f, 0.2f);
    // landing gear
    {
        Mesh& N = mNoseGear;                                                                                            // hinge (4.1,-0.8,0)
        addCyl(N, V3{4.1, -0.8, 0}, V3{4.1, -1.75, 0}, 0.075, 12, 0.70f, 0.70f, 0.72f, true);
        addCyl(N, V3{4.1, -1.75, -0.16}, V3{4.1, -1.75, 0.16}, 0.03, 8, 0.55f, 0.55f, 0.57f, true);
        for (int sd = -1; sd <= 1; sd += 2) {
            addCyl(N, V3{4.1, -1.75, sd * 0.09}, V3{4.1, -1.75, sd * 0.26}, 0.30, 22, 0.04f, 0.04f, 0.045f, true);
            addFan(N, V3{4.1, -1.75, sd * 0.262}, V3{0, 0, (double)sd}, V3{1, 0, 0}, V3{0, 1, 0}, 0.17, 16, 0.55f, 0.55f, 0.58f, 0.6f);
        }
        addBox(N, V3{3.95, -1.25, 0}, V3{0.02, 0.35, 0.07}, 0.25f, 0.25f, 0.27f, 0.3f);                                 // torque link
        addCyl(N, V3{4.25, -1.0, 0}, V3{4.1, -1.7, 0}, 0.025, 8, 0.15f, 0.15f, 0.16f, false);
        addBox(M, V3{4.1, -0.925, 0}, V3{0.30, 0.010, 0.22}, PR, PG, PB, 0.3f);                                          // door (static)
        for (int sd = -1; sd <= 1; sd += 2) {
            Mesh& G = sd < 0 ? mMainL : mMainR;                                                                          // hinge (-1.3,-0.8,sd*1.4)
            double z0 = sd * 1.4;
            addCyl(G, V3{-1.3, -0.8, z0}, V3{-1.3, -1.60, z0}, 0.09, 12, 0.72f, 0.72f, 0.74f, true);
            addCyl(G, V3{-1.3, -1.6, z0 - 0.2}, V3{-1.3, -1.6, z0 + 0.2}, 0.05, 8, 0.55f, 0.55f, 0.57f, true);
            addCyl(G, V3{-1.3, -1.60, z0 - 0.17}, V3{-1.3, -1.60, z0 + 0.17}, 0.45, 28, 0.04f, 0.04f, 0.045f, true);
            addFan(G, V3{-1.3, -1.60, z0 + sd * 0.172}, V3{0, 0, (double)sd}, V3{1, 0, 0}, V3{0, 1, 0}, 0.27, 20, 0.55f, 0.55f, 0.58f, 0.6f);
            addFan(G, V3{-1.3, -1.60, z0 - sd * 0.172}, V3{0, 0, (double)-sd}, V3{1, 0, 0}, V3{0, 1, 0}, 0.27, 20, 0.55f, 0.55f, 0.58f, 0.6f);
            addCyl(G, V3{-1.1, -0.9, z0 - sd * 0.1}, V3{-1.3, -1.55, z0}, 0.03, 8, 0.15f, 0.15f, 0.16f, false);
            addBox(M, V3{-1.3, -0.935, z0 * 0.8}, V3{0.5, 0.010, 0.30}, PR, PG, PB, 0.3f);                                    // door (static)
        }
    }
}

// ====================== AIRLINERS (A320 / 737 / 747) ======================
// One parametric builder: lofted fuselage, swept tapered wings with winglets, nacelles with fan faces and pylons, tail surfaces
// with separate elevators and rudder, bogie landing gear.  The fuselage is its own mesh (mFuse) so the flight-deck view can omit it.
struct AirDef {
    int kind;
    double noseX, tailX, R, xn1, xt1, tailRise;                 // fuselage: nose-cone end, tail-cone start
    double hump, humpX0, humpX1;                                // 747 upper deck
    double wX, wY, wZ, wSemi, wC0, wC1, wSweep, wDih, wT0, wT1; // wing root LE, semi-span, chords, LE offset
    double hX, hY, hZ, hSemi, hC0, hC1, hSweep;                 // horizontal tail
    double vX, vY, vH, vC0, vC1, vSweep;                        // fin
    int nEng; double engZ[4], engX[4], engY[4], engL, engR;    // nacelles (x = inlet lip)
    float liv[3];                                                // tail / engine accent colour
    double winX0, winX1;                                         // passenger window run
    double nGearX, nGearTop, nGearAxle, nTire, mTire;
    int nMainLegs; V3 legTop[3], legAxle[3];                     // main legs on the right side (mirrored)
};
struct AirGeo {                                                  // hinge data for the animated parts
    V3 elevP[2], elevAx[2], rudP, rudAx, nose, mainL, mainR, bodyL, bodyR;
    double elevMax, rudMax; bool body;
};
static AirGeo g_ag;
static AirDef g_ad;
static Mesh mFuse;

static AirDef airDef(int kind) {
    AirDef d{};
    d.kind = kind;
    if (kind == 0) {          // A320
        d.noseX = 14.3; d.tailX = -23.3; d.R = 1.98; d.xn1 = 8.6; d.xt1 = -13.0; d.tailRise = 1.7; d.hump = 0;
        d.wX = 3.9; d.wY = -1.25; d.wZ = 1.7; d.wSemi = 17.9; d.wC0 = 7.2; d.wC1 = 1.55; d.wSweep = -8.8; d.wDih = 0.10; d.wT0 = 0.15; d.wT1 = 0.10;
        d.hX = -19.4; d.hY = 0.85; d.hZ = 0.8; d.hSemi = 6.2; d.hC0 = 3.6; d.hC1 = 1.2; d.hSweep = -4.2;
        d.vX = -14.6; d.vY = 1.25; d.vH = 6.0; d.vC0 = 6.2; d.vC1 = 2.4; d.vSweep = -6.4;
        d.nEng = 2; d.engZ[0] = -5.75; d.engZ[1] = 5.75; d.engX[0] = d.engX[1] = 3.7; d.engY[0] = d.engY[1] = -2.2; d.engL = 4.4; d.engR = 0.98;
        d.liv[0] = 0.08f; d.liv[1] = 0.22f; d.liv[2] = 0.50f;
        d.winX0 = 9.0; d.winX1 = -15.0;
        d.nGearX = 11.8; d.nGearTop = -1.7; d.nGearAxle = -3.25; d.nTire = 0.40; d.mTire = 0.62;
        d.nMainLegs = 1; d.legTop[0] = V3{-1.1, -1.25, 3.8}; d.legAxle[0] = V3{-1.1, -3.03, 3.8};
    } else if (kind == 1) {   // 737-800
        d.noseX = 13.8; d.tailX = -22.6; d.R = 1.88; d.xn1 = 8.2; d.xt1 = -12.5; d.tailRise = 1.6; d.hump = 0;
        d.wX = 3.5; d.wY = -1.2; d.wZ = 1.6; d.wSemi = 17.9; d.wC0 = 7.0; d.wC1 = 1.5; d.wSweep = -8.8; d.wDih = 0.10; d.wT0 = 0.15; d.wT1 = 0.10;
        d.hX = -18.9; d.hY = 0.80; d.hZ = 0.75; d.hSemi = 6.4; d.hC0 = 3.7; d.hC1 = 1.3; d.hSweep = -4.3;
        d.vX = -14.2; d.vY = 1.2; d.vH = 6.1; d.vC0 = 6.0; d.vC1 = 2.2; d.vSweep = -6.6;
        d.nEng = 2; d.engZ[0] = -5.7; d.engZ[1] = 5.7; d.engX[0] = d.engX[1] = 3.5; d.engY[0] = d.engY[1] = -2.05; d.engL = 4.2; d.engR = 0.90;
        d.liv[0] = 0.04f; d.liv[1] = 0.16f; d.liv[2] = 0.42f;
        d.winX0 = 8.4; d.winX1 = -14.5;
        d.nGearX = 11.2; d.nGearTop = -1.6; d.nGearAxle = -3.1; d.nTire = 0.40; d.mTire = 0.60;
        d.nMainLegs = 1; d.legTop[0] = V3{-1.0, -1.2, 3.5}; d.legAxle[0] = V3{-1.0, -2.9, 3.5};
    } else {                  // 747-400
        d.noseX = 30.2; d.tailX = -36.5; d.R = 3.25; d.xn1 = 20.0; d.xt1 = -22.0; d.tailRise = 3.4;
        d.hump = 2.1; d.humpX0 = 26.0; d.humpX1 = -3.0;
        d.wX = 11.9; d.wY = -2.7; d.wZ = 3.0; d.wSemi = 32.2; d.wC0 = 13.0; d.wC1 = 3.3; d.wSweep = -25.8; d.wDih = 0.105; d.wT0 = 0.14; d.wT1 = 0.09;
        d.hX = -27.8; d.hY = 1.9; d.hZ = 1.6; d.hSemi = 11.0; d.hC0 = 7.4; d.hC1 = 2.6; d.hSweep = -9.2;
        d.vX = -23.0; d.vY = 3.6; d.vH = 9.9; d.vC0 = 10.0; d.vC1 = 3.8; d.vSweep = -10.2;
        d.nEng = 4; d.engZ[0] = -12.6; d.engZ[1] = 12.6; d.engZ[2] = -25.4; d.engZ[3] = 25.4;
        d.engX[0] = d.engX[1] = 2.2; d.engX[2] = d.engX[3] = -3.2; d.engY[0] = d.engY[1] = -3.7; d.engY[2] = d.engY[3] = -2.7; d.engL = 6.2; d.engR = 1.25;
        d.liv[0] = 0.55f; d.liv[1] = 0.08f; d.liv[2] = 0.10f;
        d.winX0 = 28.0; d.winX1 = -24.0;
        d.nGearX = 25.5; d.nGearTop = -2.6; d.nGearAxle = -4.75; d.nTire = 0.55; d.mTire = 0.58;
        d.nMainLegs = 2; d.legTop[0] = V3{-1.2, -2.6, 5.6}; d.legAxle[0] = V3{-1.2, -4.62, 5.6};
        d.legTop[1] = V3{-2.4, -2.6, 2.3}; d.legAxle[1] = V3{-2.4, -4.62, 2.3};
    }
    return d;
}
// fuselage radius / axis height at x
static double fuR(const AirDef& d, double x) {
    if (x >= d.xn1) { double u = clampd((d.noseX - x) / (d.noseX - d.xn1), 0, 1); return fmax(0.02, d.R * sqrt(fmax(0.0, 1.0 - pow(1.0 - u, 2.3)))); }
    if (x >= d.xt1) return d.R;
    double v = clampd((d.xt1 - x) / (d.xt1 - d.tailX), 0, 1);
    return fmax(0.10, d.R * pow(fmax(0.0, 1.0 - pow(v, 1.7)), 0.62));
}
static double fuY(const AirDef& d, double x) {
    if (x >= d.xn1) { double u = clampd((d.noseX - x) / (d.noseX - d.xn1), 0, 1); return -0.22 * d.R * pow(1.0 - u, 1.6); }
    if (x >= d.xt1) return 0.0;
    double v = clampd((d.xt1 - x) / (d.xt1 - d.tailX), 0, 1);
    return d.tailRise * pow(v, 1.8);
}
static double fuHump(const AirDef& d, double x) {                 // 747 upper deck
    if (d.hump <= 0 || x > d.humpX0 || x < d.humpX1) return 0;
    double u = (d.humpX0 - x) / (d.humpX0 - d.humpX1);
    return d.hump * sstep(0.0, 0.09, u) * (1.0 - sstep(0.55, 1.0, u));
}
static void nacelle(Mesh& M, const AirDef& d, double x0, double y, double z, double L, double r, float lr, float lg, float lb) {
    std::vector<Sec> S;
    const int n = 9;
    for (int i = 0; i <= n; i++) {
        double u = (double)i / n, x = x0 - L * u;
        double rr = r * (u < 0.12 ? (0.90 + 0.10 * sin(u / 0.12 * PI * 0.5)) : (1.0 - 0.18 * sstep(0.45, 1.0, u)));
        S.push_back(Sec{x, rr, rr * (d.kind == 1 ? 0.93 : 1.0), y + (d.kind == 1 ? -0.02 : 0.0), z, 2.0});
    }
    int b = loftSec(M, S, 24);
    setCol(M, b, (int)S.size() * 24, 0.90f, 0.91f, 0.92f, 0.35f);
    for (int k = 0; k < 24; k++) { MV& m = M.v[b + k]; m.r = 0.62f; m.g = 0.63f; m.b = 0.65f; m.sp = 0.7f; }          // bright inlet lip
    addFan(M, V3{x0 - 0.25, y, z}, V3{1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}, r * 0.88, 24, 0.03f, 0.032f, 0.036f, 0.5f);   // fan face
    addTaper(M, V3{x0 - 0.20, y, z}, V3{x0 + 0.30, y, z}, 0.02, r * 0.26, 12, 0.80f, 0.80f, 0.82f, 0.6f, false);        // spinner
    for (int bl = 0; bl < 12; bl++) { double a = 2 * PI * bl / 12; addBox(M, V3{x0 - 0.3, y + r * 0.56 * cos(a), z + r * 0.56 * sin(a)}, V3{0.03, r * 0.30 * fabs(sin(a + 0.4)) + 0.02, r * 0.30 * fabs(cos(a + 0.4)) + 0.02}, 0.10f, 0.10f, 0.11f, 0.4f); }
    addTaper(M, V3{x0 - L, y, z}, V3{x0 - L - 0.9, y, z}, r * 0.62, r * 0.30, 20, 0.30f, 0.30f, 0.32f, 0.6f, true);    // core exhaust cone
    addTaper(M, V3{x0 - L + 0.3, y, z}, V3{x0 - L - 0.3, y, z}, r * 0.80, r * 0.66, 20, lr, lg, lb, 0.4f, false);       // livery band on the nozzle
    (void)d;
}
static void buildAirliner(int kind) {
    AirDef d = airDef(kind); g_ad = d;
    Mesh& M = mBody; Mesh& F = mFuse;
    const float WR = 0.93f, WG = 0.94f, WB = 0.95f;
    // ---------------- fuselage ----------------
    {
        std::vector<Sec> S;
        std::vector<double> xs;
        const int NN = 14, NC = 6, NT = 11;
        for (int i = 0; i < NN; i++) { double u = (double)i / NN; xs.push_back(d.noseX - (d.noseX - d.xn1) * (1 - pow(1 - u, 1.7))); }   // dense near the tip
        for (int i = 0; i < NC; i++) xs.push_back(lerp(d.xn1, d.xt1, (double)i / NC));
        for (int i = 0; i <= NT; i++) { double v = (double)i / NT; xs.push_back(d.xt1 - (d.xt1 - d.tailX) * (1 - pow(1 - v, 1.5))); }
        // de-duplicate / sort descending
        std::sort(xs.begin(), xs.end(), [](double a, double b) { return a > b; });
        for (size_t i = 0; i < xs.size(); i++) {
            if (i && fabs(xs[i] - xs[i - 1]) < 1e-3) continue;
            double x = xs[i], r = fuR(d, x), hmp = fuHump(d, x);
            S.push_back(Sec{x, r, r + hmp * 0.5, fuY(d, x) + hmp * 0.5, 0, 2.1});
        }
        const int NK = 44;
        int b0 = loftSec(F, S, NK);
        for (size_t j = 0; j < S.size(); j++)
            for (int k = 0; k < NK; k++) {
                MV& m = F.v[b0 + j * NK + k];
                m.r = WR; m.g = WG; m.b = WB; m.sp = 0.30f;
                double rel = (m.p.y - S[j].yc) / fmax(S[j].hh, 0.1);
                if (rel < -0.45) { m.r = 0.60f; m.g = 0.62f; m.b = 0.66f; }                                                    // belly in grey
                if (m.p.x > d.winX1 && m.p.x < d.winX0 && fabs(m.p.z) > 0.5 * S[j].hw) m.sp = 0.07f;                            // passenger window run (shader)
                if (m.p.x < d.xt1 - 4.0 && rel > -0.2) { m.r = d.liv[0]; m.g = d.liv[1]; m.b = d.liv[2]; }                       // tail-cone livery
                if (j == 0 || m.p.x > d.noseX - 0.9) { m.r = 0.10f; m.g = 0.10f; m.b = 0.11f; m.sp = 0.5f; }                    // nose radome tip
            }
        addFan(F, V3{d.tailX, fuY(d, d.tailX), 0}, V3{-1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}, 0.14, 10, 0.25f, 0.25f, 0.27f, 0.5f);   // APU outlet
        // cheat line as a thin dark band painted on the cabin sides
        // cockpit windows (dark glass patches) in the glass mesh
        auto patch = [&](double xa, double xb, double t1, double t2, int nj, int nk) {
            std::vector<V3> pos((nj + 1) * (nk + 1)), ctr(nj + 1);
            for (int j = 0; j <= nj; j++) {
                double x = lerp(xa, xb, (double)j / nj), r = fuR(d, x) * 1.006, hmp = fuHump(d, x) * 0.5, yc = fuY(d, x) + hmp;
                ctr[j] = V3{x, yc, 0};
                for (int k = 0; k <= nk; k++) { double th = lerp(t1, t2, (double)k / nk); pos[j * (nk + 1) + k] = V3{x, yc + (r + hmp) * 1.002 * sin(th), r * cos(th)}; }
            }
            int b = addGridX(mGlass, pos, ctr, nj + 1, nk + 1, false);
            setCol(mGlass, b, (nj + 1) * (nk + 1), 0.12f, 0.15f, 0.18f, 0.9f);
        };
        double wx = d.noseX - (kind == 2 ? 6.2 : 4.2);                                                                       // windscreen front edge
        for (int sd = 0; sd < 2; sd++) {
            double a1 = sd ? 28.0 * PI / 180 : 114.0 * PI / 180, a2 = sd ? 66.0 * PI / 180 : 152.0 * PI / 180;
            patch(wx + 1.6, wx - 0.2, a1, a2, 3, 4);                                    // front windows
            double s1 = sd ? 6.0 * PI / 180 : 150.0 * PI / 180 + 0.45, s2 = sd ? 28.0 * PI / 180 : 174.0 * PI / 180 + 0.45;
            (void)s1; (void)s2;
            patch(wx - 0.35, wx - 1.5, sd ? 10.0 * PI / 180 : 156.0 * PI / 180, sd ? 34.0 * PI / 180 : 180.0 * PI / 180, 2, 3);   // side windows
        }
    }
    // ---------------- wings (+ winglets) ----------------
    for (int sd = -1; sd <= 1; sd += 2) {
        V3 D = norm(V3{0, d.wDih, (double)sd});
        double semi = d.wSemi - d.wZ;
        int nSp = 16, nAf = 16;
        int wb = loft(M, V3{d.wX, d.wY, sd * d.wZ}, D, semi / fabs(D.z), d.wC0, d.wC1, d.wSweep, d.wT0, d.wT1, V3{0, 1, 0}, nSp, nAf, 0.035, true);
        int wn = (nSp + 1) * 2 * nAf;
        setCol(M, wb, wn, 0.86f, 0.87f, 0.89f, 0.30f);
        for (int j = 0; j <= nSp; j++)
            for (int k = 0; k < 2 * nAf; k++) {
                MV& m = M.v[wb + j * 2 * nAf + k];
                double xc; int sg; afK(k, nAf, xc, sg);
                if (xc > 0.72 && j > 1) { m.r = 0.70f; m.g = 0.72f; m.b = 0.75f; }                                          // flaps / ailerons tone
                if (xc < 0.05) { m.r = 0.72f; m.g = 0.73f; m.b = 0.76f; m.sp = 0.5f; }
                if (sg > 0 && j > 1 && xc > 0.35 && xc < 0.70 && j % 4 == 0) { m.r = 0.78f; m.g = 0.79f; m.b = 0.82f; }
            }
        // winglet at the tip
        V3 tip = V3{d.wX + d.wSweep, d.wY + d.wDih * semi, sd * d.wSemi};
        double wh = kind == 2 ? 3.6 : (kind == 1 ? 2.8 : 2.0);
        V3 Dw = norm(V3{-0.35, 1.0, sd * 0.22});
        int gb = loft(M, tip + V3{-0.3, 0, -sd * 0.1}, Dw, wh, d.wC1 * 1.05, d.wC1 * 0.45, -d.wC1 * (kind == 2 ? 1.8 : 1.2), 0.09, 0.06, V3{0, 0, (double)sd}, 8, 10, 0.0, true);
        setCol(M, gb, 9 * 20, d.liv[0] * 0.8f + 0.2f, d.liv[1] * 0.8f + 0.2f, d.liv[2] * 0.8f + 0.2f, 0.35f);
        // wing-body fairing
        addBox(M, V3{d.wX - d.wC0 * 0.45, d.wY - 0.25, sd * (d.R * 0.92)}, V3{d.wC0 * 0.55, 0.30, d.R * 0.20}, 0.82f, 0.83f, 0.85f, 0.3f);
        // slat/flap track fairings
        for (int f = 0; f < 3; f++) {
            double s = 0.30 + 0.22 * f;
            addTaper(M, V3{d.wX + d.wSweep * s - d.wC0 * (1 - s) * 0.25 - 0.6, d.wY + d.wDih * semi * s - 0.28, sd * (d.wZ + semi * s)}, V3{d.wX + d.wSweep * s - d.wC0 * (1 - s) * 0.7 - 1.6, d.wY + d.wDih * semi * s - 0.34, sd * (d.wZ + semi * s)}, 0.16, 0.03, 10, 0.80f, 0.81f, 0.83f, 0.35f, true);
        }
    }
    // ---------------- engines + pylons ----------------
    for (int e = 0; e < d.nEng; e++) {
        double z = d.engZ[e], x0 = d.engX[e], y = d.engY[e];
        nacelle(M, d, x0, y, z, d.engL, d.engR, d.liv[0], d.liv[1], d.liv[2]);
        double wingYat = d.wY + d.wDih * (fabs(z) - d.wZ);
        double sLE = (fabs(z) - d.wZ) / (d.wSemi - d.wZ);
        double xLE = d.wX + d.wSweep * sLE;
        addBox(M, V3{(x0 + (xLE - d.wC0 * 0.3)) * 0.5 - 0.3, (y + d.engR * 0.95 + wingYat) * 0.5 + 0.1, z}, V3{fabs(x0 - (xLE - d.wC0 * 0.3)) * 0.5 + 0.9, fabs(y + d.engR * 0.95 - wingYat) * 0.5 + 0.12, 0.10}, 0.84f, 0.85f, 0.87f, 0.3f);
    }
    // ---------------- tail surfaces ----------------
    for (int sd = -1; sd <= 1; sd += 2) {
        V3 D = norm(V3{0, 0.10, (double)sd});
        double fr = 0.70, semi = d.hSemi;
        double Lh = semi / fabs(D.z);
        int hb = loft(M, V3{d.hX, d.hY, sd * d.hZ}, D, Lh, d.hC0 * fr, d.hC1 * fr, d.hSweep, 0.10, 0.07, V3{0, 1, 0}, 10, 12, 0.0, true);
        setCol(M, hb, 11 * 24, 0.86f, 0.87f, 0.89f, 0.30f);
        Mesh& E = sd < 0 ? mStabL : mStabR;
        int eb = loft(E, V3{d.hX - fr * d.hC0, d.hY + D.y * 0, sd * d.hZ}, D, Lh, (1 - fr) * d.hC0, (1 - fr) * d.hC1, d.hSweep - fr * (d.hC1 - d.hC0), 0.08, 0.06, V3{0, 1, 0}, 10, 8, 0.0, true);
        setCol(E, eb, 11 * 16, 0.82f, 0.83f, 0.86f, 0.30f);
        int i = sd < 0 ? 0 : 1;
        g_ag.elevP[i] = V3{d.hX - fr * d.hC0, d.hY, sd * d.hZ};
        g_ag.elevAx[i] = norm(V3{d.hSweep - fr * (d.hC1 - d.hC0), D.y * Lh, sd * semi});
    }
    {
        double fr = 0.66;
        V3 D = norm(V3{-0.05, 1.0, 0});
        double Lv = d.vH / D.y;
        int vb = loft(M, V3{d.vX, d.vY, 0}, D, Lv, d.vC0 * fr, d.vC1 * fr, d.vSweep, 0.12, 0.08, V3{0, 0, 1}, 12, 12, 0.0, true);
        setCol(M, vb, 13 * 24, d.liv[0], d.liv[1], d.liv[2], 0.32f);
        int rb = loft(mRudL, V3{d.vX - fr * d.vC0, d.vY, 0}, D, Lv, (1 - fr) * d.vC0, (1 - fr) * d.vC1, d.vSweep - fr * (d.vC1 - d.vC0), 0.09, 0.06, V3{0, 0, 1}, 10, 8, 0.0, true);
        setCol(mRudL, rb, 11 * 16, d.liv[0], d.liv[1], d.liv[2], 0.32f);
        g_ag.rudP = V3{d.vX - fr * d.vC0, d.vY, 0};
        g_ag.rudAx = norm(V3{d.vSweep - fr * (d.vC1 - d.vC0), Lv * D.y, 0});
        addBox(M, V3{d.vX - 0.4, d.vY + 0.15, 0}, V3{d.vC0 * 0.5, 0.2, 0.25}, 0.9f, 0.9f, 0.92f, 0.3f);                       // dorsal fairing
    }
    // ---------------- lights ----------------
    {
        V3 tip = V3{d.wX + d.wSweep - d.wC1 * 0.5, d.wY + d.wDih * (d.wSemi - d.wZ) + 0.1, d.wSemi};
        addBox(M, V3{tip.x, tip.y, -tip.z}, V3{0.10, 0.05, 0.07}, 1.0f, 0.05f, 0.05f, 2.0f);
        addBox(M, V3{tip.x, tip.y, tip.z}, V3{0.10, 0.05, 0.07}, 0.05f, 1.0f, 0.15f, 2.0f);
        addBox(M, V3{d.tailX + 0.4, fuY(d, d.tailX) + 0.4, 0}, V3{0.10, 0.08, 0.08}, 1.0f, 1.0f, 0.95f, 2.0f);
        addBox(M, V3{d.vX - d.vC0 + d.vSweep + 0.6, d.vY + d.vH + 0.08, 0}, V3{0.12, 0.05, 0.05}, 1.0f, 0.95f, 0.9f, 2.0f);
        addBox(M, V3{d.wX - 0.3, d.wY + 0.45, d.R}, V3{0.2, 0.05, 0.05}, 1.0f, 0.15f, 0.1f, 2.0f);                              // beacon-ish
    }
    // ---------------- landing gear ----------------
    auto wheel = [&](Mesh& G, V3 c, double r, double w, int zs) {
        addCyl(G, c + V3{0, 0, -w * 0.5}, c + V3{0, 0, w * 0.5}, r, 26, 0.035f, 0.035f, 0.04f, true);
        addFan(G, c + V3{0, 0, zs * (w * 0.5 + 0.003)}, V3{0, 0, (double)zs}, V3{1, 0, 0}, V3{0, 1, 0}, r * 0.55, 18, 0.62f, 0.63f, 0.66f, 0.6f);
    };
    {
        Mesh& N = mNoseGear;
        double ax = d.nGearAxle;
        addCyl(N, V3{d.nGearX, d.nGearTop, 0}, V3{d.nGearX - 0.1, ax, 0}, 0.11, 12, 0.72f, 0.72f, 0.74f, true);
        addCyl(N, V3{d.nGearX - 0.1, ax, -0.25}, V3{d.nGearX - 0.1, ax, 0.25}, 0.04, 8, 0.55f, 0.55f, 0.57f, true);
        wheel(N, V3{d.nGearX - 0.1, ax, -0.2}, d.nTire, 0.22, -1); wheel(N, V3{d.nGearX - 0.1, ax, 0.2}, d.nTire, 0.22, 1);
        addBox(N, V3{d.nGearX + 0.15, (d.nGearTop + ax) * 0.5, 0}, V3{0.03, (d.nGearTop - ax) * 0.25, 0.06}, 0.28f, 0.28f, 0.30f, 0.3f);
        addCyl(N, V3{d.nGearX + 0.4, d.nGearTop - 0.1, 0}, V3{d.nGearX - 0.05, ax + 0.2, 0}, 0.03, 8, 0.2f, 0.2f, 0.22f, false);
        g_ag.nose = V3{d.nGearX, d.nGearTop, 0};
    }
    for (int sd = -1; sd <= 1; sd += 2) {
        for (int l = 0; l < d.nMainLegs; l++) {
            Mesh& G = (l == 0) ? (sd < 0 ? mMainL : mMainR) : (sd < 0 ? mSpbk : mRudR);
            V3 top = d.legTop[l], ax = d.legAxle[l];
            top.z *= sd; ax.z *= sd;
            addCyl(G, top, ax + V3{0, 0.1, 0}, 0.14, 14, 0.74f, 0.74f, 0.76f, true);
            addCyl(G, top + V3{0.2, -0.2, 0}, ax + V3{0.35, 0.3, 0}, 0.045, 8, 0.2f, 0.2f, 0.22f, false);                 // drag brace
            if (kind == 2) {                                                                                                 // 4-wheel bogie
                addCyl(G, ax + V3{-0.75, 0, 0}, ax + V3{0.75, 0, 0}, 0.09, 10, 0.5f, 0.5f, 0.52f, true);
                for (int a = -1; a <= 1; a += 2) for (int b = -1; b <= 1; b += 2) wheel(G, ax + V3{a * 0.78, 0, b * 0.28}, d.mTire, 0.32, b);
            } else {
                addCyl(G, ax + V3{0, 0, -0.6}, ax + V3{0, 0, 0.6}, 0.07, 10, 0.5f, 0.5f, 0.52f, true);
                for (int b = -1; b <= 1; b += 2) wheel(G, ax + V3{0, 0, b * 0.42}, d.mTire, 0.40, b);
            }
        }
    }
    g_ag.mainL = V3{d.legTop[0].x, d.legTop[0].y, -d.legTop[0].z}; g_ag.mainR = V3{d.legTop[0].x, d.legTop[0].y, d.legTop[0].z};
    g_ag.bodyL = V3{d.legTop[1].x, d.legTop[1].y, -d.legTop[1].z}; g_ag.bodyR = V3{d.legTop[1].x, d.legTop[1].y, d.legTop[1].z};
    g_ag.body = d.nMainLegs > 1;
    g_ag.elevMax = 0.40; g_ag.rudMax = 0.45;
    // tiny pilot placeholder (keeps the mesh upload path uniform)
    addBox(mPilot, V3{0, -50, 0}, V3{0.01, 0.01, 0.01}, 0.1f, 0.1f, 0.1f, 0.1f);
}


// ====================== WORLD (airfield, towns, windsock) ======================
static void addOBox(Mesh& M, V3 c, V3 ex, V3 ey, V3 ez, double hx, double hy, double hz, float r, float g, float b, float sp) {
    V3 A = ex * hx, B = ey * hy, D = ez * hz;
    auto face = [&](V3 ctr, V3 n, V3 u, V3 v) { addQuadFace(M, ctr - u - v, ctr + u - v, ctr + u + v, ctr - u + v, n, r, g, b, sp); };
    face(c + A, ex, B, D); face(c - A, -ex, B, D);
    face(c + B, ey, A, D); face(c - B, -ey, A, D);
    face(c + D, ez, A, B); face(c - D, -ez, A, B);
}
// building: box walls + gabled roof along x.  c = footprint centre at the base
static void addBuilding(Mesh& M, V3 c, double sx, double sy, double sz, double roofH,
                        float wr, float wg, float wb, float rr, float rg, float rb) {
    double x0 = c.x - sx, x1 = c.x + sx, z0 = c.z - sz, z1 = c.z + sz, y0 = c.y, y1 = c.y + sy, y2 = y1 + roofH;
    addQuadFace(M, V3{x0, y0, z1}, V3{x1, y0, z1}, V3{x1, y1, z1}, V3{x0, y1, z1}, V3{0, 0, 1}, wr, wg, wb, 0.05f);
    addQuadFace(M, V3{x1, y0, z0}, V3{x0, y0, z0}, V3{x0, y1, z0}, V3{x1, y1, z0}, V3{0, 0, -1}, wr, wg, wb, 0.05f);
    addQuadFace(M, V3{x1, y0, z1}, V3{x1, y0, z0}, V3{x1, y1, z0}, V3{x1, y1, z1}, V3{1, 0, 0}, wr, wg, wb, 0.05f);
    addQuadFace(M, V3{x0, y0, z0}, V3{x0, y0, z1}, V3{x0, y1, z1}, V3{x0, y1, z0}, V3{-1, 0, 0}, wr, wg, wb, 0.05f);
    if (roofH > 0) {
        V3 nR = norm(V3{0, sz, roofH}), nL = norm(V3{0, sz, -roofH});
        addQuadFace(M, V3{x0 - 0.5, y1, z1 + 0.5}, V3{x1 + 0.5, y1, z1 + 0.5}, V3{x1 + 0.5, y2, c.z}, V3{x0 - 0.5, y2, c.z}, nR, rr, rg, rb, 0.1f);
        addQuadFace(M, V3{x1 + 0.5, y1, z0 - 0.5}, V3{x0 - 0.5, y1, z0 - 0.5}, V3{x0 - 0.5, y2, c.z}, V3{x1 + 0.5, y2, c.z}, nL, rr, rg, rb, 0.1f);
        int base = (int)M.v.size();
        V3 T[6] = {V3{x1, y1, z1}, V3{x1, y1, z0}, V3{x1, y2, c.z}, V3{x0, y1, z0}, V3{x0, y1, z1}, V3{x0, y2, c.z}};
        V3 TN[2] = {V3{1, 0, 0}, V3{-1, 0, 0}};
        for (int i = 0; i < 6; i++) { MV m; m.p = T[i]; m.n = TN[i / 3]; m.r = wr; m.g = wg; m.b = wb; m.sp = 0.05f; M.v.push_back(m); }
        for (int i = 0; i < 6; i++) M.idx.push_back(base + i);
    } else {
        addQuadFace(M, V3{x0, y1, z1}, V3{x1, y1, z1}, V3{x1, y1, z0}, V3{x0, y1, z0}, V3{0, 1, 0}, rr, rg, rb, 0.1f);
    }
}
static void buildWorld() {
    Mesh& M = mWorld;
    double gy = BASE_Y;
    addBuilding(M, V3{300, gy, 200}, 32, 9, 22, 4.5, 0.62f, 0.64f, 0.66f, 0.30f, 0.32f, 0.36f);   // hangars
    addBuilding(M, V3{372, gy, 200}, 32, 9, 22, 4.5, 0.62f, 0.64f, 0.66f, 0.30f, 0.32f, 0.36f);
    addBuilding(M, V3{444, gy, 200}, 32, 9, 22, 4.5, 0.60f, 0.56f, 0.50f, 0.30f, 0.32f, 0.36f);
    addBuilding(M, V3{180, gy, 100}, 9, 4, 7, 2.0, 0.85f, 0.82f, 0.76f, 0.45f, 0.20f, 0.16f);     // office
    addBuilding(M, V3{110, gy, 96}, 4.5, 16, 4.5, 0.0, 0.85f, 0.85f, 0.86f, 0.35f, 0.35f, 0.38f);  // tower shaft
    addBuilding(M, V3{110, gy + 16, 96}, 7.5, 3.4, 7.5, 0.0, 0.10f, 0.16f, 0.20f, 0.85f, 0.85f, 0.86f); // tower cab
    addBuilding(M, V3{110, gy + 19.4, 96}, 0.2, 5.0, 0.2, 0.0, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f);     // mast
    for (int i = 0; i < 4; i++) {                                                                        // fuel tanks
        addCyl(M, V3{760 + i * 22.0, gy, 230}, V3{760 + i * 22.0, gy + 8, 230}, 8.5, 24, 0.80f, 0.80f, 0.78f, true);
        addBuilding(M, V3{760 + i * 22.0, gy + 8, 230}, 0.8, 0.8, 0.8, 0.0, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f);
    }
    // windsock near the threshold
    {
        V3 b{70, gy, -44};
        addCyl(M, b, b + V3{0, 7.5, 0}, 0.12, 8, 0.75f, 0.75f, 0.75f, true);
        V3 c0 = b + V3{0, 7.3, 0};
        for (int s = 0; s < 5; s++) {
            double r0 = 0.62 - 0.08 * s, r1 = 0.62 - 0.08 * (s + 1);
            bool o = (s % 2) == 0;
            addTaper(M, c0 + V3{0.55 * s + 0.2, -0.07 * s, 0}, c0 + V3{0.55 * (s + 1) + 0.2, -0.07 * (s + 1), 0}, r0, r1, 14,
                     o ? 1.0f : 0.95f, o ? 0.35f : 0.95f, o ? 0.05f : 0.95f, 0.1f, false);
        }
    }
    // runway edge lights
    for (int i = 0; i <= (int)RWY_LEN; i += 50)
        for (int sd = -1; sd <= 1; sd += 2) addBox(M, V3{(double)i, gy + 0.12, sd * (RWY_HW + 2.5)}, V3{0.1, 0.12, 0.1}, 1.0f, 0.9f, 0.4f, 2.0f);
    // towns: street grid 48 m, houses on lots
    static const float WALL[6][3] = {{0.86f, 0.84f, 0.78f}, {0.78f, 0.74f, 0.66f}, {0.62f, 0.64f, 0.66f}, {0.84f, 0.80f, 0.60f}, {0.72f, 0.46f, 0.38f}, {0.90f, 0.90f, 0.88f}};
    static const float ROOF[5][3] = {{0.42f, 0.16f, 0.12f}, {0.30f, 0.26f, 0.24f}, {0.25f, 0.30f, 0.36f}, {0.48f, 0.26f, 0.14f}, {0.18f, 0.18f, 0.20f}};
    for (int t = 0; t < g_nTowns; t++) {
        const Town& T = g_towns[t];
        for (int bi = -6; bi <= 5; bi++)
            for (int bj = -6; bj <= 5; bj++) {
                double bx = T.x + bi * 48.0 + 24.0, bz = T.z + bj * 48.0 + 24.0;
                double dd = hypot(bx - T.x, bz - T.z);
                if (dd > T.r * 0.82) continue;
                double core = 1.0 - dd / (T.r * 0.9);
                for (int lot = 0; lot < 4; lot++) {
                    int hs = bi * 733 + bj * 1319 + lot * 97 + t * 5051;
                    double p = hash2(hs, hs ^ 0x55);
                    if (p > 0.42 + 0.5 * core) continue;
                    double lx = bx + (lot & 1 ? 10.5 : -10.5) + (hash2(hs, 3) - 0.5) * 4, lz = bz + (lot & 2 ? 10.5 : -10.5) + (hash2(hs, 4) - 0.5) * 4;
                    double sx = 4.2 + 3.5 * hash2(hs, 5), sz = 3.6 + 2.5 * hash2(hs, 6);
                    double h = 3.8 + (core > 0.55 && hash2(hs, 8) > 0.55 ? 3.2 + 3.0 * hash2(hs, 9) : 0.8 * hash2(hs, 9));
                    double ground = terrainH(lx, lz);
                    const float* w = WALL[(int)(hash2(hs, 7) * 5.999)];
                    const float* r = ROOF[(int)(hash2(hs, 11) * 4.999)];
                    addBuilding(M, V3{lx, ground - 1.6, lz}, sx, h + 1.6, sz, 1.5 + 1.4 * hash2(hs, 12), w[0], w[1], w[2], r[0], r[1], r[2]);
                }
            }
    }
}

// ====================== COCKPIT ======================
static V3 EYE{4.20, 1.02, 0.0};
static const double PAN_T = 0.30;                 // instrument-panel tilt (top leans away from the pilot)
static V3 PST{4.78, -0.04, 0.0};            // stick pivot
static V3 THR0{3.98, 0.0, 0.0};             // throttle: idle position offset base
static double THR_TRAVEL = 0.52;
static V3 PAN_O{4.90, 0.04, 0};
static V3 PUp() { return V3{sin(PAN_T), cos(PAN_T), 0}; }
static V3 PNm() { return V3{-cos(PAN_T), sin(PAN_T), 0}; }
static V3 PO(double u, double v, double h = 0) { return PAN_O + V3{0, 0, u} + PUp() * v + PNm() * h; }

static void panelScreen(Mesh& M, double u, double v, double w, double h) {
    V3 Up = PUp(), Np = PNm(), ez{0, 0, 1};
    addOBox(M, PO(u, v, 0.004), Np, Up, ez, 0.004, h * 0.5, w * 0.5, 0.008f, 0.009f, 0.011f, 0.9f);
    double t = 0.013;
    addOBox(M, PO(u, v + h * 0.5 + t * 0.5, 0.007), Np, Up, ez, 0.007, t * 0.5, w * 0.5 + t, 0.12f, 0.12f, 0.13f, 0.4f);
    addOBox(M, PO(u, v - h * 0.5 - t * 0.5, 0.007), Np, Up, ez, 0.007, t * 0.5, w * 0.5 + t, 0.12f, 0.12f, 0.13f, 0.4f);
    addOBox(M, PO(u - w * 0.5 - t * 0.5, v, 0.007), Np, Up, ez, 0.007, h * 0.5, t * 0.5, 0.12f, 0.12f, 0.13f, 0.4f);
    addOBox(M, PO(u + w * 0.5 + t * 0.5, v, 0.007), Np, Up, ez, 0.007, h * 0.5, t * 0.5, 0.12f, 0.12f, 0.13f, 0.4f);
    // bezel buttons
    int nb = (int)(w / 0.022);
    for (int i = 0; i < nb; i++) {
        double uu = u - w * 0.5 + (i + 0.5) * w / nb;
        addOBox(M, PO(uu, v - h * 0.5 - t - 0.008, 0.006), Np, Up, ez, 0.005, 0.005, 0.006, 0.25f, 0.25f, 0.27f, 0.3f);
        addOBox(M, PO(uu, v + h * 0.5 + t + 0.008, 0.006), Np, Up, ez, 0.005, 0.005, 0.006, 0.25f, 0.25f, 0.27f, 0.3f);
    }
}
static void panelDial(Mesh& M, double u, double v, double R) {
    V3 Up = PUp(), Np = PNm();
    addTaper(M, PO(u, v, 0.0), PO(u, v, 0.014), R + 0.009, R + 0.009, 32, 0.30f, 0.30f, 0.32f, 0.7f, true);
    addFan(M, PO(u, v, 0.0145), Np, V3{0, 0, 1}, Up, R, 32, 0.012f, 0.012f, 0.014f, 0.8f);
    addTaper(M, PO(u, v, 0.0145), PO(u, v, 0.02), 0.009, 0.006, 10, 0.5f, 0.5f, 0.52f, 0.8f, true);      // needle hub
}
static void toggle(Mesh& M, V3 base, V3 up, V3 ex, int state) {              // toggle switch on a plate; up = plate normal
    addOBox(M, base + up * 0.003, ex, up, cross(ex, up), 0.011, 0.003, 0.011, 0.20f, 0.20f, 0.22f, 0.5f);
    V3 dir = norm(up + ex * (0.55 * state));
    addTaper(M, base + up * 0.005, base + up * 0.005 + dir * 0.032, 0.0075, 0.0055, 8, 0.72f, 0.72f, 0.75f, 0.8f, true);
}
static void knob(Mesh& M, V3 c, V3 up, double r, float cr, float cg, float cb) {
    addTaper(M, c, c + up * 0.016, r, r * 0.85, 14, cr, cg, cb, 0.6f, true);
    addTaper(M, c + up * 0.016, c + up * 0.017, r * 0.6, r * 0.5, 10, 0.9f, 0.9f, 0.92f, 0.5f, true);
}
static void buildCockpit() {
    Mesh& M = mCockpit;
    V3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    V3 Up = PUp(), Np = PNm();
    const float DK = 0.075f;
    // ---- main instrument panel (tilted slab) + lower knee panel
    addOBox(M, PO(0, 0.36, -0.03), Np, Up, Z, 0.03, 0.37, 0.58, DK, DK, DK + 0.005f, 0.25f);
    addOBox(M, V3{5.00, -0.02, 0}, X, Y, Z, 0.08, 0.10, 0.56, 0.06f, 0.06f, 0.065f, 0.2f);
    addOBox(M, V3{4.80, -0.09, 0}, X, Y, Z, 0.14, 0.05, 0.10, 0.07f, 0.07f, 0.075f, 0.2f);   // stick pedestal
    // ---- glare shield (visor over the panel) with HUD pilot display unit
    {
        V3 A{4.74, 0.862, 0}, B{5.32, 0.806, 0}, D = PO(0, 0.72, 0.0);
        for (int s = 0; s < 6; s++) {                                                      // slightly curved top surface
            double u0 = -0.60 + 0.20 * s, u1 = u0 + 0.20;
            double c0 = 1.0 - 0.14 * pow(fabs(u0) / 0.6, 2), c1 = 1.0 - 0.14 * pow(fabs(u1) / 0.6, 2);
            addQuadFace(M, V3{A.x, A.y * c0, u0}, V3{B.x, B.y * c0 + 0.0, u0}, V3{B.x, B.y * c1, u1}, V3{A.x, A.y * c1, u1}, norm(V3{0.1, 1, 0}), 0.045f, 0.045f, 0.05f, 0.45f);
            addQuadFace(M, V3{A.x, A.y * c0, u0}, V3{D.x, D.y, u0}, V3{D.x, D.y, u1}, V3{A.x, A.y * c1, u1}, norm(V3{-0.5, -0.3, 0}), 0.05f, 0.05f, 0.055f, 0.3f);
        }
        addOBox(M, V3{5.12, 0.90, 0}, X, Y, Z, 0.16, 0.045, 0.13, 0.07f, 0.07f, 0.075f, 0.4f);   // PDU
        addOBox(M, V3{5.10, 0.944, 0}, X, Y, Z, 0.10, 0.005, 0.09, 0.01f, 0.012f, 0.012f, 0.9f);
    }
    // ---- HUD combiner frame
    {
        V3 b0{5.17, 0.945, 0}, t0{5.06, 1.205, 0};
        V3 ax = norm(t0 - b0), nrm = norm(cross(ax, Z));
        for (int sd = -1; sd <= 1; sd += 2) addTaper(M, b0 + Z * (sd * 0.185), t0 + Z * (sd * 0.185), 0.007, 0.007, 8, 0.08f, 0.08f, 0.09f, 0.4f, true);
        addTaper(M, t0 + Z * -0.19, t0 + Z * 0.19, 0.009, 0.009, 8, 0.08f, 0.08f, 0.09f, 0.4f, true);
        addTaper(M, b0 + Z * -0.19, b0 + Z * 0.19, 0.006, 0.006, 8, 0.08f, 0.08f, 0.09f, 0.4f, true);
        (void)nrm;
        Mesh& G = mHudGlass;
        addQuadFace(G, b0 + Z * -0.185, b0 + Z * 0.185, t0 + Z * 0.185, t0 + Z * -0.185, nrm, 0.35f, 0.5f, 0.4f, 0.9f);
    }
    // ---- panel hardware: MFD screens, dials, caution strip, lower screen
    panelScreen(M, -0.215, 0.43, 0.205, 0.205);
    panelScreen(M, 0.215, 0.43, 0.205, 0.205);
    panelScreen(M, 0.0, 0.215, 0.275, 0.150);
    panelScreen(M, 0.0, 0.545, 0.125, 0.085);
    panelDial(M, -0.445, 0.575, 0.068);
    panelDial(M, -0.445, 0.405, 0.068);
    panelDial(M, 0.445, 0.575, 0.068);
    panelDial(M, 0.445, 0.405, 0.068);
    for (int i = 0; i < 10; i++) {                                                              // warning-light housings
        double u = -0.50 + i * 0.111;
        addOBox(M, PO(u, 0.665, 0.006), Np, Up, Z, 0.006, 0.014, 0.027, 0.03f, 0.03f, 0.035f, 0.6f);
    }
    for (int i = 0; i < 14; i++)                                                                 // lower button row
        addOBox(M, PO(-0.30 + i * 0.046, 0.085, 0.006), Np, Up, Z, 0.006, 0.012, 0.015, 0.16f, 0.16f, 0.18f, 0.35f);
    // flap / speed brake / misc switch plates on the lower panel
    for (int i = 0; i < 3; i++) toggle(M, PO(0.30 + i * 0.085, 0.165, 0.001), Np, Up, i == 1 ? 1 : -1);
    for (int i = 0; i < 4; i++) toggle(M, PO(-0.14 + i * 0.07, 0.165, 0.001), Np, Up, (i & 1) ? 1 : -1);
    knob(M, PO(0.55 - 0.03, 0.30, 0.0), Np, 0.016, 0.12f, 0.12f, 0.13f);
    knob(M, PO(-0.55 + 0.03, 0.30, 0.0), Np, 0.016, 0.12f, 0.12f, 0.13f);
    // ---- cockpit tub: side walls, sills, floor
    for (int sd = -1; sd <= 1; sd += 2) {
        addOBox(M, V3{3.80, 0.34, sd * 0.605}, X, Y, Z, 1.25, 0.56, 0.015, 0.105f, 0.11f, 0.115f, 0.15f);          // side wall
        addOBox(M, V3{3.80, 0.855, sd * 0.57}, X, Y, Z, 1.25, 0.025, 0.07, 0.07f, 0.07f, 0.075f, 0.35f);         // sill ledge
        addOBox(M, V3{3.80, 0.60, sd * 0.585}, X, Y, Z, 1.20, 0.02, 0.015, 0.20f, 0.21f, 0.22f, 0.3f);          // rail trim
        for (int i = 0; i < 9; i++)                                                                              // wall rivet row
            addOBox(M, V3{2.75 + 0.27 * i, 0.46, sd * 0.588}, X, Y, Z, 0.012, 0.012, 0.004, 0.2f, 0.2f, 0.21f, 0.5f);
    }
    addOBox(M, V3{3.90, -0.14, 0}, X, Y, Z, 1.10, 0.02, 0.60, 0.075f, 0.075f, 0.08f, 0.2f);                       // floor
    // ---- left console (throttle quadrant) / right console (switch banks)
    addOBox(M, V3{4.08, 0.19, -0.465}, X, Y, Z, 0.72, 0.21, 0.125, 0.09f, 0.095f, 0.10f, 0.25f);
    addOBox(M, V3{4.08, 0.40, -0.505}, X, Y, Z, 0.72, 0.012, 0.075, 0.05f, 0.05f, 0.055f, 0.1f);                    // throttle plate
    addOBox(M, V3{4.20, 0.405, -0.46}, X, Y, Z, 0.40, 0.004, 0.012, 0.004f, 0.004f, 0.005f, 0.0f);                 // slot
    addOBox(M, V3{4.08, 0.405, -0.375}, X, Y, Z, 0.72, 0.012, 0.045, 0.06f, 0.06f, 0.065f, 0.4f);
    for (int i = 0; i < 6; i++) toggle(M, V3{3.62 + i * 0.12, 0.417, -0.375}, Y, X, (i % 3) - 1);
    addOBox(M, V3{4.08, 0.20, 0.465}, X, Y, Z, 0.72, 0.22, 0.125, 0.09f, 0.095f, 0.10f, 0.25f);
    addOBox(M, V3{4.10, 0.43, 0.465}, X, Y, Z, 0.70, 0.012, 0.11, 0.05f, 0.05f, 0.055f, 0.4f);
    for (int r = 0; r < 6; r++)
        for (int c = 0; c < 4; c++) {
            V3 p{3.52 + r * 0.115, 0.442, 0.38 + c * 0.055};
            if ((r + c) % 4 == 3) knob(M, p, Y, 0.014, 0.10f, 0.10f, 0.11f);
            else toggle(M, p, Y, X, ((r * 3 + c) % 3) - 1);
        }
    addOBox(M, V3{4.50, 0.447, 0.52}, X, Y, Z, 0.10, 0.008, 0.035, 0.45f, 0.05f, 0.04f, 0.3f);                    // guarded switch cover (red)
    // ---- centre pedestal rear (seat front), rudder pedals area hint
    addOBox(M, V3{3.72, 0.10, 0}, X, Y, Z, 0.12, 0.22, 0.38, 0.07f, 0.075f, 0.07f, 0.1f);
    // ---- gear handle (wheel-knob), animated by translation in y
    {
        Mesh& G = mGearHandle;
        V3 c = PO(-0.47, 0.16, 0.0);
        addTaper(G, c + Np * 0.0, c + Np * 0.035, 0.007, 0.007, 8, 0.7f, 0.7f, 0.72f, 0.7f, true);
        addTaper(G, c + Np * 0.035, c + Np * 0.042, 0.027, 0.027, 20, 0.07f, 0.07f, 0.08f, 0.6f, true);
        addTaper(G, c + Np * 0.042, c + Np * 0.044, 0.02, 0.019, 20, 0.7f, 0.05f, 0.04f, 0.6f, true);
    }
    // ---- stick (hinge = PST), built upright, raked back a few degrees
    {
        Mesh& S = mStick;
        V3 rk = norm(V3{-0.12, 1, 0});
        V3 p0 = PST, p1 = PST + rk * 0.12, p2 = PST + rk * 0.32, p3 = PST + rk * 0.40, p4 = PST + rk * 0.60;
        addTaper(S, p0 - rk * 0.01, p1, 0.095, 0.04, 22, 0.10f, 0.10f, 0.11f, 0.15f, true);       // rubber boot
        for (int k = 0; k < 6; k++) addTaper(S, p0 + rk * (0.01 + 0.018 * k), p0 + rk * (0.02 + 0.018 * k), 0.093 - 0.009 * k, 0.088 - 0.009 * k, 22, 0.09f, 0.09f, 0.10f, 0.1f, false);
        addTaper(S, p1, p2, 0.027, 0.026, 14, 0.34f, 0.34f, 0.36f, 0.6f, true);                       // shaft
        addTaper(S, p2, p3, 0.026, 0.036, 18, 0.17f, 0.17f, 0.18f, 0.5f, true);                      // grip base flare
        addTaper(S, p3, p4, 0.036, 0.031, 20, 0.19f, 0.19f, 0.20f, 0.45f, true);                    // grip
        addSphere(S, p4 + rk * 0.0, 0.018, 0.03, 0.03, 14, 8, 0.05f, 0.05f, 0.055f, 0.5f);
        V3 fw{1, 0, 0}, sd{0, 0, 1};
        addOBox(S, p3 + rk * 0.07 + fw * 0.033, fw, rk, sd, 0.008, 0.025, 0.012, 0.02f, 0.02f, 0.022f, 0.7f);   // trigger
        addOBox(S, p4 - rk * 0.03 - fw * 0.02, fw, rk, sd, 0.006, 0.006, 0.015, 0.8f, 0.05f, 0.04f, 0.7f);       // weapon release (red)
        addSphere(S, p4 - fw * 0.018 - rk * 0.008 + sd * 0.0, 0.008, 0.008, 0.008, 8, 6, 0.7f, 0.7f, 0.72f, 0.9f);
        addOBox(S, p3 + rk * 0.05 - fw * 0.03 + sd * 0.025, fw, rk, sd, 0.008, 0.012, 0.008, 0.4f, 0.4f, 0.42f, 0.8f);  // castle switch
        addOBox(S, p3 + rk * 0.10 + sd * 0.03, fw, rk, sd, 0.01, 0.007, 0.006, 0.03f, 0.03f, 0.035f, 0.5f);
        // pilot's right glove
        addSphere(S, p3 + rk * 0.065 - fw * 0.016, 0.045, 0.062, 0.05, 16, 10, 0.34f, 0.32f, 0.22f, 0.15f);
        addOBox(S, p3 + rk * 0.12 - fw * 0.02 + sd * 0.0, fw, rk, sd, 0.03, 0.05, 0.04, 0.22f, 0.24f, 0.17f, 0.1f);   // sleeve cuff, forearm
    }
    // ---- throttle levers (built at idle = THR0, translated along +x when advanced)
    {
        Mesh& T = mThrottle;
        for (int k = 0; k < 2; k++) {
            double z = -0.50 + 0.085 * k;
            V3 b{THR0.x, 0.41, z};
            addTaper(T, b, b + V3{0.03, 0.095, 0}, 0.014, 0.012, 10, 0.12f, 0.12f, 0.13f, 0.6f, true);
            addOBox(T, b + V3{0.04, 0.105, 0}, V3{1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}, 0.085, 0.017, 0.022, 0.06f, 0.06f, 0.065f, 0.5f);
            addOBox(T, b + V3{0.11, 0.092, 0}, V3{1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}, 0.03, 0.009, 0.02, 0.3f, 0.3f, 0.32f, 0.5f);
        }
        addSphere(T, V3{THR0.x + 0.07, 0.535, -0.457}, 0.05, 0.04, 0.07, 16, 10, 0.34f, 0.32f, 0.22f, 0.15f);       // left glove
    }
}

// ====================== AIRLINER FLIGHT DECK ======================
// Built relative to the captain's eye point so one routine serves all three airliners.
static void buildCockpitAirliner(int kind) {
    Mesh& M = mCockpit;
    const V3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    const V3 E = EYE;
    V3 Up = PUp(), Np = PNm();
    const float DK = 0.085f;
    auto R3 = [&](double dx, double dy, double dz) { return V3{E.x + dx, E.y + dy, E.z + dz}; };
    // main panel slab (tilted) + coaming
    addOBox(M, PO(0, 0.36, -0.03), Np, Up, Z, 0.03, 0.37, 0.62, DK, DK, DK + 0.005f, 0.25f);
    addOBox(M, PO(0, -0.12, -0.02), X, Y, Z, 0.10, 0.18, 0.62, 0.065f, 0.065f, 0.07f, 0.2f);          // lower panel / knee
    // glareshield with the autopilot control panel
    {
        V3 A = R3(0.50, -0.165, 0), B = R3(1.15, -0.205, 0), D = PO(0, 0.72, 0.0);
        for (int s = 0; s < 7; s++) {
            double u0 = -0.72 + 0.24 * s, u1 = u0 + 0.24;
            addQuadFace(M, V3{A.x, A.y, E.z + u0}, V3{B.x, B.y, E.z + u0}, V3{B.x, B.y, E.z + u1}, V3{A.x, A.y, E.z + u1}, norm(V3{0.1, 1, 0}), 0.05f, 0.05f, 0.055f, 0.45f);
            addQuadFace(M, V3{A.x, A.y, E.z + u0}, V3{D.x, D.y, E.z + u0}, V3{D.x, D.y, E.z + u1}, V3{A.x, A.y, E.z + u1}, norm(V3{-0.5, -0.3, 0}), 0.055f, 0.055f, 0.06f, 0.3f);
        }
        addOBox(M, R3(0.88, -0.165, 0.30), X, Y, Z, 0.06, 0.025, 0.28, 0.16f, 0.16f, 0.17f, 0.4f);   // MCP / FCU
        for (int i = 0; i < 9; i++) addOBox(M, R3(0.86, -0.135, 0.06 + 0.055 * i), X, Y, Z, 0.012, 0.006, 0.014, 0.82f, 0.82f, 0.85f, 0.4f);   // MCP buttons
        for (int i = 0; i < 4; i++) addSphere(M, R3(0.90, -0.14, 0.12 + 0.12 * i), 0.016, 0.014, 0.016, 10, 6, 0.55f, 0.55f, 0.6f, 0.6f);   // knobs
        addOBox(M, R3(0.86, -0.136, 0.62), X, Y, Z, 0.014, 0.004, 0.034, 0.10f, 0.45f, 0.18f, 0.9f);      // AP engage light bar
    }
    // screens: PFD, ND, engine/warning display, system display
    panelScreen(M, -0.16, 0.43, 0.215, 0.215);
    panelScreen(M, 0.115, 0.43, 0.215, 0.215);
    panelScreen(M, 0.385, 0.53, 0.150, 0.150);
    panelScreen(M, 0.385, 0.33, 0.150, 0.150);
    panelDial(M, -0.42, 0.40, 0.055);                                                                // standby gauges
    panelDial(M, -0.42, 0.55, 0.055);
    for (int i = 0; i < 9; i++) addOBox(M, PO(-0.50 + i * 0.125, 0.665, 0.006), Np, Up, Z, 0.006, 0.014, 0.027, 0.03f, 0.03f, 0.035f, 0.6f);   // annunciators
    for (int i = 0; i < 12; i++) addOBox(M, PO(-0.38 + i * 0.07, 0.085, 0.006), Np, Up, Z, 0.006, 0.012, 0.015, 0.16f, 0.16f, 0.18f, 0.35f);
    for (int i = 0; i < 4; i++) toggle(M, PO(-0.45 + i * 0.08, 0.17, 0.001), Np, Up, (i & 1) ? 1 : -1);
    // landing-gear lever panel
    addOBox(M, PO(0.385, 0.13, 0.004), Np, Up, Z, 0.006, 0.07, 0.05, 0.10f, 0.10f, 0.11f, 0.4f);
    // enclosure: floor, side walls with window sills, pillars, roof / overhead
    addOBox(M, R3(0.2, -0.98, 0.5), X, Y, Z, 1.8, 0.02, 1.6, 0.06f, 0.06f, 0.065f, 0.15f);
    addOBox(M, R3(0.2, -0.50, -1.62), X, Y, Z, 1.8, 0.47, 0.03, 0.12f, 0.125f, 0.135f, 0.15f);       // left wall
    addOBox(M, R3(0.2, -0.50, 2.55), X, Y, Z, 1.8, 0.47, 0.03, 0.12f, 0.125f, 0.135f, 0.15f);        // right wall
    addOBox(M, R3(0.2, -0.04, -1.50), X, Y, Z, 1.6, 0.025, 0.14, 0.07f, 0.07f, 0.075f, 0.35f);       // left sill
    addOBox(M, R3(0.2, -0.04, 2.45), X, Y, Z, 1.6, 0.025, 0.14, 0.07f, 0.07f, 0.075f, 0.35f);
    addOBox(M, R3(-0.4, 0.58, 0.5), X, Y, Z, 1.4, 0.03, 1.55, 0.13f, 0.135f, 0.145f, 0.2f);          // roof
    addOBox(M, R3(0.55, 0.62, 0.5), X, Y, Z, 0.55, 0.05, 0.5, 0.07f, 0.07f, 0.075f, 0.3f);           // overhead panel
    for (int i = 0; i < 8; i++) for (int k = 0; k < 4; k++) toggle(M, R3(0.30 + 0.09 * k, 0.58, 0.05 + 0.115 * i), V3{0, -1, 0}, X * 0.9, (i + k) & 1 ? 1 : -1);
    // pillars between the windscreen panels and the side windows
    auto pillar = [&](double dx, double dz, double lean) {
        V3 b = R3(dx, -0.06, dz), t = R3(dx + 0.10 + lean, 0.60, dz + lean * 0.2);
        addTaper(M, b, t, 0.034, 0.028, 8, 0.07f, 0.07f, 0.075f, 0.3f, true);
    };
    pillar(1.28, -0.92, 0.05); pillar(1.32, 0.52, 0.0); pillar(1.30, 1.95, -0.05); pillar(0.60, -1.42, 0.12); pillar(0.62, 2.35, -0.12);
    addTaper(M, R3(1.40, 0.55, -1.0), R3(1.40, 0.55, 2.2), 0.04, 0.04, 8, 0.07f, 0.07f, 0.075f, 0.3f, true);       // windscreen header
    // centre pedestal with thrust levers, flap and spoiler levers
    addOBox(M, R3(0.55, -0.80, 0.52), X, Y, Z, 0.55, 0.20, 0.17, 0.09f, 0.09f, 0.10f, 0.25f);
    addOBox(M, R3(0.55, -0.595, 0.52), X, Y, Z, 0.50, 0.012, 0.16, 0.11f, 0.11f, 0.12f, 0.35f);
    addOBox(M, R3(0.30, -0.585, 0.52), X, Y, Z, 0.10, 0.003, 0.15, 0.04f, 0.04f, 0.05f, 0.3f);
    for (int i = 0; i < 8; i++) addOBox(M, R3(0.62 + 0.05 * (i / 4), -0.58, 0.40 + 0.06 * (i % 4)), X, Y, Z, 0.012, 0.005, 0.012, 0.3f, 0.3f, 0.32f, 0.3f);
    // lever stalks that stay static: flap lever (hotspot 7) and speed-brake lever (hotspot 8)
    addTaper(M, R3(0.78, -0.59, 0.60), R3(0.78, -0.43, 0.60), 0.011, 0.011, 8, 0.4f, 0.4f, 0.42f, 0.5f, true);
    addSphere(M, R3(0.78, -0.42, 0.60), 0.026, 0.022, 0.026, 10, 6, 0.18f, 0.18f, 0.20f, 0.5f);
    addTaper(M, R3(0.78, -0.59, 0.46), R3(0.74, -0.45, 0.46), 0.011, 0.011, 8, 0.4f, 0.4f, 0.42f, 0.5f, true);
    addSphere(M, R3(0.74, -0.44, 0.46), 0.026, 0.020, 0.030, 10, 6, 0.75f, 0.15f, 0.10f, 0.5f);
    // thrust levers (mThrottle, translated along +x by the throttle position)
    {
        Mesh& T = mThrottle;
        int n = AT->nEng;
        for (int i = 0; i < n; i++) {
            double z = E.z + 0.52 - 0.085 * (n - 1) * 0.5 + 0.085 * i;
            addTaper(T, V3{THR0.x, E.y - 0.59, z}, V3{THR0.x - 0.02, E.y - 0.40, z}, 0.013, 0.011, 8, 0.12f, 0.12f, 0.13f, 0.5f, true);
            addOBox(T, V3{THR0.x - 0.03, E.y - 0.385, z}, X, Y, Z, 0.045, 0.020, 0.024, 0.14f, 0.14f, 0.15f, 0.55f);
            addOBox(T, V3{THR0.x - 0.03, E.y - 0.363, z}, X, Y, Z, 0.040, 0.004, 0.020, 0.55f, 0.55f, 0.58f, 0.6f);
        }
    }
    // gear lever
    {
        Mesh& G = mGearHandle;
        V3 b = PO(0.385, 0.155, 0.004);
        addTaper(G, b, b + Np * 0.04, 0.008, 0.008, 8, 0.4f, 0.4f, 0.42f, 0.5f, true);
        addSphere(G, b + Np * 0.052, 0.020, 0.020, 0.020, 10, 6, 0.85f, 0.85f, 0.88f, 0.6f);
    }
    // sidestick (A320) or control wheel (Boeing)
    {
        Mesh& S = mStick;
        if (kind == 0) {
            V3 p = PST;                                                                                // hinge on the left console
            addOBox(M, V3{p.x - 0.02, p.y - 0.10, p.z}, X, Y, Z, 0.16, 0.05, 0.10, 0.08f, 0.08f, 0.09f, 0.25f);
            addTaper(S, p, p + V3{-0.03, 0.12, 0}, 0.020, 0.016, 10, 0.10f, 0.10f, 0.11f, 0.5f, true);
            addOBox(S, p + V3{-0.035, 0.19, 0}, X, Y, Z, 0.032, 0.075, 0.026, 0.07f, 0.07f, 0.08f, 0.6f);
            addSphere(S, p + V3{-0.01, 0.27, 0}, 0.03, 0.018, 0.026, 10, 6, 0.08f, 0.08f, 0.09f, 0.6f);
            addOBox(S, p + V3{0.01, 0.22, 0}, X, Y, Z, 0.010, 0.010, 0.012, 0.8f, 0.1f, 0.1f, 0.5f);         // red pb
        } else {
            V3 p = PST;                                                                                // wheel centre
            addTaper(S, p + V3{0.05, -0.30, 0}, p + V3{0.0, 0.0, 0}, 0.030, 0.026, 10, 0.10f, 0.10f, 0.11f, 0.5f, true);   // column stub
            const int N = 16;
            for (int i = 0; i < N; i++) {
                double a0 = 2 * PI * i / N, a1 = 2 * PI * (i + 1) / N;
                V3 q0 = p + V3{0, 0.17 * sin(a0), 0.17 * cos(a0)}, q1 = p + V3{0, 0.17 * sin(a1), 0.17 * cos(a1)};
                addCyl(S, q0, q1, 0.016, 7, 0.08f, 0.08f, 0.09f, false);
            }
            addTaper(S, p + V3{0, 0, -0.17}, p + V3{0, 0, 0.17}, 0.012, 0.012, 8, 0.1f, 0.1f, 0.11f, 0.5f, true);
            addTaper(S, p + V3{0, 0, 0}, p + V3{0, 0.17, 0}, 0.012, 0.012, 8, 0.1f, 0.1f, 0.11f, 0.5f, true);
            addSphere(S, p, 0.045, 0.045, 0.045, 12, 8, 0.12f, 0.12f, 0.13f, 0.6f);
        }
    }
    // captain's seat back / headrest hints (visible when looking aside)
    addOBox(M, R3(-0.55, -0.35, 0.0), X, Y, Z, 0.06, 0.45, 0.25, 0.10f, 0.10f, 0.12f, 0.2f);
}


// ============================ GL SHADERS =============================
// (GLSL ES 1.00).  Linear-light shading, ACES tonemap, analytic sky, height fog,
// procedural terrain with towns + cloud shadows, camouflaged F-15 / interior / glass shader.
static const char* FS_COMMON = R"GLSL(
precision highp float;
uniform vec3 u_sun; uniform vec3 u_cam; uniform float u_time;
const vec3 SUNC = vec3(3.1, 2.85, 2.55);
float hash(vec2 p){ p = mod(p, 1024.0); vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }
float vn(vec2 p){ vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y); }
float fbm(vec2 p){ float s = 0.0; float a = 0.5; for (int i = 0; i < 4; i++) { s += a * vn(p); p = p * 2.03 + vec2(17.1, 9.7); a *= 0.5; } return s / 0.9375; }
vec3 skyBase(vec3 d){
  float t = clamp(d.y, 0.0, 1.0);
  float sd = max(dot(d, u_sun), 0.0);
  vec3 hor = vec3(0.50, 0.64, 0.84);
  vec3 mid = vec3(0.14, 0.32, 0.70);
  vec3 zen = vec3(0.045, 0.13, 0.40);
  vec3 c = mix(hor, mid, smoothstep(0.0, 0.30, t));
  c = mix(c, zen, smoothstep(0.18, 0.95, t));
  c += vec3(1.0, 0.72, 0.42) * pow(sd, 5.0) * 0.10 * (1.0 - 0.5 * t);
  c += vec3(1.0, 0.85, 0.60) * pow(sd, 48.0) * 0.35;
  return c;
}
vec3 skyFull(vec3 d){
  vec3 c = skyBase(d); float sd = dot(d, u_sun);
  c += vec3(1.0, 0.92, 0.75) * pow(max(sd, 0.0), 900.0) * 6.0;
  c += vec3(30.0, 27.0, 22.0) * smoothstep(0.99965, 0.99985, sd);
  return c;
}
vec3 tonemap(vec3 x){ x *= 0.85; vec3 a = x * (2.51 * x + 0.03); vec3 b = x * (2.43 * x + 0.59) + 0.14; return pow(clamp(a / b, 0.0, 1.0), vec3(0.4545)); }
vec3 applyFog(vec3 col, vec3 rel){
  float dist = length(rel); vec3 d = rel / max(dist, 0.001);
  float alt = max(u_cam.y + rel.y * 0.5, 0.0);
  float dens = 0.00011 * exp(-alt / 2500.0) + 0.00005 * exp(-alt / 320.0);      // haze + low valley mist
  float f = 1.0 - exp(-dist * dens);
  vec3 fc = skyBase(normalize(vec3(d.x, 0.02 + max(d.y, 0.0) * 0.25, d.z)));
  float sd = max(dot(d, u_sun), 0.0);
  fc += vec3(1.0, 0.78, 0.5) * (pow(sd, 5.0) * 0.20 + pow(sd, 24.0) * 0.35);       // forward-scattered sunlight in the air
  return col * (1.0 - f) + fc * f;
}
)GLSL";
static const char* VS_SKY = R"GLSL(
attribute vec2 a_p; uniform vec3 u_R; uniform vec3 u_U; uniform vec3 u_F; uniform vec2 u_k; uniform float u_sh; varying vec3 v_dir;
void main(){ v_dir = u_F + u_R * (a_p.x * u_k.x) + u_U * ((a_p.y - u_sh) * u_k.y); gl_Position = vec4(a_p, 0.999, 1.0); }
)GLSL";
static const char* FS_SKY = R"GLSL(
varying vec3 v_dir;
void main(){
  vec3 d = normalize(v_dir); vec3 c = skyFull(d);
  if (d.y > 0.02) {
    vec2 cp = (u_cam.xz + d.xz * (3200.0 / d.y)) * 0.00035 + vec2(u_time * 0.003, u_time * 0.0015);
    float cv = fbm(cp * vec2(1.0, 1.3));
    float cov = smoothstep(0.52, 0.78, cv);
    float ch = smoothstep(0.02, 0.16, d.y);
    vec2 sd2 = normalize(u_sun.xz + vec2(0.001));
    float cv2 = fbm(cp * vec2(1.0, 1.3) + sd2 * 0.02);
    float shade = clamp(0.55 + (cv - cv2) * 14.0, 0.0, 1.0);
    vec3 cc = mix(vec3(0.55, 0.60, 0.72), vec3(1.7, 1.6, 1.45), shade);
    c = mix(c, cc, cov * ch * 0.85);
  }
  gl_FragColor = vec4(tonemap(c), 1.0);
}
)GLSL";
static const char* VS_TER = R"GLSL(
attribute vec3 a_pos; attribute vec3 a_n; uniform mat4 u_VP; uniform vec3 u_off;
varying vec3 v_rel; varying vec3 v_n; varying float v_h;
void main(){ v_rel = a_pos + u_off; v_n = a_n; v_h = a_pos.y; gl_Position = u_VP * vec4(v_rel, 1.0); }
)GLSL";
static const char* FS_TER = R"GLSL(
varying vec3 v_rel; varying vec3 v_n; varying float v_h;
uniform vec4 u_shA; uniform vec4 u_shB; uniform vec4 u_town[4]; uniform float u_q;
float wave(vec2 q){ float t = u_time; return vn(q * 0.16 + vec2(t * 0.30, t * 0.17)) * 0.55 + vn(q * 0.47 + vec2(-t * 0.38, t * 0.29)) * 0.30 + vn(q * 1.3 + vec2(t * 0.6, -t * 0.5)) * 0.15; }
float lineM(float x, float w, float aa){ return 1.0 - smoothstep(w, w + aa, abs(x)); }
float boxM(vec2 p, vec2 lo, vec2 hi, float aa){ vec2 a = smoothstep(lo - aa, lo + aa, p); vec2 b = 1.0 - smoothstep(hi - aa, hi + aa, p); return a.x * a.y * b.x * b.y; }
float airfield(vec2 p, float aa, out vec3 alb){
  float nz = vn(p * 0.35) * 0.6 + vn(p * 2.7) * 0.4;
  vec3 asph = vec3(0.040, 0.041, 0.045) * (0.8 + 0.5 * nz);
  vec3 conc = vec3(0.20, 0.195, 0.18) * (0.85 + 0.3 * nz);
  float rw = boxM(p, vec2(0.0, -30.0), vec2(3500.0, 30.0), aa);
  float sh = boxM(p, vec2(-8.0, -35.0), vec2(3508.0, 35.0), aa);
  float tw = boxM(p, vec2(-30.0, 66.0), vec2(3530.0, 74.0), aa);
  float cn = max(boxM(p, vec2(36.0, 30.0), vec2(48.0, 66.0), aa), boxM(p, vec2(3452.0, 30.0), vec2(3464.0, 66.0), aa));
  float ap = boxM(p, vec2(240.0, 74.0), vec2(640.0, 150.0), aa);
  float paved = max(max(sh, tw), max(cn, ap));
  alb = mix(asph * 1.25, conc, ap);
  alb = mix(alb, asph, rw);
  // tyre rubber near touchdown zones
  float xp = min(p.x, 3500.0 - p.x);
  float rub = boxM(vec2(xp, abs(p.y)), vec2(90.0, 1.8), vec2(260.0, 4.2), aa * 2.0) * (0.4 + 0.6 * vn(p * vec2(0.8, 3.0)));
  alb *= 1.0 - 0.45 * rub * rw;
  // white markings
  vec3 white = vec3(0.62, 0.62, 0.60);
  float m = 0.0;
  m = max(m, lineM(p.y, 0.45, aa) * step(30.0, p.x) * step(p.x, 3470.0) * step(mod(p.x - 30.0, 48.0), 28.0));
  m = max(m, lineM(abs(p.y) - 28.5, 0.30, aa) * step(0.0, p.x) * step(p.x, 3500.0));
  float thr = step(6.0, xp) * step(xp, 36.0) * step(2.0, abs(p.y)) * step(abs(p.y), 18.0) * step(mod(abs(p.y), 3.0), 1.7);
  m = max(m, thr * rw);
  m = max(m, boxM(vec2(xp, abs(p.y)), vec2(300.0, 8.0), vec2(360.0, 11.5), aa));
  m = max(m, boxM(vec2(xp, abs(p.y)), vec2(150.0, 5.2), vec2(172.0, 7.0), aa));
  m = max(m, boxM(vec2(xp, abs(p.y)), vec2(150.0, 9.5), vec2(172.0, 11.3), aa));
  m = max(m, boxM(vec2(xp, abs(p.y)), vec2(220.0, 5.2), vec2(242.0, 7.0), aa));
  m = max(m, boxM(vec2(xp, abs(p.y)), vec2(220.0, 9.5), vec2(242.0, 11.3), aa));
  alb = mix(alb, white * (0.8 + 0.3 * nz), m * rw * 0.92);
  // yellow taxi lines
  vec3 yel = vec3(0.60, 0.42, 0.03);
  float yl = lineM(p.y - 70.0, 0.20, aa) * step(-30.0, p.x) * step(p.x, 3530.0);
  yl = max(yl, max(lineM(p.x - 42.0, 0.20, aa) * step(30.0, p.y) * step(p.y, 70.0), lineM(p.x - 3458.0, 0.20, aa) * step(30.0, p.y) * step(p.y, 70.0)));
  alb = mix(alb, yel, yl * (1.0 - ap) * 0.9);
  // concrete joints on apron
  vec2 jf = abs(fract(p / 20.0) - 0.5);
  alb *= 1.0 - 0.35 * ap * smoothstep(0.49 - aa * 0.05, 0.5, max(jf.x, jf.y));
  return max(rw, paved);
}
vec4 trees(vec2 p, float fm){
  vec2 cp = p / 8.0; vec2 ci = floor(cp); vec2 cf = fract(cp);
  float best = 1e3; vec2 bc = vec2(0.0); float bh = 0.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 o = vec2(float(i), float(j)); vec2 id = ci + o;
      float h0 = hash(id);
      if (h0 < fm) {
        float h1 = hash(id + vec2(5.3, 1.7)); float h2 = hash(id + vec2(9.1, 3.3));
        vec2 c = o + vec2(0.25 + 0.5 * h1, 0.25 + 0.5 * h2);
        float r = 0.44 + 0.22 * hash(id + vec2(2.2, 8.8));
        float d = length(cf - c) / r;
        if (d < best) { best = d; bc = (cf - c) / r; bh = h1; }
      }
    }
  }
  if (best >= 1.0) return vec4(0.0);
  float yv = sqrt(1.0 - best * best);
  vec3 tn = normalize(vec3(bc.x * 0.8, yv + 0.35, bc.y * 0.8));
  float l = max(dot(tn, u_sun), 0.0);
  float leaf = vn(p * 3.1) * 0.6 + vn(p * 8.3) * 0.4;
  vec3 base = mix(vec3(0.016, 0.045, 0.016), vec3(0.075, 0.150, 0.030), leaf * 0.6 + bh * 0.5);
  base = mix(base, vec3(0.10, 0.13, 0.025), smoothstep(0.82, 1.0, bh) * 0.7);
  vec3 c = base * (vec3(0.30, 0.38, 0.55) * (0.6 + 0.4 * tn.y) + SUNC * l * 0.8) * (0.62 + 0.38 * yv) * (0.85 + 0.3 * bh);
  return vec4(c, 1.0 - smoothstep(0.85, 1.0, best));
}
void main(){
  float dist = length(v_rel); vec3 dir = v_rel / dist; vec3 wp = v_rel + u_cam;
  vec3 N = normalize(v_n);
  float lod = smoothstep(600.0, 3500.0, dist);
  float h = v_h;
  if (h < 0.0) {                                   // ---------- water ----------
    float sw = dist;
    if (dir.y < -0.001 && u_cam.y > 0.0) sw = min(u_cam.y / (-dir.y), dist);
    vec3 wpw = u_cam + dir * sw;
    vec2 q = wpw.xz; float e = 0.35; float k = 0.55 * (1.0 - lod * 0.9);
    float w0 = wave(q);
    vec3 wn = normalize(vec3(-(wave(q + vec2(e, 0.0)) - w0) / e * k, 1.0, -(wave(q + vec2(0.0, e)) - w0) / e * k));
    vec3 Rf = reflect(dir, wn); Rf.y = abs(Rf.y);
    float cosv = clamp(dot(wn, -dir), 0.0, 1.0);
    float F = 0.02 + 0.98 * pow(1.0 - cosv, 5.0);
    vec3 refl = skyBase(Rf) + vec3(9.0, 8.0, 6.5) * pow(max(dot(Rf, u_sun), 0.0), 900.0) + vec3(0.6, 0.5, 0.4) * pow(max(dot(Rf, u_sun), 0.0), 60.0);
    float depth = -h;
    float absorb = 1.0 - exp(-depth * 0.18);
    float sunL = max(u_sun.y, 0.1) * 1.6;
    vec3 bed = vec3(0.12, 0.10, 0.07) * (0.5 + vn(wp.xz * 0.3)) * exp(-depth * 0.5);
    vec3 refr = mix(bed + vec3(0.04, 0.20, 0.17) * 0.3, vec3(0.012, 0.06, 0.075), absorb) * sunL;
    vec3 col = mix(refr, refl, F);
    float fo = (1.0 - smoothstep(0.0, 0.5, depth)) * (0.35 + 0.65 * smoothstep(0.3, 0.8, vn(wpw.xz * 0.12 + vec2(u_time * 0.05, 0.0))));
    col = mix(col, vec3(0.85), fo * 0.55 * (1.0 - lod));
    col = applyFog(col, v_rel);
    gl_FragColor = vec4(tonemap(col), 1.0); return;
  }
  float slope = 1.0 - N.y;
  float tm = 0.0; vec2 tp = vec2(0.0);
  for (int i = 0; i < 4; i++) { vec2 dd = wp.xz - u_town[i].xy; float m = 1.0 - smoothstep(u_town[i].z * 0.78, u_town[i].z * 0.98, length(dd)); if (m > tm) { tm = m; tp = dd; } }
  float n1 = fbm(wp.xz * 0.0035 + vec2(3.1, 7.7));
  float n2 = vn(wp.xz * 0.0018 + vec2(5.0, 9.0));
  float micro = vn(wp.xz * 1.1) * 0.55 + vn(wp.xz * 4.3) * 0.45;
  float nearD = 1.0 - smoothstep(30.0, 450.0, dist);
  float fine = vn(wp.xz * 13.0) * 0.5 + vn(wp.xz * 41.0) * 0.3 + vn(wp.xz * 120.0) * 0.2;      // grass-scale detail close up
  micro = mix(micro, micro * (0.55 + 0.9 * fine), nearD);
  vec3 alb = mix(vec3(0.040, 0.078, 0.016), vec3(0.092, 0.140, 0.032), smoothstep(0.25, 0.75, n1)) * (0.70 + 0.6 * micro);
  alb = mix(alb, vec3(0.10, 0.11, 0.035), vn(wp.xz * 0.05) * 0.30);
  alb = mix(alb, vec3(0.15, 0.125, 0.055), smoothstep(0.60, 0.80, vn(wp.xz * 0.011 + 8.0)) * 0.7);
  float ad = length(vec2(max(max(-wp.x, wp.x - 3500.0), 0.0), wp.z));
  float mow = 1.0 - smoothstep(120.0, 260.0, ad);
  float stripe = step(0.5, fract(wp.z / 18.0));
  alb = mix(alb, mix(vec3(0.060, 0.120, 0.020), vec3(0.075, 0.150, 0.026), stripe) * (0.85 + 0.3 * micro), mow);
  float farm = smoothstep(0.52, 0.60, n2) * (1.0 - smoothstep(0.03, 0.10, slope)) * (1.0 - smoothstep(60.0, 160.0, h)) * (1.0 - mow) * (1.0 - tm);
  if (farm > 0.0) {
    vec2 fs = vec2(150.0, 100.0); vec2 fc = floor(wp.xz / fs); float fh = hash(fc);
    vec3 crop = mix(vec3(0.07, 0.14, 0.03), vec3(0.30, 0.24, 0.07), step(0.25, fh));
    crop = mix(crop, vec3(0.13, 0.085, 0.045), step(0.5, fh));
    crop = mix(crop, vec3(0.035, 0.085, 0.022), step(0.75, fh));
    float ang = hash(fc + 3.0) * 3.14159; vec2 rd = vec2(cos(ang), sin(ang));
    float rows = 0.5 + 0.5 * sin(dot(wp.xz, rd) * 3.1);
    crop *= 0.82 + 0.3 * rows * (1.0 - smoothstep(150.0, 700.0, dist));
    vec2 ff = fract(wp.xz / fs); float edge = min(min(ff.x, 1.0 - ff.x) * fs.x, min(ff.y, 1.0 - ff.y) * fs.y);
    crop *= 0.55 + 0.45 * smoothstep(0.0, 2.5, edge);
    alb = mix(alb, crop, farm);
  }
  float fm = smoothstep(0.54, 0.70, fbm(wp.xz * 0.0016 + vec2(40.0, 11.0))) * (1.0 - smoothstep(0.18, 0.40, slope)) * (1.0 - smoothstep(420.0, 620.0, h)) * (1.0 - farm) * (1.0 - mow) * (1.0 - tm);
  float rock = max(smoothstep(0.18, 0.40, slope), smoothstep(380.0, 700.0, h + n1 * 160.0));
  alb = mix(alb, vec3(0.035, 0.060, 0.016), fm * 0.55);
  alb = mix(alb, vec3(0.050, 0.095, 0.022), fm * smoothstep(1200.0, 2500.0, dist));
  float strata = 0.82 + 0.36 * vn(vec2(h * 0.06 + wp.x * 0.004, wp.z * 0.004 + h * 0.01)) + 0.12 * (vn(wp.xz * 0.15 + h * 0.2) - 0.5);
  alb = mix(alb, mix(vec3(0.11, 0.095, 0.08), vec3(0.20, 0.18, 0.16), micro) * strata, rock);
  float snow = smoothstep(750.0, 950.0, h + n1 * 140.0) * (1.0 - smoothstep(0.25, 0.55, slope));
  alb = mix(alb, vec3(0.85, 0.88, 0.92), snow);
  float sand = 1.0 - smoothstep(0.0, 3.5, h + micro * 1.2);
  alb = mix(alb, vec3(0.28, 0.24, 0.16) * (0.8 + 0.4 * micro), sand * (1.0 - snow));
  float aa = max(dist * 0.0012, 0.02);
  vec3 aalb; float pm = airfield(wp.xz, aa, aalb);
  alb = mix(alb, aalb, pm);
  if (tm > 0.001) {
    vec2 sg = abs(fract(tp / 48.0 + 0.5) - 0.5) * 48.0;
    float rd = min(sg.x, sg.y);
    vec3 lawn = vec3(0.075, 0.125, 0.032) * (0.8 + 0.4 * micro);
    vec3 road = vec3(0.045, 0.045, 0.05) * (0.8 + 0.3 * micro);
    float aa2 = aa * 2.0;
    vec3 ta = mix(lawn, vec3(0.22, 0.21, 0.19), 1.0 - smoothstep(3.2, 3.6 + aa2, rd));
    ta = mix(ta, road, 1.0 - smoothstep(2.6, 2.9 + aa2, rd));
    float dsh = (sg.y < sg.x ? step(0.5, fract(tp.x / 6.0)) : step(0.5, fract(tp.y / 6.0))) * (1.0 - smoothstep(0.12, 0.17 + aa2, rd));
    ta = mix(ta, vec3(0.5, 0.42, 0.12), dsh * 0.8);
    alb = mix(alb, ta, tm);
  }
  float spec = pm * 0.25 + snow * 0.2;
  vec3 dn = vec3(vn(wp.xz * 1.3 + vec2(0.37, 0.0)) - vn(wp.xz * 1.3), 0.0, vn(wp.xz * 1.3 + vec2(0.0, 0.37)) - vn(wp.xz * 1.3)) * 0.8;
  vec3 mb = vec3(vn(wp.xz * 0.05 + vec2(0.9, 0.0)) - vn(wp.xz * 0.05), 0.0, vn(wp.xz * 0.05 + vec2(0.0, 0.9)) - vn(wp.xz * 0.05)) * 1.2;
  vec3 rg = vec3(vn(wp.zy * vec2(0.07, 0.11) + 3.0) - 0.5, 0.0, vn(wp.xy * vec2(0.07, 0.11)) - 0.5) * 1.6;
  N = normalize(N + dn * (1.0 - lod) * (1.0 - pm) * 0.6 + mb * (1.0 - smoothstep(1500.0, 7000.0, dist)) * (1.0 - pm) * 0.45 + rg * rock * (1.0 - lod * 0.6));
  float ndl = max(dot(N, u_sun), 0.0);
  float shv = 1.0;
  if (u_shB.y > 0.0) {
    vec2 qd = wp.xz - u_shA.xy; float al = dot(qd, u_shA.zw); float cr = dot(qd, vec2(-u_shA.w, u_shA.z));
    float bl = clamp(0.08 + u_shB.x * 0.012, 0.05, 0.9);
    float body = 1.0 - smoothstep(1.0 - bl, 1.0 + bl, length(vec2(al / 9.0, cr / 1.5)));
    float wing = 1.0 - smoothstep(1.0 - bl, 1.0 + bl, length(vec2((al + 1.5) / 2.6, cr / 6.4)));
    float tail = 1.0 - smoothstep(1.0 - bl, 1.0 + bl, length(vec2((al + 6.0) / 1.5, cr / 4.0)));
    shv = 1.0 - 0.85 * max(body, max(wing, tail)) * u_shB.y;
  }
  if (u_q < 0.5) {
    vec2 cq = (wp.xz + u_sun.xz * ((3200.0 - wp.y) / max(u_sun.y, 0.2))) * 0.00035 + vec2(u_time * 0.003, u_time * 0.0015);
    shv *= 1.0 - 0.55 * smoothstep(0.52, 0.78, fbm(cq * vec2(1.0, 1.3))) * (1.0 - lod * 0.3);
  }
  vec3 amb = mix(vec3(0.07, 0.06, 0.045), vec3(0.16, 0.22, 0.36), N.y * 0.5 + 0.5);
  vec3 V = -dir; vec3 H = normalize(u_sun + V);
  vec3 col = alb * (SUNC * ndl * shv + amb) + SUNC * pow(max(dot(N, H), 0.0), 40.0) * spec * 0.2 * shv;
  if (fm > 0.01 && dist < 2500.0 && rock < 0.5 && u_q < 2.5) {
    float tf = 1.0 - smoothstep(1200.0, 2500.0, dist);
    if (u_q < 1.5) { vec4 t2 = trees(wp.xz * 1.37 + vec2(31.0, 17.0), fm);
    col = mix(col, t2.rgb * 0.75 * (0.4 + 0.6 * shv), t2.a * tf); }
    vec4 t = trees(wp.xz, fm);
    col = mix(col, t.rgb * (0.4 + 0.6 * shv), t.a * tf);
  }
  col = applyFog(col, v_rel);
  gl_FragColor = vec4(tonemap(col), 1.0);
}
)GLSL";
static const char* VS_OBJ = R"GLSL(
attribute vec3 a_pos; attribute vec3 a_n; attribute vec4 a_c;
uniform mat4 u_VP; uniform mat3 u_rot; uniform vec3 u_off;
varying vec3 v_rel; varying vec3 v_n; varying vec4 v_c; varying vec3 v_lp;
void main(){ v_rel = u_rot * a_pos + u_off; v_n = u_rot * a_n; v_c = a_c; v_lp = a_pos; gl_Position = u_VP * vec4(v_rel, 1.0); }
)GLSL";
static const char* FS_OBJ = R"GLSL(
varying vec3 v_rel; varying vec3 v_n; varying vec4 v_c; varying vec3 v_lp;
uniform float u_int; uniform float u_glass;
void main(){
  float dist = length(v_rel); vec3 V = -v_rel / dist; vec3 N = normalize(v_n);
  if (dot(N, V) < 0.0) N = -N;
  vec3 lp = v_lp;
  if (u_glass > 0.5) {                               // canopy / HUD glass (alpha-blended)
    vec3 R = reflect(-V, N);
    float fr = 0.03 + 0.97 * pow(1.0 - max(dot(N, V), 0.0), 4.0);
    float dirt = vn(lp.xz * 6.0 + lp.y * 3.0) * 0.6 + vn(lp.xz * 21.0) * 0.4;
    vec3 env = skyBase(vec3(R.x, abs(R.y) * 0.6 + 0.15, R.z)) * 0.55 + vec3(2.2, 2.0, 1.7) * pow(max(dot(R, u_sun), 0.0), 140.0);
    float a = clamp(0.03 + fr * 0.78 + dirt * 0.04, 0.0, 0.9);
    gl_FragColor = vec4(tonemap(env * 0.6 + vec3(0.012, 0.03, 0.035)), a); return;
  }
  if (v_c.a > 1.5) { gl_FragColor = vec4(tonemap(pow(v_c.rgb, vec3(2.2)) * 2.6), 1.0); return; }   // lamps
  vec3 alb = pow(v_c.rgb, vec3(2.2)); float spec = v_c.a;
  float paint = 1.0 - smoothstep(0.015, 0.045, length(v_c.rgb - vec3(0.500, 0.540, 0.585)));
  float white = max(smoothstep(0.55, 0.85, min(v_c.r, min(v_c.g, v_c.b))), paint);
  if (paint > 0.01 && u_int < 0.5) {                  // Air Superiority Gray camouflage
    float cm = fbm(vec2(lp.x * 0.30 + lp.y * 0.55, lp.z * 0.36 + 7.0));
    float cm2 = vn(vec2(lp.x * 1.3, lp.z * 1.7 + lp.y));
    vec3 pc = mix(vec3(0.60, 0.645, 0.69), vec3(0.405, 0.445, 0.50), smoothstep(0.46, 0.54, cm + (cm2 - 0.5) * 0.05));
    alb = mix(alb, pow(pc, vec3(2.2)), paint);
    // weathering: sooty exhaust area, airflow streaks, panel dirt, fin tail band
    float soot = smoothstep(-5.5, -9.5, lp.x) * (0.55 + 0.45 * vn(lp.xz * 2.5 + lp.y));
    alb *= 1.0 - 0.55 * soot * paint;
    float stk = vn(vec2(lp.x * 0.55, lp.z * 11.0 + lp.y * 7.0));
    alb *= 1.0 - 0.14 * smoothstep(0.55, 0.9, stk) * paint;
    float riv = step(0.93, fract(lp.x * 4.0)) * step(0.4, vn(vec2(lp.x * 3.0, lp.z * 3.0 + lp.y * 3.0)));
    alb *= 1.0 - 0.10 * riv * paint;
    if (abs(lp.z) > 1.7 && lp.y > 1.2 && lp.x < -3.2 && lp.x > -8.0) {
      float band = step(2.55, lp.y) * step(lp.y, 2.95);
      float chk = step(0.5, fract(lp.x * 1.25)) ;
      alb = mix(alb, mix(vec3(0.01, 0.015, 0.04), vec3(0.55, 0.5, 0.45), chk), band * 0.9);
    }
  }
  if (u_int > 0.5) alb = pow(clamp(v_c.rgb * 2.7 + 0.07, 0.0, 1.0), vec3(2.2));
  float pl = max(1.0 - smoothstep(0.0, 0.010, abs(fract(lp.x * 1.6) - 0.5) - 0.49 + 0.01), 1.0 - smoothstep(0.0, 0.010, abs(fract(lp.z * 1.1 + lp.y * 0.7) - 0.5) - 0.49 + 0.01));
  alb *= 1.0 - 0.22 * pl * white * (1.0 - smoothstep(25.0, 80.0, dist));
  alb *= 0.93 + 0.07 * vn(lp.xz * 9.0 + lp.y * 5.0);
  if (spec > 0.04 && spec < 0.06 && abs(N.y) < 0.4) {  // building windows
    float hz = abs(N.x) > abs(N.z) ? lp.z : lp.x;
    vec2 wf = vec2(fract(hz / 3.0), fract(lp.y / 3.1));
    float win = step(0.30, wf.x) * step(wf.x, 0.70) * step(0.40, wf.y) * step(wf.y, 0.78);
    alb = mix(alb, vec3(0.012, 0.02, 0.03), win * 0.85); spec = mix(spec, 0.9, win);
  }
  if (spec > 0.062 && spec < 0.078 && abs(N.y) < 0.55 && u_int < 0.5) {   // airliner cabin windows
    float wx = fract(lp.x / 0.53);
    float row = step(0.30, lp.y) * step(lp.y, 0.66) + step(2.62, lp.y) * step(lp.y, 3.0);
    float win = step(0.24, wx) * step(wx, 0.76) * row;
    alb = mix(alb, vec3(0.010, 0.016, 0.024), win * 0.92); spec = mix(0.30, 0.9, win);
  }
  float ndl = max(dot(N, u_sun), 0.0);
  float wrp = clamp((dot(N, u_sun) + 0.3) / 1.3, 0.0, 1.0);
  vec3 amb, dir;
  if (u_int > 0.5) { amb = vec3(0.50, 0.54, 0.62) * (0.55 + 0.45 * N.y); dir = SUNC * ndl * 0.55; }
  else { float ao = 0.62 + 0.38 * clamp(N.y * 0.5 + 0.5, 0.0, 1.0); amb = mix(vec3(0.10, 0.09, 0.07), vec3(0.20, 0.27, 0.44), N.y * 0.5 + 0.5) * ao; dir = SUNC * (ndl * 0.8 + wrp * wrp * 0.2) * vec3(1.0, 0.97, 0.92); }
  vec3 H = normalize(u_sun + V);
  float gloss = mix(24.0, 220.0, spec);
  float sp = pow(max(dot(N, H), 0.0), gloss) * spec * (gloss + 8.0) / 25.0 * ndl;
  vec3 R = reflect(-V, N);
  float fr = 0.04 + 0.96 * pow(1.0 - max(dot(N, V), 0.0), 5.0);
  vec3 env = mix(vec3(0.10, 0.13, 0.08), skyBase(R), smoothstep(-0.1, 0.1, R.y));
  if (u_int > 0.5) env = mix(vec3(0.05, 0.055, 0.06), skyBase(R) * 0.6, smoothstep(0.0, 0.3, R.y));
  sp += paint * pow(max(dot(N, H), 0.0), 380.0) * 1.2 * ndl;                       // clear-coat glint on the painted skin
  vec3 col = alb * (dir + amb) + SUNC * sp * (u_int > 0.5 ? 0.25 : 1.0) + env * fr * (0.15 + spec * 1.3);
  if (u_int < 0.5) {
    float rim = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float back = clamp(-dot(V, u_sun) * 0.5 + 0.5, 0.0, 1.0);
    col += (skyBase(reflect(-V, N)) * 0.6 + SUNC * 0.12) * rim * (0.25 + 0.75 * back) * 0.25;   // rim light
    col = applyFog(col, v_rel);
  }
  gl_FragColor = vec4(tonemap(col), 1.0);
}
)GLSL";
static const char* VS_FLAT = R"GLSL(
attribute vec3 a_pos; uniform mat4 u_VP; uniform mat3 u_rot; uniform vec3 u_off;
void main(){ gl_Position = u_VP * vec4(u_rot * a_pos + u_off, 1.0); }
)GLSL";
static const char* FS_FLAT = R"GLSL(
precision mediump float; uniform vec4 u_col;
void main(){ gl_FragColor = u_col; }
)GLSL";
static const char* VS_CLOUD = R"GLSL(
attribute vec3 a_pos; attribute vec2 a_uv; attribute vec3 a_p; uniform mat4 u_VP;
varying vec3 v_rel; varying vec2 v_uv; varying vec3 v_p;
void main(){ v_rel = a_pos; v_uv = a_uv; v_p = a_p; gl_Position = u_VP * vec4(a_pos, 1.0); }
)GLSL";
static const char* FS_CLOUD = R"GLSL(
varying vec3 v_rel; varying vec2 v_uv; varying vec3 v_p;
uniform vec3 u_R; uniform vec3 u_U; uniform vec3 u_F;
void main(){
  float r = length(v_uv); if (r > 1.0) discard;
  float seed = v_p.y;
  float nz = vn(v_uv * 2.2 + seed * 13.0) * 0.6 + vn(v_uv * 5.5 + seed * 7.0) * 0.4;
  float a = 1.0 - smoothstep(0.25 + 0.35 * nz, 1.0, r);
  vec3 n = normalize(u_R * v_uv.x + u_U * v_uv.y - u_F * sqrt(max(1.0 - r * r, 0.0)));
  float ls = 0.5 + 0.5 * dot(n, u_sun);
  float lit = clamp(mix(0.45, ls, 0.6) + (nz - 0.5) * 0.30 + (v_p.x - 0.55) * 0.9, 0.0, 1.0);
  vec3 c = mix(vec3(0.09, 0.11, 0.17), vec3(1.7, 1.58, 1.38), pow(lit, 2.4));
  float sd = max(dot(normalize(v_rel), u_sun), 0.0);
  c += vec3(1.0, 0.9, 0.7) * pow(sd, 10.0) * 0.18 * (1.0 - r);
  c += vec3(2.4, 2.1, 1.6) * pow(sd, 7.0) * smoothstep(0.35, 1.0, r) * (0.3 + nz) * 0.5;   // silver lining
  c = applyFog(c, v_rel);
  gl_FragColor = vec4(tonemap(c), a * v_p.z * 0.5);
}
)GLSL";
static const char* VS_HUD = R"GLSL(
attribute vec2 a_p; attribute vec4 a_c; uniform vec2 u_scr; varying vec4 v_c;
void main(){ v_c = a_c; gl_Position = vec4(a_p.x / u_scr.x * 2.0 - 1.0, 1.0 - a_p.y / u_scr.y * 2.0, 0.0, 1.0); }
)GLSL";
static const char* FS_HUD = R"GLSL(
precision mediump float; varying vec4 v_c;
void main(){ gl_FragColor = v_c; }
)GLSL";
static const char* VS_FLAME = R"GLSL(
attribute vec3 a_pos; attribute vec4 a_c; uniform mat4 u_VP; uniform mat3 u_rot; uniform vec3 u_off; varying vec4 v_c;
void main(){ v_c = a_c; gl_Position = u_VP * vec4(u_rot * a_pos + u_off, 1.0); }
)GLSL";
static const char* FS_FLAME = R"GLSL(
precision mediump float; varying vec4 v_c;
void main(){ gl_FragColor = v_c; }
)GLSL";

// ============================ GL RENDERER ============================
static SDL_Window* win = nullptr;
static SDL_GLContext glctx = nullptr;
static double Wd = 1280, Hd = 720, FOC = 700;
static const double NEARP = 0.25, FARP = 40000.0;
struct Cam { V3 pos, R, U, F; };
static Cam cam;
static bool g_cockpit = false;
static float g_VP[16];
static float g_time = 0;

struct Prog { GLuint id = 0; };
static Prog pSky, pTer, pObj, pFlat, pCloud, pHud, pFlame;
static int g_quality = 0;
static double g_shiftY = 0;                 // lens shift (cockpit view)
static GLuint vboTmp = 0;
static GLuint vboCloud = 0;

static GLuint compileSh(GLenum type, const char* a, const char* b) {
    GLuint s = glCreateShader(type);
    const char* src[2] = {a, b};
    glShaderSource(s, 2, src, nullptr);
    glCompileShader(s);
    GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[2048]; glGetShaderInfoLog(s, sizeof log, nullptr, log); SDL_Log("SHADER ERROR: %s", log); }
    return s;
}
static GLuint makeProg(const char* vs, const char* fs, bool common, const char* const* attrs, int na) {
    GLuint v = compileSh(GL_VERTEX_SHADER, "", vs);
    GLuint f = compileSh(GL_FRAGMENT_SHADER, common ? FS_COMMON : "", fs);
    GLuint p = glCreateProgram();
    glAttachShader(p, v); glAttachShader(p, f);
    for (int i = 0; i < na; i++) glBindAttribLocation(p, i, attrs[i]);
    glLinkProgram(p);
    GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char log[2048]; glGetProgramInfoLog(p, sizeof log, nullptr, log); SDL_Log("LINK ERROR: %s", log); }
    return p;
}
static GLint UL(GLuint p, const char* n) { return glGetUniformLocation(p, n); }
static void setCommon(GLuint p) {
    glUniform3f(UL(p, "u_sun"), (float)SUN.x, (float)SUN.y, (float)SUN.z);
    glUniform3f(UL(p, "u_cam"), (float)cam.pos.x, (float)cam.pos.y, (float)cam.pos.z);
    glUniform1f(UL(p, "u_time"), g_time);
}
static void setVP(GLuint p) { glUniformMatrix4fv(UL(p, "u_VP"), 1, GL_FALSE, g_VP); }
static void buildVP() {
    double f = FOC / (Hd * 0.5), asp = Wd / Hd;
    double A = (FARP + NEARP) / (NEARP - FARP), B = 2 * FARP * NEARP / (NEARP - FARP);
    double row[4][4] = {
        {f / asp * cam.R.x, f / asp * cam.R.y, f / asp * cam.R.z, 0},
        {f * cam.U.x + g_shiftY * cam.F.x, f * cam.U.y + g_shiftY * cam.F.y, f * cam.U.z + g_shiftY * cam.F.z, 0},
        {-A * cam.F.x, -A * cam.F.y, -A * cam.F.z, B},
        {cam.F.x, cam.F.y, cam.F.z, 0}};
    for (int c = 0; c < 4; c++) for (int r = 0; r < 4; r++) g_VP[c * 4 + r] = (float)row[r][c];
}
static void rotMat(Q q, float* m) {
    V3 a = qrot(q, V3{1, 0, 0}), b = qrot(q, V3{0, 1, 0}), c = qrot(q, V3{0, 0, 1});
    m[0] = (float)a.x; m[1] = (float)a.y; m[2] = (float)a.z;
    m[3] = (float)b.x; m[4] = (float)b.y; m[5] = (float)b.z;
    m[6] = (float)c.x; m[7] = (float)c.y; m[8] = (float)c.z;
}
static const float IDENT3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};

// ---------------- sky ----------------
static GLuint vboQuad = 0;
static void drawSky() {
    glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glDisable(GL_BLEND);
    glUseProgram(pSky.id); setCommon(pSky.id);
    GLuint p = pSky.id;
    double f = FOC / (Hd * 0.5), asp = Wd / Hd;
    glUniform3f(UL(p, "u_R"), (float)cam.R.x, (float)cam.R.y, (float)cam.R.z);
    glUniform3f(UL(p, "u_U"), (float)cam.U.x, (float)cam.U.y, (float)cam.U.z);
    glUniform3f(UL(p, "u_F"), (float)cam.F.x, (float)cam.F.y, (float)cam.F.z);
    glUniform2f(UL(p, "u_k"), (float)(asp / f), (float)(1.0 / f));
    glUniform1f(UL(p, "u_sh"), (float)g_shiftY);
    glBindBuffer(GL_ARRAY_BUFFER, vboQuad);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, 0);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisableVertexAttribArray(0);
}

// ---------------- terrain rings ----------------
struct Ring {
    double cs; int N, H; long ci, cj; bool valid;
    GLuint vbo, ibo; int icount;
    std::vector<float> hg, vt;
};
static Ring rings[RING_COUNT];
static void ringInit() {
    for (int k = 0; k < RING_COUNT; k++) {
        Ring& R = rings[k];
        R.cs = RING_CS0 * pow(RING_MUL, k); R.H = RING_HALF; R.N = 2 * RING_HALF; R.valid = false; R.ci = R.cj = 0;
        int N = R.N;
        R.hg.assign((N + 3) * (N + 3), 0.f); R.vt.assign((N + 1) * (N + 1) * 6, 0.f);
        double innerExt = k > 0 ? rings[k - 1].H * rings[k - 1].cs : 0;
        double margin = k > 0 ? 4 * rings[k - 1].cs + 4 * R.cs + R.cs : 0;
        std::vector<unsigned short> idx;
        for (int j = 0; j < N; j++)
            for (int i = 0; i < N; i++) {
                double cx = (i - R.H + 0.5) * R.cs, cz = (j - R.H + 0.5) * R.cs;
                if (k > 0 && fmax(fabs(cx), fabs(cz)) + R.cs * 0.5 < innerExt - margin) continue;
                unsigned short a = (unsigned short)(j * (N + 1) + i), b = a + 1, c = (unsigned short)(a + N + 1), d = c + 1;
                idx.push_back(a); idx.push_back(c); idx.push_back(b);
                idx.push_back(b); idx.push_back(c); idx.push_back(d);
            }
        R.icount = (int)idx.size();
        glGenBuffers(1, &R.vbo); glGenBuffers(1, &R.ibo);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, R.ibo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * 2, idx.data(), GL_STATIC_DRAW);
    }
}
static void ringUpdate(Ring& R, double camx, double camz) {
    long ci = (long)floor(camx / R.cs), cj = (long)floor(camz / R.cs);
    if (R.valid && labs(ci - R.ci) <= 3 && labs(cj - R.cj) <= 3) return;
    int N = R.N, H = R.H, S = N + 3;
    long di = ci - R.ci, dj = cj - R.cj;
    // scrolling update: keep the height samples that are still inside the new window, evaluate the noise only for the new strip
    static std::vector<float> old; 
    bool reuse = R.valid && labs(di) < N / 2 && labs(dj) < N / 2;
    if (reuse) old = R.hg;
    R.ci = ci; R.cj = cj; R.valid = true;
    for (int j = -1; j <= N + 1; j++)
        for (int i = -1; i <= N + 1; i++) {
            int oi = i + (int)di, oj = j + (int)dj;
            if (reuse && oi >= -1 && oi <= N + 1 && oj >= -1 && oj <= N + 1) R.hg[(j + 1) * S + (i + 1)] = old[(oj + 1) * S + (oi + 1)];
            else R.hg[(j + 1) * S + (i + 1)] = (float)terrainRaw((ci - H + i) * R.cs, (cj - H + j) * R.cs);
        }
    for (int j = 0; j <= N; j++)
        for (int i = 0; i <= N; i++) {
            double dhdx = (R.hg[(j + 1) * S + (i + 2)] - R.hg[(j + 1) * S + i]) / (2 * R.cs);
            double dhdz = (R.hg[(j + 2) * S + (i + 1)] - R.hg[j * S + (i + 1)]) / (2 * R.cs);
            V3 n = norm(V3{-dhdx, 1, -dhdz});
            float* v = &R.vt[(j * (N + 1) + i) * 6];
            v[0] = (float)((i - H) * R.cs); v[1] = R.hg[(j + 1) * S + (i + 1)]; v[2] = (float)((j - H) * R.cs);
            v[3] = (float)n.x; v[4] = (float)n.y; v[5] = (float)n.z;
        }
    glBindBuffer(GL_ARRAY_BUFFER, R.vbo);
    glBufferData(GL_ARRAY_BUFFER, R.vt.size() * 4, R.vt.data(), GL_DYNAMIC_DRAW);
}
static void drawTerrain() {
    int upd = 0;
    for (int r = 0; r < RING_COUNT; r++) {
        long oc = rings[r].ci, oj = rings[r].cj; bool ov = rings[r].valid;
        if (upd < 1 || !ov) { ringUpdate(rings[r], cam.pos.x, cam.pos.z); if (!ov || oc != rings[r].ci || oj != rings[r].cj) upd++; }
    }
    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_ALWAYS); glDepthMask(GL_TRUE); glDisable(GL_BLEND);
    glUseProgram(pTer.id); setCommon(pTer.id); setVP(pTer.id);
    GLuint p = pTer.id;
    { float tw[16]; for (int i = 0; i < 4; i++) { if (i < g_nTowns) { tw[i*4]=(float)g_towns[i].x; tw[i*4+1]=(float)g_towns[i].z; tw[i*4+2]=(float)g_towns[i].r; } else { tw[i*4]=1e7f; tw[i*4+1]=1e7f; tw[i*4+2]=250.f; } tw[i*4+3]=0; }
      glUniform4fv(UL(p, "u_town[0]"), 4, tw); glUniform1f(UL(p, "u_q"), (float)g_quality); }
    // aircraft shadow (analytic, evaluated in the terrain shader)
    double gh = terrainH(ac.p.x, ac.p.z), alt = ac.p.y - gh;
    double cx = ac.p.x - SUN.x / SUN.y * alt, cz = ac.p.z - SUN.z / SUN.y * alt;
    V3 f = qrot(ac.q, V3{1, 0, 0}); double fl = sqrt(f.x * f.x + f.z * f.z);
    double fx = fl > 0.05 ? f.x / fl : 1.0, fz = fl > 0.05 ? f.z / fl : 0.0;
    glUniform4f(UL(p, "u_shA"), (float)cx, (float)cz, (float)fx, (float)fz);
    glUniform4f(UL(p, "u_shB"), (float)alt, (float)(crashed ? 0.0 : clampd(1.0 - alt / 900.0, 0, 1)), 0, 0);
    for (int r = RING_COUNT - 1; r >= 0; r--) {
        Ring& R = rings[r];
        glUniform3f(UL(p, "u_off"), (float)(R.ci * R.cs - cam.pos.x), (float)(-cam.pos.y), (float)(R.cj * R.cs - cam.pos.z));
        glBindBuffer(GL_ARRAY_BUFFER, R.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, R.ibo);
        glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, (void*)0);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, (void*)12);
        glDrawElements(GL_TRIANGLES, R.icount, GL_UNSIGNED_SHORT, 0);
    }
    glDisableVertexAttribArray(0); glDisableVertexAttribArray(1);
    glDepthFunc(GL_LEQUAL);
}

// ---------------- GPU meshes, part transforms, flames, glass ----------------
struct GMesh { GLuint vbo = 0, ibo = 0; int icount = 0; };
static GMesh gBody, gGlass, gStabL, gStabR, gRudL, gRudR, gSpbk, gNose, gMainL, gMainR, gCockpit, gStick, gThrottle, gGearH, gPilot, gWorld, gHudGlass, gFuse;

static void uploadMesh(const Mesh& M, GMesh& G) {
    std::vector<float> vb; vb.reserve(M.v.size() * 10);
    for (size_t i = 0; i < M.v.size(); i++) {
        const MV& m = M.v[i];
        float a[10] = {(float)m.p.x, (float)m.p.y, (float)m.p.z, (float)m.n.x, (float)m.n.y, (float)m.n.z, m.r, m.g, m.b, m.sp};
        vb.insert(vb.end(), a, a + 10);
    }
    std::vector<unsigned short> ib(M.idx.begin(), M.idx.end());
    G.icount = (int)ib.size();
    if (G.vbo) glDeleteBuffers(1, &G.vbo);
    if (G.ibo) glDeleteBuffers(1, &G.ibo);
    glGenBuffers(1, &G.vbo); glGenBuffers(1, &G.ibo);
    glBindBuffer(GL_ARRAY_BUFFER, G.vbo); glBufferData(GL_ARRAY_BUFFER, vb.size() * 4, vb.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, G.ibo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, ib.size() * 2, ib.data(), GL_STATIC_DRAW);
}

struct M3 { double m[9]; };                               // row-major
static M3 m3id() { return M3{{1, 0, 0, 0, 1, 0, 0, 0, 1}}; }
static M3 m3mul(const M3& a, const M3& b) {
    M3 r;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { double s = 0; for (int k = 0; k < 3; k++) s += a.m[i * 3 + k] * b.m[k * 3 + j]; r.m[i * 3 + j] = s; }
    return r;
}
static V3 m3v(const M3& a, V3 v) { return V3{a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z, a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z, a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z}; }
static M3 m3q(Q q) {
    V3 a = qrot(q, V3{1, 0, 0}), b = qrot(q, V3{0, 1, 0}), c = qrot(q, V3{0, 0, 1});
    return M3{{a.x, b.x, c.x, a.y, b.y, c.y, a.z, b.z, c.z}};
}
static M3 m3rx(double a) { double c = cos(a), s = sin(a); return M3{{1, 0, 0, 0, c, -s, 0, s, c}}; }
static M3 m3ry(double a) { double c = cos(a), s = sin(a); return M3{{c, 0, s, 0, 1, 0, -s, 0, c}}; }
static M3 m3rz(double a) { double c = cos(a), s = sin(a); return M3{{c, -s, 0, s, c, 0, 0, 0, 1}}; }

static float g_stickX = 0, g_stickY = 0;                  // displayed stick (roll +right, pitch +pull)
static double g_spbkPos = 0, g_thrDisp = 0;

static M3 stickRot() {
    if (!AT->fighter) {
        if (g_type == 1) return m3mul(m3rx(g_stickX * 0.30), m3rz(g_stickY * 0.22));          // A320 sidestick
        return m3rx(g_stickX * 1.05);                                                          // Boeing control wheel (the column translation is in drawCockpitMoving)
    }
    double py = g_stickY > 0 ? g_stickY * 0.34 : g_stickY * 0.12; return m3mul(m3rx(g_stickX * 0.38), m3rz(py));
}
static void objBegin(int interior) {
    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL); glDepthMask(GL_TRUE); glDisable(GL_BLEND);
    GLuint p = pObj.id;
    glUseProgram(p); setCommon(p); setVP(p);
    glUniform1f(UL(p, "u_int"), interior ? 1.f : 0.f);
    glUniform1f(UL(p, "u_glass"), 0.f);
}
// draw a mesh transformed by the aircraft attitude and an optional hinge rotation / translation (body axes)
static void drawPart(const GMesh& G, const M3& Ra, V3 hinge, const M3& Rp, V3 tr) {
    GLuint p = pObj.id;
    M3 R = m3mul(Ra, Rp);
    V3 o = ac.p + m3v(Ra, hinge - m3v(Rp, hinge) + tr) - cam.pos;
    float g[9] = {(float)R.m[0], (float)R.m[3], (float)R.m[6], (float)R.m[1], (float)R.m[4], (float)R.m[7], (float)R.m[2], (float)R.m[5], (float)R.m[8]};
    glUniformMatrix3fv(UL(p, "u_rot"), 1, GL_FALSE, g);
    glUniform3f(UL(p, "u_off"), (float)o.x, (float)o.y, (float)o.z);
    if (G.icount <= 0) return;
    glBindBuffer(GL_ARRAY_BUFFER, G.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, G.ibo);
    glEnableVertexAttribArray(0); glEnableVertexAttribArray(1); glEnableVertexAttribArray(2);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 40, (void*)0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 40, (void*)12);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 40, (void*)24);
    glDrawElements(GL_TRIANGLES, G.icount, GL_UNSIGNED_SHORT, 0);
    glDisableVertexAttribArray(0); glDisableVertexAttribArray(1); glDisableVertexAttribArray(2);
}
static void drawWorld() {
    float g[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    GLuint p = pObj.id;
    glUniformMatrix3fv(UL(p, "u_rot"), 1, GL_FALSE, g);
    glUniform3f(UL(p, "u_off"), (float)(-cam.pos.x), (float)(-cam.pos.y), (float)(-cam.pos.z));
    glBindBuffer(GL_ARRAY_BUFFER, gWorld.vbo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gWorld.ibo);
    glEnableVertexAttribArray(0); glEnableVertexAttribArray(1); glEnableVertexAttribArray(2);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 40, (void*)0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 40, (void*)12);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 40, (void*)24);
    glDrawElements(GL_TRIANGLES, gWorld.icount, GL_UNSIGNED_SHORT, 0);
    glDisableVertexAttribArray(0); glDisableVertexAttribArray(1); glDisableVertexAttribArray(2);
}
// the aircraft exterior (also the part of the interior that is visible through the canopy in chase view)
static M3 m3axis(V3 a, double ang) {                    // Rodrigues rotation about a unit axis
    a = norm(a); double c = cos(ang), sn = sin(ang), t = 1 - c;
    return M3{{t * a.x * a.x + c, t * a.x * a.y - sn * a.z, t * a.x * a.z + sn * a.y,
               t * a.x * a.y + sn * a.z, t * a.y * a.y + c, t * a.y * a.z - sn * a.x,
               t * a.x * a.z - sn * a.y, t * a.y * a.z + sn * a.x, t * a.z * a.z + c}};
}
static void drawAircraft(bool cockpitView) {
    M3 Ra = m3q(ac.q), I = m3id();
    V3 Z0{0, 0, 0};
    double el = ctl.elev, ai = ctl.ail;
    if (!AT->fighter) {                                                  // ---- airliners
        drawPart(gBody, Ra, Z0, I, Z0);
        if (!cockpitView) drawPart(gFuse, Ra, Z0, I, Z0);
        for (int i = 0; i < 2; i++) {
            V3 ax = g_ag.elevAx[i]; if (ax.z < 0) ax = ax * -1.0;
            drawPart(i ? gStabR : gStabL, Ra, g_ag.elevP[i], m3axis(ax, -el * g_ag.elevMax), Z0);
        }
        drawPart(gRudL, Ra, g_ag.rudP, m3axis(g_ag.rudAx, ctl.rud * g_ag.rudMax), Z0);
        if (g_gearPos > 0.02) {
            double u = 1.0 - g_gearPos;
            drawPart(gNose, Ra, g_ag.nose, m3rz(u * 1.5), Z0);
            drawPart(gMainL, Ra, g_ag.mainL, m3rx(-u * 1.4), Z0);
            drawPart(gMainR, Ra, g_ag.mainR, m3rx(u * 1.4), Z0);
            if (g_ag.body) {
                drawPart(gSpbk, Ra, g_ag.bodyL, m3rx(-u * 1.4), Z0);
                drawPart(gRudR, Ra, g_ag.bodyR, m3rx(u * 1.4), Z0);
            }
        }
        return;
    }
    drawPart(gBody, Ra, Z0, I, Z0);
    drawPart(gStabL, Ra, V3{-6.4, -0.15, 0}, m3rz(-el * 0.35 + ai * 0.25), Z0);
    drawPart(gStabR, Ra, V3{-6.4, -0.15, 0}, m3rz(-el * 0.35 - ai * 0.25), Z0);
    drawPart(gRudL, Ra, V3{-6.91, 0, -1.92}, m3ry(ctl.rud * 0.45), Z0);
    drawPart(gRudR, Ra, V3{-6.91, 0, 1.92}, m3ry(ctl.rud * 0.45), Z0);
    drawPart(gSpbk, Ra, V3{-3.3, 0.82, 0}, m3rz(g_spbkPos * 0.85), Z0);
    if (g_gearPos > 0.02) {
        double u = 1.0 - g_gearPos;
        drawPart(gNose, Ra, V3{4.1, -0.8, 0}, m3rz(-u * 1.5), Z0);
        drawPart(gMainL, Ra, V3{-1.3, -0.8, -1.4}, m3rx(-u * 1.4), Z0);
        drawPart(gMainR, Ra, V3{-1.3, -0.8, 1.4}, m3rx(u * 1.4), Z0);
    }
    if (!cockpitView) {
        drawPart(gPilot, Ra, Z0, I, Z0);
        drawPart(gCockpit, Ra, Z0, I, Z0);
        drawPart(gStick, Ra, PST, stickRot(), Z0);
        drawPart(gThrottle, Ra, Z0, I, V3{g_thrDisp * THR_TRAVEL, 0, 0});
        drawPart(gGearH, Ra, Z0, I, V3{0, 0.05 * (1.0 - g_gearPos), 0});
    }
}
static void drawObjects(bool cockpitView) {
    objBegin(0);
    drawWorld();
    drawAircraft(cockpitView);
}
static void drawGlass(bool interior) {
    objBegin(interior ? 1 : 0);
    GLuint p = pObj.id;
    glUniform1f(UL(p, "u_glass"), 1.f);
    glEnable(GL_BLEND); glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE); glDepthMask(GL_FALSE);
    M3 Ra = m3q(ac.q), I = m3id();
    drawPart(gGlass, Ra, V3{0, 0, 0}, I, V3{0, 0, 0});
    drawPart(gHudGlass, Ra, V3{0, 0, 0}, I, V3{0, 0, 0});
    glDepthMask(GL_TRUE); glDisable(GL_BLEND);
}
// ---- cockpit interior pass: depth is cleared so the dash always sits in front of the world
static void drawCockpitStatic() {
    glClear(GL_DEPTH_BUFFER_BIT);
    objBegin(1);
    M3 Ra = m3q(ac.q), I = m3id();
    drawPart(gCockpit, Ra, V3{0, 0, 0}, I, V3{0, 0, 0});
}
static void drawCockpitMoving() {
    objBegin(1);
    M3 Ra = m3q(ac.q), I = m3id();
    drawPart(gStick, Ra, PST, stickRot(), (!AT->fighter && g_type != 1) ? V3{-g_stickY * 0.07, 0, 0} : V3{0, 0, 0});
    drawPart(gThrottle, Ra, V3{0, 0, 0}, I, V3{g_thrDisp * THR_TRAVEL, 0, 0});
    drawPart(gGearH, Ra, V3{0, 0, 0}, I, V3{0, 0.05 * (1.0 - g_gearPos), 0});
}

// ---- afterburner / exhaust flames (additive, vertex-coloured cones)
static GLuint vboFlame = 0;
static void flameCone(std::vector<float>& v, double x0, double y, double z, double L, double r0, double r1, const float* c0, const float* c1, int seg) {
    for (int k = 0; k < seg; k++) {
        double a0 = 2 * PI * k / seg, a1 = 2 * PI * (k + 1) / seg;
        float P[4][3] = {{(float)x0, (float)(y + r0 * cos(a0)), (float)(z + r0 * sin(a0))}, {(float)x0, (float)(y + r0 * cos(a1)), (float)(z + r0 * sin(a1))},
                         {(float)(x0 - L), (float)(y + r1 * cos(a1)), (float)(z + r1 * sin(a1))}, {(float)(x0 - L), (float)(y + r1 * cos(a0)), (float)(z + r1 * sin(a0))}};
        const float* C[4] = {c0, c0, c1, c1};
        int ord[6] = {0, 1, 2, 0, 2, 3};
        for (int t = 0; t < 6; t++) { int q = ord[t]; v.insert(v.end(), P[q], P[q] + 3); v.insert(v.end(), C[q], C[q] + 4); }
    }
}
static void drawFlames() {
    double thr = ctl.thr, ab = g_abFx;
    if (thr < 0.05 && ab < 0.02) return;
    static std::vector<float> v; v.clear();
    double fl = 0.9 + 0.1 * sin(g_time * 70.0), fl2 = 0.9 + 0.1 * sin(g_time * 53.0 + 1.0);
    for (int sd = -1; sd <= 1; sd += 2) {
        double z = sd * 0.95, y = -0.12, ph = sd * 0.7;
        double f1 = 0.9 + 0.1 * sin(g_time * 71.0 + ph), f2 = 0.9 + 0.1 * sin(g_time * 47.0 + ph * 2);
        (void)fl; (void)fl2;
        // military-power core: small blue-white glow
        const float k0[4] = {0.55f, 0.65f, 1.0f, (float)(0.55 * thr * (1 - ab * 0.5))}, k1[4] = {0.3f, 0.4f, 1.0f, 0.0f};
        flameCone(v, -10.12, y, z, (0.7 + 1.4 * thr) * f1, 0.50, 0.12, k0, k1, 14);
        if (ab > 0.02) {
            const float o0[4] = {1.0f, 0.55f, 0.18f, (float)(0.70 * ab)}, o1[4] = {1.0f, 0.22f, 0.05f, 0.0f};
            flameCone(v, -10.12, y, z, (2.5 + 7.0 * ab) * f2, 0.58, 0.10, o0, o1, 16);
            const float w0[4] = {1.0f, 0.95f, 0.75f, (float)(0.9 * ab)}, w1[4] = {1.0f, 0.8f, 0.4f, 0.0f};
            flameCone(v, -10.12, y, z, (1.2 + 3.2 * ab) * f1, 0.40, 0.06, w0, w1, 12);
        }
    }
    if (v.empty()) return;
    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL); glDepthMask(GL_FALSE);
    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    GLuint p = pFlame.id; glUseProgram(p); setVP(p);
    M3 Ra = m3q(ac.q); V3 o = ac.p - cam.pos;
    float g[9] = {(float)Ra.m[0], (float)Ra.m[3], (float)Ra.m[6], (float)Ra.m[1], (float)Ra.m[4], (float)Ra.m[7], (float)Ra.m[2], (float)Ra.m[5], (float)Ra.m[8]};
    glUniformMatrix3fv(UL(p, "u_rot"), 1, GL_FALSE, g);
    glUniform3f(UL(p, "u_off"), (float)o.x, (float)o.y, (float)o.z);
    glBindBuffer(GL_ARRAY_BUFFER, vboFlame);
    glBufferData(GL_ARRAY_BUFFER, v.size() * 4, v.data(), GL_STREAM_DRAW);
    glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 28, (void*)0);
    glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 28, (void*)12);
    glDrawArrays(GL_TRIANGLES, 0, (int)(v.size() / 7));
    glDisableVertexAttribArray(0); glDisableVertexAttribArray(1);
    glDepthMask(GL_TRUE); glDisable(GL_BLEND);
}

// ---------------- HUD flush (optionally scissored), projection ----------------
static std::vector<SDL_Vertex> hv;
static GLuint vboHud = 0;
static void (*g_hudHook)(const std::vector<SDL_Vertex>&) = nullptr;
static void flushHUD(bool scissor = false, float x0 = 0, float y0 = 0, float x1 = 0, float y1 = 0) {
    if (hv.empty()) return;
    if (g_hudHook) g_hudHook(hv);
    glDisable(GL_DEPTH_TEST); glEnable(GL_BLEND); glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    if (scissor) {
        int sx = (int)fmax(0, x0), sy = (int)fmax(0, Hd - y1);
        glEnable(GL_SCISSOR_TEST); glScissor(sx, sy, (int)fmax(1, x1 - x0), (int)fmax(1, y1 - y0));
    }
    glUseProgram(pHud.id);
    glUniform2f(UL(pHud.id, "u_scr"), (float)Wd, (float)Hd);
    glBindBuffer(GL_ARRAY_BUFFER, vboHud);
    glBufferData(GL_ARRAY_BUFFER, hv.size() * sizeof(SDL_Vertex), hv.data(), GL_STREAM_DRAW);
    glEnableVertexAttribArray(0); glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(SDL_Vertex), (void*)offsetof(SDL_Vertex, position));
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_TRUE, sizeof(SDL_Vertex), (void*)offsetof(SDL_Vertex, color));
    glDrawArrays(GL_TRIANGLES, 0, (int)hv.size());
    glDisableVertexAttribArray(0); glDisableVertexAttribArray(1);
    if (scissor) glDisable(GL_SCISSOR_TEST);
    hv.clear();
}
static bool project(V3 p, float& sx, float& sy) {
    V3 d = p - cam.pos; double z = dot(d, cam.F);
    if (z < 0.3) return false;
    sx = (float)(Wd * 0.5 + FOC * dot(d, cam.R) / z);
    sy = (float)(Hd * 0.5 - FOC * dot(d, cam.U) / z - 0.5 * Hd * g_shiftY);
    return true;
}
static bool projB(V3 local, float& sx, float& sy) { return project(ac.p + qrot(ac.q, local), sx, sy); }

// ---------------- render-scale framebuffer + FXAA/sharpen upscale ----------------
// The 3D scene is drawn at a fraction of the screen resolution (the phone panel is far sharper than a flight sim needs) and
// then upscaled with an FXAA pass, which is both cheaper and smoother than MSAA at native resolution.
static GLuint g_fbo = 0, g_fbTex = 0, g_fbDepth = 0, pBlit = 0;
static int g_fbW = 0, g_fbH = 0;
static bool g_fboOK = true;
static const char* VS_BLIT = "attribute vec2 a_p; varying vec2 v_uv; void main(){ v_uv = a_p * 0.5 + 0.5; gl_Position = vec4(a_p, 0.0, 1.0); }\n";
static const char* FS_BLIT =
    "precision mediump float;\n"
    "uniform sampler2D u_t; uniform vec2 u_px; uniform vec3 u_sr; varying vec2 v_uv;\n"
    "vec3 T(vec2 p){ return texture2D(u_t, p).rgb; }\n"
    "float L(vec3 c){ return dot(c, vec3(0.299, 0.587, 0.114)); }\n"
    "void main(){\n"
    "  vec3 m = T(v_uv), nw = T(v_uv + vec2(-1.0,-1.0) * u_px), ne = T(v_uv + vec2(1.0,-1.0) * u_px);\n"
    "  vec3 sw = T(v_uv + vec2(-1.0, 1.0) * u_px), se = T(v_uv + vec2(1.0, 1.0) * u_px);\n"
    "  float lm = L(m), lnw = L(nw), lne = L(ne), lsw = L(sw), lse = L(se);\n"
    "  float lmin = min(lm, min(min(lnw, lne), min(lsw, lse))), lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));\n"
    "  vec2 dir = vec2(-((lnw + lne) - (lsw + lse)), ((lnw + lsw) - (lne + lse)));\n"
    "  float dr = max((lnw + lne + lsw + lse) * 0.03125, 0.0078125);\n"
    "  float rc = 1.0 / (min(abs(dir.x), abs(dir.y)) + dr);\n"
    "  dir = clamp(dir * rc, vec2(-8.0), vec2(8.0)) * u_px;\n"
    "  vec3 a = 0.5 * (T(v_uv + dir * (1.0/3.0 - 0.5)) + T(v_uv + dir * (2.0/3.0 - 0.5)));\n"
    "  vec3 b = a * 0.5 + 0.25 * (T(v_uv + dir * -0.5) + T(v_uv + dir * 0.5));\n"
    "  float lb = L(b);\n"
    "  vec3 c = (lb < lmin || lb > lmax) ? a : b;\n"
    "  vec3 blur = (nw + ne + sw + se) * 0.25;\n"
    "  c = clamp(c + (m - blur) * 0.30, 0.0, 1.0);\n"          // mild sharpen to hide the upscale softness
    "  if (u_sr.z > 0.01 && length(u_sr.xy - v_uv) < 0.9) {\n"                                                   // crepuscular rays: radial blur of the bright sky/clouds toward the sun
    "    vec2 d = (u_sr.xy - v_uv) * 0.14; float j = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);\n"
    "    vec2 p = v_uv + d * j; vec3 acc = vec3(0.0); float w = 1.0;\n"
    "    for (int i = 0; i < 6; i++) { p += d; vec3 sm = T(p); acc += sm * smoothstep(0.78, 1.0, L(sm)) * w; w *= 0.90; }\n"
    "    float fall = clamp(1.0 - length(u_sr.xy - v_uv) * 0.8, 0.0, 1.0);\n"
    "    c += acc * vec3(1.0, 0.9, 0.72) * 0.055 * u_sr.z * fall;\n"
    "  }\n"
    "  gl_FragColor = vec4(min(c, 1.0), 1.0);\n"
    "}\n";
static void fboFree() {
    if (g_fbo) glDeleteFramebuffers(1, &g_fbo);
    if (g_fbTex) glDeleteTextures(1, &g_fbTex);
    if (g_fbDepth) glDeleteRenderbuffers(1, &g_fbDepth);
    g_fbo = g_fbTex = g_fbDepth = 0; g_fbW = g_fbH = 0;
}
static bool fboMake(int w, int h) {
    fboFree();
    glGenTextures(1, &g_fbTex); glBindTexture(GL_TEXTURE_2D, g_fbTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glGenFramebuffers(1, &g_fbo); glBindFramebuffer(GL_FRAMEBUFFER, g_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_fbTex, 0);
    bool ok = false;
    const GLenum fmts[2] = {0x81A6 /*DEPTH_COMPONENT24_OES*/, GL_DEPTH_COMPONENT16};
    for (int i = 0; i < 2 && !ok; i++) {
        if (g_fbDepth) { glDeleteRenderbuffers(1, &g_fbDepth); g_fbDepth = 0; }
        glGenRenderbuffers(1, &g_fbDepth); glBindRenderbuffer(GL_RENDERBUFFER, g_fbDepth);
        while (glGetError() != GL_NO_ERROR) {}
        glRenderbufferStorage(GL_RENDERBUFFER, fmts[i], w, h);
        if (glGetError() != GL_NO_ERROR) continue;
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_fbDepth);
        ok = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    if (!ok) { fboFree(); return false; }
    g_fbW = w; g_fbH = h;
    return true;
}
// returns true when the scene should be drawn into the offscreen buffer (sw x sh)
static bool fboBegin(int iw, int ih, double scale, int& sw, int& sh) {
    sw = iw; sh = ih;
    if (!g_fboOK || scale > 0.98) return false;
    sw = (int)(iw * scale) & ~1; sh = (int)(ih * scale) & ~1;
    if (sw < 320 || sh < 180) { sw = iw; sh = ih; return false; }
    if (sw != g_fbW || sh != g_fbH) { if (!fboMake(sw, sh)) { g_fboOK = false; sw = iw; sh = ih; return false; } }
    glBindFramebuffer(GL_FRAMEBUFFER, g_fbo);
    return true;
}
static void fboEnd(int iw, int ih) {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, iw, ih);
    glDisable(GL_DEPTH_TEST); glDepthMask(GL_FALSE); glDisable(GL_BLEND); glDisable(GL_SCISSOR_TEST);
    glUseProgram(pBlit);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, g_fbTex);
    glUniform1i(UL(pBlit, "u_t"), 0); glUniform2f(UL(pBlit, "u_px"), 1.0f / g_fbW, 1.0f / g_fbH);
    { float sx, sy, st = 0; V3 sp = cam.pos + SUN * 20000.0; V3 dd = sp - cam.pos; double z = dot(dd, cam.F);
      if (z > 1.0 && g_quality < 1) { sx = (float)(0.5 + FOC * dot(dd, cam.R) / z / Wd); sy = (float)(0.5 + (FOC * dot(dd, cam.U) / z + 0.5 * Hd * g_shiftY) / Hd); st = 1.0f; }
      else { sx = sy = 0.5f; }
      if (g_cockpit) st *= 0.6f;
      glUniform3f(UL(pBlit, "u_sr"), sx, sy, st); }
    glBindBuffer(GL_ARRAY_BUFFER, vboQuad);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, 0);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisableVertexAttribArray(0);
}

static void glInitAll() {
    static const char* aSky[] = {"a_p"}; static const char* aTer[] = {"a_pos", "a_n"};
    static const char* aObj[] = {"a_pos", "a_n", "a_c"}; static const char* aFlat[] = {"a_pos"};
    static const char* aCl[] = {"a_pos", "a_uv", "a_p"}; static const char* aHud[] = {"a_p", "a_c"};
    static const char* aFl[] = {"a_pos", "a_c"};
    pSky.id = makeProg(VS_SKY, FS_SKY, true, aSky, 1);
    pTer.id = makeProg(VS_TER, FS_TER, true, aTer, 2);
    pObj.id = makeProg(VS_OBJ, FS_OBJ, true, aObj, 3);
    pFlat.id = makeProg(VS_FLAT, FS_FLAT, false, aFlat, 1);
    pCloud.id = makeProg(VS_CLOUD, FS_CLOUD, true, aCl, 3);
    pHud.id = makeProg(VS_HUD, FS_HUD, false, aHud, 2);
    pFlame.id = makeProg(VS_FLAME, FS_FLAME, false, aFl, 2);
    { static const char* aBl[] = {"a_p"}; pBlit = makeProg(VS_BLIT, FS_BLIT, false, aBl, 1); }
    float q[6] = {-1, -1, 3, -1, -1, 3};
    glGenBuffers(1, &vboQuad); glBindBuffer(GL_ARRAY_BUFFER, vboQuad); glBufferData(GL_ARRAY_BUFFER, sizeof q, q, GL_STATIC_DRAW);
    glGenBuffers(1, &vboTmp); glGenBuffers(1, &vboCloud); glGenBuffers(1, &vboHud); glGenBuffers(1, &vboFlame);
    uploadMesh(mBody, gBody); uploadMesh(mGlass, gGlass); uploadMesh(mStabL, gStabL); uploadMesh(mStabR, gStabR);
    uploadMesh(mRudL, gRudL); uploadMesh(mRudR, gRudR); uploadMesh(mSpbk, gSpbk); uploadMesh(mNoseGear, gNose);
    uploadMesh(mMainL, gMainL); uploadMesh(mMainR, gMainR); uploadMesh(mCockpit, gCockpit); uploadMesh(mStick, gStick);
    uploadMesh(mThrottle, gThrottle); uploadMesh(mGearHandle, gGearH); uploadMesh(mPilot, gPilot); uploadMesh(mWorld, gWorld);
    uploadMesh(mHudGlass, gHudGlass); uploadMesh(mFuse, gFuse);
}

// ---------------- clouds (lit billboard puffs) ----------------
struct Puff { double ox, oy, oz, rad, shade, seed; };
struct Cloud { double x, y, z; std::vector<Puff> p; };
static std::vector<Cloud> clouds;
static const double CLOUD_BOX = 26000.0;
static void cloudsInit() {
    srand(7);
    for (int i = 0; i < CLOUD_COUNT; i++) {
        Cloud c;
        c.x = rand() / (double)RAND_MAX * CLOUD_BOX; c.z = rand() / (double)RAND_MAX * CLOUD_BOX;
        c.y = 1000 + rand() / (double)RAND_MAX * 900;
        double sc = 0.7 + rand() / (double)RAND_MAX * 0.9;
        int n = 11 + rand() % 6;
        for (int k = 0; k < n; k++) {
            Puff p;
            double a = rand() / (double)RAND_MAX * 2 * PI, rr = sqrt(rand() / (double)RAND_MAX);
            p.ox = cos(a) * rr * 520 * sc; p.oz = sin(a) * rr * 380 * sc;
            double dome = 1.0 - rr * rr;
            p.oy = dome * 260 * sc * (0.4 + 0.6 * rand() / (double)RAND_MAX) - 40;
            p.rad = (130 + rand() / (double)RAND_MAX * 190) * sc * (0.6 + 0.4 * dome);
            p.shade = clampd(0.45 + 0.6 * (p.oy + 40) / (260 * sc), 0.2, 1.0);
            p.seed = rand() / (double)RAND_MAX;
            c.p.push_back(p);
        }
        clouds.push_back(c);
    }
}
static void drawClouds() {
    struct CD { double d; int i; double wx, wz; };
    std::vector<CD> ord;
    for (size_t i = 0; i < clouds.size(); i++) {
        double dx = fmod(clouds[i].x - cam.pos.x, CLOUD_BOX), dz = fmod(clouds[i].z - cam.pos.z, CLOUD_BOX);
        if (dx < -CLOUD_BOX / 2) dx += CLOUD_BOX; else if (dx > CLOUD_BOX / 2) dx -= CLOUD_BOX;
        if (dz < -CLOUD_BOX / 2) dz += CLOUD_BOX; else if (dz > CLOUD_BOX / 2) dz -= CLOUD_BOX;
        double dy = clouds[i].y - cam.pos.y;
        CD c; c.d = dx * dx + dy * dy + dz * dz; c.i = (int)i; c.wx = cam.pos.x + dx; c.wz = cam.pos.z + dz;
        if (c.d < 16000.0 * 16000.0) ord.push_back(c);
    }
    std::sort(ord.begin(), ord.end(), [](const CD& a, const CD& b) { return a.d > b.d; });
    struct PD { double d; V3 c; double rad, shade, seed; };
    std::vector<PD> pds;
    for (size_t q = 0; q < ord.size(); q++) {
        const Cloud& cl = clouds[ord[q].i];
        for (size_t k = 0; k < cl.p.size(); k++) {
            const Puff& p = cl.p[k];
            PD d; d.c = V3{ord[q].wx + p.ox, cl.y + p.oy, ord[q].wz + p.oz};
            V3 rel = d.c - cam.pos; d.d = len(rel);
            if (dot(rel, cam.F) < -p.rad) continue;
            d.rad = p.rad; d.shade = p.shade; d.seed = p.seed;
            pds.push_back(d);
        }
    }
    std::sort(pds.begin(), pds.end(), [](const PD& a, const PD& b) { return a.d > b.d; });
    static std::vector<float> vb; vb.clear();
    for (size_t i = 0; i < pds.size(); i++) {
        const PD& d = pds[i];
        float alpha = (float)(0.92 * (1.0 - sstep(9000, 16000, d.d)) * sstep(60, 400, d.d));
        if (alpha < 0.01f) continue;
        V3 rel = d.c - cam.pos; double s = d.rad * 1.25;
        V3 R = cam.R * s, U = cam.U * s;
        V3 cn[4] = {rel - R - U, rel + R - U, rel + R + U, rel - R + U};
        float uv[4][2] = {{-1.25f, -1.25f}, {1.25f, -1.25f}, {1.25f, 1.25f}, {-1.25f, 1.25f}};
        int ord6[6] = {0, 1, 2, 0, 2, 3};
        for (int t = 0; t < 6; t++) {
            int k = ord6[t];
            float v[8] = {(float)cn[k].x, (float)cn[k].y, (float)cn[k].z, uv[k][0], uv[k][1], (float)d.shade, (float)d.seed, alpha};
            vb.insert(vb.end(), v, v + 8);
        }
    }
    if (vb.empty()) return;
    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL); glDepthMask(GL_FALSE);
    glEnable(GL_BLEND); glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    GLuint p = pCloud.id;
    glUseProgram(p); setCommon(p); setVP(p);
    glUniform3f(UL(p, "u_R"), (float)cam.R.x, (float)cam.R.y, (float)cam.R.z);
    glUniform3f(UL(p, "u_U"), (float)cam.U.x, (float)cam.U.y, (float)cam.U.z);
    glUniform3f(UL(p, "u_F"), (float)cam.F.x, (float)cam.F.y, (float)cam.F.z);
    glBindBuffer(GL_ARRAY_BUFFER, vboCloud);
    glBufferData(GL_ARRAY_BUFFER, vb.size() * 4, vb.data(), GL_STREAM_DRAW);
    glEnableVertexAttribArray(0); glEnableVertexAttribArray(1); glEnableVertexAttribArray(2);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 32, (void*)0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 32, (void*)12);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 32, (void*)20);
    glDrawArrays(GL_TRIANGLES, 0, (int)(vb.size() / 8));
    glDisableVertexAttribArray(0); glDisableVertexAttribArray(1); glDisableVertexAttribArray(2);
    glDepthMask(GL_TRUE);
}


// ============================ HUD / UI ===============================
static SDL_Color C(int r, int g, int b, int a = 255) { SDL_Color c; c.r = (Uint8)r; c.g = (Uint8)g; c.b = (Uint8)b; c.a = (Uint8)a; return c; }
static void hTri(float x0, float y0, float x1, float y1, float x2, float y2, SDL_Color c) {
    float p[6] = {x0, y0, x1, y1, x2, y2};
    for (int i = 0; i < 3; i++) {
        SDL_Vertex v; v.position.x = p[i * 2]; v.position.y = p[i * 2 + 1]; v.color = c; v.tex_coord.x = 0; v.tex_coord.y = 0;
        hv.push_back(v);
    }
}
static void hRect(float x, float y, float w, float h, SDL_Color c) {
    hTri(x, y, x + w, y, x + w, y + h, c); hTri(x, y, x + w, y + h, x, y + h, c);
}
static void hLine(float x0, float y0, float x1, float y1, float th, SDL_Color c) {
    float dx = x1 - x0, dy = y1 - y0, l = sqrtf(dx * dx + dy * dy);
    if (l < 1e-4f) { dx = 1; dy = 0; l = 1; }
    float ux = dx / l, uy = dy / l, h = th * 0.5f;
    x0 -= ux * h; y0 -= uy * h; x1 += ux * h; y1 += uy * h;
    float nx = -uy * h, ny = ux * h;
    hTri(x0 + nx, y0 + ny, x1 + nx, y1 + ny, x1 - nx, y1 - ny, c);
    hTri(x0 + nx, y0 + ny, x1 - nx, y1 - ny, x0 - nx, y0 - ny, c);
}
static void hCircle(float cx, float cy, float r, SDL_Color c, int seg = 40) {
    for (int i = 0; i < seg; i++) {
        float a0 = 2 * (float)PI * i / seg, a1 = 2 * (float)PI * (i + 1) / seg;
        hTri(cx, cy, cx + r * cosf(a0), cy + r * sinf(a0), cx + r * cosf(a1), cy + r * sinf(a1), c);
    }
}
static void hRing(float cx, float cy, float r, float th, SDL_Color c, int seg = 48) {
    for (int i = 0; i < seg; i++) {
        float a0 = 2 * (float)PI * i / seg, a1 = 2 * (float)PI * (i + 1) / seg;
        hLine(cx + r * cosf(a0), cy + r * sinf(a0), cx + r * cosf(a1), cy + r * sinf(a1), th, c);
    }
}
static const char* glyph(char ch) {
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 32);
    switch (ch) {
        case '0': return "00 20 24 04 00"; case '1': return "01 10 14|04 24"; case '2': return "00 20 22 02 04 24";
        case '3': return "00 20 24 04|02 22"; case '4': return "00 02 22|20 24"; case '5': return "20 00 02 22 24 04";
        case '6': return "20 00 04 24 22 02"; case '7': return "00 20 14"; case '8': return "00 20 24 04 00|02 22";
        case '9': return "22 02 00 20 24 04";
        case 'A': return "04 00 20 24|02 22"; case 'B': return "00 04 24 22 02|00 20 22"; case 'C': return "20 00 04 24";
        case 'D': return "00 04 14 23 21 10 00"; case 'E': return "20 00 04 24|02 12"; case 'F': return "20 00 04|02 12";
        case 'G': return "20 00 04 24 22 12"; case 'H': return "00 04|20 24|02 22"; case 'I': return "00 20|10 14|04 24";
        case 'J': return "20 23 14 04 03"; case 'K': return "00 04|20 02 24"; case 'L': return "00 04 24";
        case 'M': return "04 00 12 20 24"; case 'N': return "04 00 24 20"; case 'O': return "00 20 24 04 00";
        case 'P': return "04 00 20 22 02"; case 'Q': return "00 20 24 04 00|12 24"; case 'R': return "04 00 20 22 02|12 24";
        case 'S': return "20 00 02 22 24 04"; case 'T': return "00 20|10 14"; case 'U': return "00 04 24 20";
        case 'V': return "00 14 20"; case 'W': return "00 04 12 24 20"; case 'X': return "00 24|20 04";
        case 'Y': return "00 12 20|12 14"; case 'Z': return "00 20 04 24";
        case '-': return "02 22"; case '.': return "14"; case ':': return "11|13"; case '+': return "02 22|11 13";
        case '%': return "04 20|00 01|23 24"; case '/': return "04 20";
        default: return nullptr;
    }
}
static void hTextRaw(const char* s, float x, float y, float sc, float th, SDL_Color c) {
    for (; *s; s++) {
        const char* g = glyph(*s);
        if (g) {
            float px = 0, py = 0; bool have = false; int cnt = 0;
            const char* p = g;
            while (true) {
                char ch = *p;
                if (ch >= '0' && ch <= '9') {
                    float gx = x + (ch - '0') * sc, gy = y + (p[1] - '0') * sc; p += 2;
                    if (have) hLine(px, py, gx, gy, th, c);
                    px = gx; py = gy; have = true; cnt++;
                    continue;
                }
                if (ch == ' ') { p++; continue; }
                if (cnt == 1) hLine(px, py, px, py, th, c);
                have = false; cnt = 0;
                if (ch == 0) break;
                p++;
            }
        }
        x += 3.4f * sc;
    }
}
static void hText(const std::string& s, float x, float y, float sc, SDL_Color c, int align = 0) {
    float w = s.size() * 3.4f * sc - 1.4f * sc;
    if (align == 1) x -= w * 0.5f; else if (align == 2) x -= w;
    float th = sc * 0.45f;
    hTextRaw(s.c_str(), x + sc * 0.2f, y + sc * 0.25f, sc, th, C(0, 0, 0, 150));
    hTextRaw(s.c_str(), x, y, sc, th, c);
}
static void hHalfDisc(float cx, float cy, float R, float nx, float ny, float d, SDL_Color c) {
    const int S = 48;
    std::vector<std::pair<float, float> > in, out;
    for (int i = 0; i < S; i++) { float a = 2 * (float)PI * i / S; in.push_back(std::make_pair(cx + R * cosf(a), cy + R * sinf(a))); }
    for (int i = 0; i < S; i++) {
        std::pair<float, float> a = in[i], b = in[(i + 1) % S];
        float da = (a.first - cx) * nx + (a.second - cy) * ny - d, db = (b.first - cx) * nx + (b.second - cy) * ny - d;
        if (da >= 0) out.push_back(a);
        if ((da >= 0) != (db >= 0)) {
            float t = da / (da - db);
            out.push_back(std::make_pair(a.first + (b.first - a.first) * t, a.second + (b.second - a.second) * t));
        }
    }
    for (size_t k = 1; k + 1 < out.size(); k++)
        hTri(out[0].first, out[0].second, out[k].first, out[k].second, out[k + 1].first, out[k + 1].second, c);
}
static void drawAttitude(float cx, float cy, float R, double pitch, double bank) {
    hCircle(cx, cy, R + R * 0.08f, C(0, 0, 0, 140));
    hCircle(cx, cy, R, C(70, 130, 215));
    float nx = (float)sin(bank), ny = (float)cos(bank);
    float kpx = R / 0.6f, d = (float)pitch * kpx;
    hHalfDisc(cx, cy, R, nx, ny, d, C(120, 82, 42));
    float tx = ny, ty = -nx;                       // along the horizon
    float hl = R * R - d * d; hl = hl > 0 ? sqrtf(hl) : 0;
    if (hl > 0) hLine(cx + nx * d - tx * hl, cy + ny * d - ty * hl, cx + nx * d + tx * hl, cy + ny * d + ty * hl, R * 0.04f, C(255, 255, 255));
    for (int deg = -20; deg <= 20; deg += 10) {
        if (deg == 0) continue;
        float d2 = d - (float)(deg * PI / 180.0) * kpx;
        if (fabsf(d2) > R * 0.8f) continue;
        float half = R * (deg % 20 == 0 ? 0.28f : 0.18f);
        hLine(cx + nx * d2 - tx * half, cy + ny * d2 - ty * half, cx + nx * d2 + tx * half, cy + ny * d2 + ty * half, R * 0.025f, C(255, 255, 255, 200));
    }
    hRing(cx, cy, R, R * 0.07f, C(30, 30, 34));
    SDL_Color y = C(255, 205, 40);                  // fixed aircraft symbol
    hLine(cx - R * 0.55f, cy, cx - R * 0.18f, cy, R * 0.06f, y);
    hLine(cx + R * 0.18f, cy, cx + R * 0.55f, cy, R * 0.06f, y);
    hLine(cx - R * 0.18f, cy, cx, cy + R * 0.12f, R * 0.06f, y);
    hLine(cx + R * 0.18f, cy, cx, cy + R * 0.12f, R * 0.06f, y);
    hCircle(cx, cy, R * 0.04f, y, 12);
}



// ---------------- input / state -----------------------------------------------
struct Btn { float x, y, w, h; const char* label; };
static Btn btns[15];
static const char* BL[15] = {"VIEW", "ASSIST", "INV", "RESET", "AIR", "PAUSE", "GEAR", "FLAP", "SPBK", "MFD L", "MFD R", "HUD", "PLANE", "AUTOPILOT", "REVERSE"};
static bool g_assist = true, g_inv = false, g_declutter = false, g_rev = false;
static void selectAircraft(int t);
static int g_mfdL = 0, g_mfdR = 0;
static double g_thr = 0, g_gearCmd = 1, g_flapCmd = 0, g_spCmd = 0;
static double g_fps = 60;
static double g_pitch = 0, g_bank = 0;
struct Hot { float x, y, r; int id; };
static Hot hot[4]; static int nHot = 0;
static bool camInit = false;
static double agl() { return ac.p.y - terrainH(ac.p.x, ac.p.z) - 2.0; }   // height of the wheels above ground

static void layoutUI() {
    float u = (float)Hd / 100.f, bw = 10.5f * u, bh = 5.6f * u, gap = 0.9f * u;
    float x0 = (float)Wd - 3 * bw - 2 * gap - 1.2f * u;
    for (int i = 0; i < 15; i++) { btns[i].x = x0 + (i % 3) * (bw + gap); btns[i].y = 1.2f * u + (i / 3) * (bh + gap); btns[i].w = bw; btns[i].h = bh; btns[i].label = BL[i]; }
}
struct Rf { float x, y, w, h; };
static bool inR(const Rf& r, float px, float py) { return px >= r.x && px <= r.x + r.w && py >= r.y && py <= r.y + r.h; }
static Rf rRudL() { float u = (float)Hd / 100.f; return Rf{20 * u, 82 * u, 15 * u, 14 * u}; }
static Rf rRudR() { float u = (float)Hd / 100.f; return Rf{37 * u, 82 * u, 15 * u, 14 * u}; }
static Rf rBrake() { float u = (float)Hd / 100.f; return Rf{54 * u, 82 * u, 17 * u, 14 * u}; }
struct Fng { SDL_FingerID id; int role; float sx, sy, x, y; bool used; };
static Fng fg[10];
static Fng* findF(SDL_FingerID id) { for (int i = 0; i < 10; i++) if (fg[i].used && fg[i].id == id) return &fg[i]; return nullptr; }
static Fng* newF(SDL_FingerID id) { for (int i = 0; i < 10; i++) if (!fg[i].used) { fg[i].used = true; fg[i].id = id; fg[i].role = 0; return &fg[i]; } return nullptr; }
static void setThr(float py) { float u = (float)Hd / 100.f; g_thr = clampd(1.0 - (py - 22 * u) / (58 * u), 0, 1); }
static void doButton(int i) {
    switch (i) {
        case 0: g_cockpit = !g_cockpit; break;
        case 1: g_assist = !g_assist; break;
        case 2: g_inv = !g_inv; break;
        case 3: resetSim(); g_thr = 0; g_gearCmd = 1; g_flapCmd = 0; g_spCmd = 0; g_spbkPos = 0; g_pitchHold = 0; camInit = false; break;
        case 4: resetAir(); g_thr = AT->fighter ? 0.75 : 0.30; g_gearCmd = 0; g_flapCmd = 0; g_spCmd = 0; g_spbkPos = 0; g_pitchHold = 0.07; camInit = false; break;
        case 5: paused = !paused; break;
        case 6: if (g_gearCmd > 0.5 && agl() < 5.0) break; g_gearCmd = 1.0 - g_gearCmd; break;
        case 7: { int n = AT->flapSteps; int k = (int)floor(g_flapCmd * n + 0.5); k = (k + 1) % (n + 1); g_flapCmd = (double)k / n; break; }
        case 8: g_spCmd = g_spCmd > 0.5 ? 0.0 : 1.0; break;
        case 9: g_mfdL = (g_mfdL + 1) % 2; break;
        case 10: g_mfdR = (g_mfdR + 1) % 2; break;
        case 11: g_declutter = !g_declutter; break;
        case 12: selectAircraft((g_type + 1) % 4); break;
        case 13: {                                                   // autopilot: holds the altitude, heading and speed at the moment of engagement
            if (g_ap) { g_ap = false; break; }
            if (g_assist && g_gMode && !crashed) { g_ap = true; g_apAlt = ac.p.y - BASE_Y; g_apSpd = len(ac.v); g_apHdgOK = false; }
            break;
        }
        case 14: g_rev = !g_rev; break;
    }
}
static void onDown(SDL_FingerID id, float px, float py) {
    layoutUI(); float u = (float)Hd / 100.f;
    for (int i = 0; i < 15; i++) { Rf r{btns[i].x, btns[i].y, btns[i].w, btns[i].h}; if (inR(r, px, py)) { doButton(i); return; } }
    if (g_cockpit)
        for (int i = 0; i < nHot; i++) { float dx = px - hot[i].x, dy = py - hot[i].y; if (dx * dx + dy * dy < hot[i].r * hot[i].r) { doButton(hot[i].id); return; } }
    Fng* f = newF(id); if (!f) return;
    f->sx = f->x = px; f->sy = f->y = py;
    if (px < 16 * u && py > 18 * u && py < 86 * u) { f->role = 2; setThr(py); }
    else if (inR(rRudL(), px, py)) f->role = 3;
    else if (inR(rRudR(), px, py)) f->role = 4;
    else if (inR(rBrake(), px, py)) f->role = 5;
    else if (px > 0.45 * Wd && py > 36 * u) f->role = 1;
    else f->role = 0;
}
static double curveIn(double x) { x = clampd(x, -1, 1); double e = AT->expo; return (1 - e) * x + e * x * x * x; }   // expo curve: fine control near the centre

// ---------------- 2D helpers (stroked text, attitude ball) ----------------

// ================= instrument panel 2D layer (projected onto the 3D panel) =================
static float g_ps = 100;                                   // pixels per panel metre
static bool pp(double u, double v, float& x, float& y) { return projB(PO(u, v, 0.017), x, y); }
static void pLine(double u0, double v0, double u1, double v1, float th, SDL_Color c) {
    float a, b, c2, d; if (pp(u0, v0, a, b) && pp(u1, v1, c2, d)) hLine(a, b, c2, d, th, c);
}
static void pPolar(double u, double v, double R, double r0, double r1, double ang, float th, SDL_Color c) {
    pLine(u + R * r0 * cos(ang), v + R * r0 * sin(ang), u + R * r1 * cos(ang), v + R * r1 * sin(ang), th, c);
}
static void pRect(double u0, double v0, double u1, double v1, SDL_Color c) {
    float x[4], y[4];
    if (!pp(u0, v0, x[0], y[0]) || !pp(u1, v0, x[1], y[1]) || !pp(u1, v1, x[2], y[2]) || !pp(u0, v1, x[3], y[3])) return;
    hTri(x[0], y[0], x[1], y[1], x[2], y[2], c); hTri(x[0], y[0], x[2], y[2], x[3], y[3], c);
}
static void pText(const std::string& s, double u, double v, double meters, SDL_Color c, int align = 1) {
    float x, y; if (!pp(u, v, x, y)) return;
    float sc = (float)(meters * g_ps / 4.0);
    hText(s, x, y - 2 * sc, sc, c, align);
}
static void pCircle(double u, double v, double R, float th, SDL_Color c, int n = 28) {
    for (int i = 0; i < n; i++) {
        double a0 = 2 * PI * i / n, a1 = 2 * PI * (i + 1) / n;
        pLine(u + R * cos(a0), v + R * sin(a0), u + R * cos(a1), v + R * sin(a1), th, c);
    }
}
// scale: value 0 at angle a0, vmax at a1 (degrees, math orientation)
static void dialScale(double u, double v, double R, double a0, double a1, double vmax, double minor, int perMajor, double labDiv, bool labels, SDL_Color c) {
    int n = (int)floor(vmax / minor + 0.5);
    for (int i = 0; i <= n; i++) {
        double val = i * minor, a = (a0 + (a1 - a0) * val / vmax) * PI / 180.0;
        bool mj = (i % perMajor) == 0;
        pPolar(u, v, R, mj ? 0.80 : 0.88, 0.97, a, mj ? g_ps * 0.0030f : g_ps * 0.0016f, c);
        if (mj && labels) { char b[16]; snprintf(b, sizeof b, "%g", val / labDiv); pText(b, u + R * 0.62 * cos(a), v + R * 0.62 * sin(a), R * 0.26, c); }
    }
}
static void lamp(double u, double v, const char* label, SDL_Color on, bool lit) {
    pRect(u - 0.025, v - 0.0125, u + 0.025, v + 0.0125, lit ? on : C(20, 22, 24, 255));
    pText(label, u, v, 0.0105, lit ? C(10, 10, 10) : C(120, 125, 130), 1);
}
// ----- moving map (heading up) on a panel rectangle
static void mapSeg(double u0, double v0, double u1, double v1, double w, double h, float th, SDL_Color c) {
    double t0 = 0, t1 = 1, dx = u1 - u0, dy = v1 - v0;
    double p[4] = {-dx, dx, -dy, dy}, q[4] = {u0 + w / 2, w / 2 - u0, v0 + h / 2, h / 2 - v0};
    for (int i = 0; i < 4; i++) {
        if (fabs(p[i]) < 1e-12) { if (q[i] < 0) return; }
        else { double r = q[i] / p[i]; if (p[i] < 0) { if (r > t1) return; if (r > t0) t0 = r; } else { if (r < t0) return; if (r < t1) t1 = r; } }
    }
    pLine(u0 + dx * t0, v0 + dy * t0, u0 + dx * t1, v0 + dy * t1, th, c);
}
static void drawMap(double cu, double cv, double w, double h, double rangeM) {
    V3 f = qrot(ac.q, V3{1, 0, 0}); double fl = sqrt(f.x * f.x + f.z * f.z); double fx = fl > 0.05 ? f.x / fl : 1, fz = fl > 0.05 ? f.z / fl : 0;
    double rx = -fz, rz = fx, s = rangeM / (h * 0.5);          // metres per panel metre
    const int NX = 16, NY = 10;
    for (int j = 0; j < NY; j++)
        for (int i = 0; i < NX; i++) {
            double mu = ((i + 0.5) / NX - 0.5) * w, mv = ((j + 0.5) / NY - 0.5) * h;
            double X = ac.p.x + (rx * mu + fx * mv) * s, Z = ac.p.z + (rz * mu + fz * mv) * s;
            double th = terrainRaw(X, Z);
            SDL_Color c;
            if (th < 0) c = C(24, 66, 120, 255); else if (th < 20) c = C(36, 88, 44, 255); else if (th < 120) c = C(58, 108, 50, 255);
            else if (th < 400) c = C(96, 110, 62, 255); else if (th < 800) c = C(120, 104, 80, 255); else c = C(205, 208, 212, 255);
            pRect(cu + mu - w / NX / 2, cv + mv - h / NY / 2, cu + mu + w / NX / 2, cv + mv + h / NY / 2, c);
        }
    auto toMap = [&](double X, double Z, double& mu, double& mv) { double dx = X - ac.p.x, dz = Z - ac.p.z; mu = (dx * rx + dz * rz) / s; mv = (dx * fx + dz * fz) / s; };
    // runway
    double a0, b0, a1, b1, a2, b2, a3, b3;
    toMap(0, -RWY_HW, a0, b0); toMap(RWY_LEN, -RWY_HW, a1, b1); toMap(RWY_LEN, RWY_HW, a2, b2); toMap(0, RWY_HW, a3, b3);
    float lw = g_ps * 0.0045f;
    SDL_Color wh = C(240, 240, 240);
    mapSeg(cu + a0, cv + b0, cu + a1, cv + b1, w, h, lw, wh); mapSeg(cu + a1, cv + b1, cu + a2, cv + b2, w, h, lw, wh);
    mapSeg(cu + a2, cv + b2, cu + a3, cv + b3, w, h, lw, wh); mapSeg(cu + a3, cv + b3, cu + a0, cv + b0, w, h, lw, wh);
    // towns
    for (int t = 0; t < g_nTowns; t++) {
        double mu, mv; toMap(g_towns[t].x, g_towns[t].z, mu, mv);
        double rr = g_towns[t].r / s;
        for (int k = 0; k < 10; k++) {
            double aa = 2 * PI * k / 10, ab = 2 * PI * (k + 1) / 10;
            mapSeg(cu + mu + rr * cos(aa), cv + mv + rr * sin(aa), cu + mu + rr * cos(ab), cv + mv + rr * sin(ab), w, h, lw, C(255, 200, 80));
        }
    }
    // range rings + own ship
    for (int k = 1; k <= 2; k++) for (int q = 0; q < 24; q++) {
        double aa = 2 * PI * q / 24, ab = 2 * PI * (q + 1) / 24, rr = k * 0.5 * (h * 0.5);
        mapSeg(cu + rr * cos(aa), cv + rr * sin(aa), cu + rr * cos(ab), cv + rr * sin(ab), w, h, g_ps * 0.0012f, C(255, 255, 255, 80));
    }
    SDL_Color y = C(255, 220, 40);
    pLine(cu, cv + 0.012, cu - 0.009, cv - 0.01, g_ps * 0.004f, y); pLine(cu, cv + 0.012, cu + 0.009, cv - 0.01, g_ps * 0.004f, y); pLine(cu - 0.009, cv - 0.01, cu + 0.009, cv - 0.01, g_ps * 0.004f, y);
    char b[24]; snprintf(b, sizeof b, "%d KM", (int)(rangeM / 1000)); pText(b, cu - w * 0.5 + 0.03, cv + h * 0.5 - 0.012, 0.014, wh);
}
static void drawPanel2D() {
    nHot = 0;
    float x0, y0, x1, y1;
    if (!pp(0, 0.4, x0, y0) || !pp(0.1, 0.4, x1, y1)) return;
    g_ps = hypotf(x1 - x0, y1 - y0) / 0.1f;
    Q qi = qconj(ac.q);
    V3 vb = qrot(qi, ac.v); double V = len(vb);
    double kt = V * 1.944, altm = ac.p.y - BASE_Y - 2.0, altft = altm * 3.281, vsFpm = ac.v.y * 196.85;
    SDL_Color gr = C(120, 255, 150), am = C(255, 190, 40), wh = C(235, 238, 240), red = C(255, 60, 50), dim = C(150, 160, 165);
    float th = g_ps * 0.0022f;
    // ---- airspeed
    {
        double u = -0.445, v = 0.575, R = 0.068;
        dialScale(u, v, R, 225, -45, 800, 25, 4, 100, true, wh);
        double a = (225 - 270 * clampd(kt, 0, 800) / 800.0) * PI / 180;
        pPolar(u, v, R, -0.15, 0.82, a, g_ps * 0.0035f, am);
        pText("KT", u, v - R * 0.45, R * 0.24, dim);
        char b[16]; snprintf(b, sizeof b, "%d", (int)kt); pText(b, u, v + R * 0.28, R * 0.26, gr);
    }
    // ---- altimeter
    {
        double u = -0.445, v = 0.405, R = 0.068;
        dialScale(u, v, R, 90, -270, 10, 0.2, 5, 1, true, wh);
        double ft = fmax(altft, 0.0);
        double a1 = (90 - 360 * fmod(ft / 1000.0, 10.0) / 10.0) * PI / 180, a2 = (90 - 360 * fmod(ft / 10000.0, 10.0) / 10.0) * PI / 180;
        pPolar(u, v, R, -0.12, 0.84, a1, g_ps * 0.0030f, am);
        pPolar(u, v, R, 0.0, 0.5, a2, g_ps * 0.0055f, wh);
        char b[24]; snprintf(b, sizeof b, "%d", (int)ft); pText(b, u, v - R * 0.50, R * 0.24, gr);
        pText("FT", u, v + R * 0.30, R * 0.22, dim);
    }
    // ---- mach + g
    {
        double u = 0.445, v = 0.575, R = 0.068;
        dialScale(u, v, R, 225, -45, 2.5, 0.1, 5, 1, true, wh);
        double a = (225 - 270 * clampd(g_mach, 0, 2.5) / 2.5) * PI / 180;
        pPolar(u, v, R, -0.15, 0.82, a, g_ps * 0.0035f, am);
        char b[24]; snprintf(b, sizeof b, "M %.2f", g_mach); pText(b, u, v - R * 0.42, R * 0.26, gr);
        snprintf(b, sizeof b, "G %.1f", g_nz); pText(b, u, v + R * 0.30, R * 0.26, g_nz > 7.5 ? red : wh);
    }
    // ---- vertical speed
    {
        double u = 0.445, v = 0.405, R = 0.068;
        for (int i = -6; i <= 6; i++) {
            double a = (180 - 25.0 * i) * PI / 180;
            pPolar(u, v, R, i % 2 == 0 ? 0.80 : 0.88, 0.97, a, g_ps * 0.0026f, wh);
            if (i % 2 == 0 && i != 0) { char b[8]; snprintf(b, sizeof b, "%d", abs(i)); pText(b, u + R * 0.62 * cos(a), v + R * 0.62 * sin(a), R * 0.22, wh); }
        }
        double a = (180 - 25.0 * clampd(vsFpm / 1000.0, -6, 6)) * PI / 180;
        pPolar(u, v, R, -0.15, 0.82, a, g_ps * 0.0035f, am);
        pText("VS", u, v - R * 0.50, R * 0.24, dim);
        char b[16]; snprintf(b, sizeof b, "%+d", (int)(vsFpm / 10) * 10); pText(b, u, v + R * 0.42, R * 0.22, gr);
    }
    // ---- warning lights
    {
        bool flash = ((int)(g_time * 3)) & 1;
        double agl_ = agl();
        bool stall = g_alphaDeg > 24 && V > 20, lowfuel = g_fuel < 900, ovg = g_nz > 8.0, pull = agl_ < 200 && ac.v.y < -12 && g_gearPos < 0.5;
        bool caution = stall || lowfuel || ovg || pull;
        const char* L[10] = {"MSTR", "GEAR", "FLAP", "SPBK", "A/B", "FUEL", "AOA", "OVG", "PULL", "BRK"};
        SDL_Color col[10] = {am, gr, gr, am, am, red, red, red, red, am};
        bool st[10] = {caution && flash, g_gearPos > 0.98 || (g_gearPos > 0.02 && flash), ctl.flap > 0.5, ctl.spbrk > 0.5, ctl.ab > 0.5, lowfuel && flash, stall, ovg, pull && flash, ctl.brake > 0.5};
        if (g_gearPos > 0.02 && g_gearPos < 0.98) col[1] = red;
        for (int i = 0; i < 10; i++) lamp(-0.50 + i * 0.111, 0.665, L[i], col[i], st[i]);
    }
    // ---- MFD left (ADI / map)
    {
        double u = -0.215, v = 0.43, w = 0.205, h = 0.205;
        if (g_mfdL == 0) {
            float cx, cy, ex, ey;
            if (pp(u, v, cx, cy) && pp(u + 0.085, v, ex, ey)) {
                float R = hypotf(ex - cx, ey - cy) * 0.97f;
                pRect(u - w / 2, v - h / 2, u + w / 2, v + h / 2, C(6, 10, 14, 255));
                drawAttitude(cx, cy, R, g_pitch, g_bank);
            }
            char b[24]; int hdg = (int)(atan2(qrot(ac.q, V3{1, 0, 0}).z, qrot(ac.q, V3{1, 0, 0}).x) * 180 / PI); if (hdg < 0) hdg += 360;
            snprintf(b, sizeof b, "HDG %03d", hdg); pText(b, u, v + h / 2 - 0.012, 0.016, gr);
            snprintf(b, sizeof b, "AOA %.1f", g_alphaDeg); pText(b, u - 0.065, v - h / 2 + 0.011, 0.013, wh);
            snprintf(b, sizeof b, "%s", g_assist ? "FBW ON" : "FBW OFF"); pText(b, u + 0.06, v - h / 2 + 0.011, 0.013, g_assist ? gr : am);
        } else drawMap(u, v, w, h, 7000);
        pText(g_mfdL == 0 ? "ADI" : "MAP", u - w / 2 + 0.02, v + h / 2 - 0.012, 0.012, dim);
    }
    // ---- MFD right (engines / map)
    {
        double u = 0.215, v = 0.43, w = 0.205, h = 0.205;
        if (g_mfdR == 0) {
            pRect(u - w / 2, v - h / 2, u + w / 2, v + h / 2, C(6, 10, 14, 255));
            double rpm = 62 + 38 * ctl.thr + 3 * ctl.ab, ftit = 450 + 520 * ctl.thr + 180 * ctl.ab, ff = (0.15 + 1.75 * ctl.thr + 6.6 * ctl.ab) * 3600 * 2.2 / 1000.0;
            const char* nm[2] = {"L", "R"};
            for (int e = 0; e < 2; e++) {
                double eu = u - 0.045 + e * 0.09;
                pText(nm[e], eu, v + h / 2 - 0.02, 0.014, wh);
                double bh = 0.105;
                pRect(eu - 0.016, v - 0.04, eu + 0.016, v - 0.04 + bh, C(30, 34, 40, 255));
                pRect(eu - 0.016, v - 0.04, eu + 0.016, v - 0.04 + bh * clampd(rpm / 110.0, 0, 1), ctl.ab > 0.5 ? am : gr);
                char b[16]; snprintf(b, sizeof b, "%d", (int)rpm); pText(b, eu, v - 0.058, 0.014, gr);
                snprintf(b, sizeof b, "%d", (int)ftit); pText(b, eu, v - 0.078, 0.012, ftit > 900 ? am : wh);
            }
            pText("RPM", u - 0.088, v + 0.02, 0.011, dim); pText("FTIT", u - 0.088, v - 0.078, 0.011, dim);
            char b[48]; snprintf(b, sizeof b, "FUEL %d", (int)(g_fuel * 2.2046)); pText(b, u, v - h / 2 + 0.032, 0.013, g_fuel < 900 ? red : gr);
            snprintf(b, sizeof b, "FF %.1fK PPH", ff); pText(b, u, v - h / 2 + 0.012, 0.012, wh);
        } else drawMap(u, v, w, h, 3500);
        pText(g_mfdR == 0 ? "ENG" : "MAP", u - w / 2 + 0.02, v + h / 2 - 0.012, 0.012, dim);
    }
    // ---- centre UFC + status screens
    {
        pRect(-0.1375, 0.14, 0.1375, 0.29, C(4, 8, 6, 255));
        char b[64];
        snprintf(b, sizeof b, "M %.2f  G %.1f", g_mach, g_nz); pText(b, 0, 0.265, 0.018, gr);
        snprintf(b, sizeof b, "AOA %.1f  AGL %d", g_alphaDeg, (int)fmax(0.0, agl() * 3.281)); pText(b, 0, 0.235, 0.015, wh);
        snprintf(b, sizeof b, "THR %d%%%s", (int)(ctl.thr * 100), ctl.ab > 0.5 ? " AB" : ""); pText(b, 0, 0.205, 0.015, ctl.ab > 0.5 ? am : wh);
        snprintf(b, sizeof b, "GEAR %s  FLAP %s", g_gearPos > 0.98 ? "DN" : (g_gearPos < 0.02 ? "UP" : "..."), ctl.flap > 0.5 ? "DN" : "UP"); pText(b, 0, 0.175, 0.013, dim);
        snprintf(b, sizeof b, "SPD BRK %s  BRK %s", ctl.spbrk > 0.5 ? "OPEN" : "CLSD", ctl.brake > 0.5 ? "ON" : "OFF"); pText(b, 0, 0.152, 0.013, dim);
        pRect(-0.0625, 0.5025, 0.0625, 0.5875, C(4, 8, 6, 255));
        int hdg = (int)(atan2(qrot(ac.q, V3{1, 0, 0}).z, qrot(ac.q, V3{1, 0, 0}).x) * 180 / PI); if (hdg < 0) hdg += 360;
        snprintf(b, sizeof b, "HDG %03d", hdg); pText(b, 0, 0.565, 0.017, gr);
        snprintf(b, sizeof b, "%d KT", (int)kt); pText(b, 0, 0.535, 0.016, wh);
        snprintf(b, sizeof b, "%d FT", (int)fmax(altft, 0.0)); pText(b, 0, 0.512, 0.013, dim);
    }
    // ---- labels + tap targets for the switch hardware
    {
        pText("GEAR", -0.47, 0.095, 0.012, wh); pText("FLAP", 0.30, 0.125, 0.011, dim); pText("SPBK", 0.385, 0.125, 0.011, dim); pText("BRK", 0.47, 0.125, 0.011, dim);
        pRect(-0.502, 0.205, -0.438, 0.215, g_gearPos > 0.98 ? C(40, 200, 70) : (g_gearPos < 0.02 ? C(50, 55, 60) : C(220, 60, 50)));
        float hx, hy, rx_, ry_;
        if (pp(-0.47, 0.16, hx, hy) && pp(-0.43, 0.16, rx_, ry_)) hot[nHot++] = Hot{hx, hy, hypotf(rx_ - hx, ry_ - hy), 6};
        if (pp(0.30, 0.165, hx, hy) && pp(0.34, 0.165, rx_, ry_)) hot[nHot++] = Hot{hx, hy, hypotf(rx_ - hx, ry_ - hy) * 0.8f, 7};
        if (pp(0.385, 0.165, hx, hy) && pp(0.425, 0.165, rx_, ry_)) hot[nHot++] = Hot{hx, hy, hypotf(rx_ - hx, ry_ - hy) * 0.8f, 8};
    }
    (void)th;
}

static void drawTape(double u0, double v0, double w, double h, double val, double perUnit, double step, double labStep, bool leftSide, SDL_Color c, SDL_Color bg) {
    pRect(u0 - w / 2, v0 - h / 2, u0 + w / 2, v0 + h / 2, bg);
    double span = h / perUnit;
    double lo = val - span / 2, hi = val + span / 2;
    for (double t = floor(lo / step) * step; t <= hi; t += step) {
        double vy = v0 + (t - val) * perUnit;
        if (vy < v0 - h / 2 + 0.004 || vy > v0 + h / 2 - 0.004) continue;
        bool lab = fmod(fabs(t), labStep) < step * 0.5;
        double x0 = leftSide ? u0 + w / 2 : u0 - w / 2, x1 = leftSide ? u0 + w / 2 - (lab ? 0.016 : 0.009) : u0 - w / 2 + (lab ? 0.016 : 0.009);
        pLine(x0, vy, x1, vy, g_ps * 0.0014f, c);
        if (lab) { char b[16]; snprintf(b, sizeof b, "%d", (int)round(t)); pText(b, u0 + (leftSide ? -0.004 : 0.004), vy - 0.004, 0.0105, c); }
    }
}
static void drawPanelAirliner() {
    nHot = 0;
    float x0, y0, x1, y1;
    if (!pp(0, 0.4, x0, y0) || !pp(0.1, 0.4, x1, y1)) return;
    g_ps = hypotf(x1 - x0, y1 - y0) / 0.1f;
    Q qi = qconj(ac.q);
    V3 vb = qrot(qi, ac.v); double V = len(vb);
    double kt = V * 1.944, altm = ac.p.y - BASE_Y - 2.0, altft = altm * 3.281, vsFpm = ac.v.y * 196.85;
    SDL_Color gr = C(120, 255, 150), am = C(255, 190, 40), wh = C(235, 238, 240), red = C(255, 60, 50), dim = C(150, 160, 165), cy = C(90, 220, 255), mg = C(255, 110, 230);
    V3 f3 = qrot(ac.q, V3{1, 0, 0});
    int hdg = (int)(atan2(f3.z, f3.x) * 180 / PI); if (hdg < 0) hdg += 360;
    // ---- PFD
    {
        double u = -0.16, v = 0.43, w = 0.215, h = 0.215;
        pRect(u - w / 2, v - h / 2, u + w / 2, v + h / 2, C(5, 8, 12, 255));
        float cx, cy2, ex, ey;
        if (pp(u, v + 0.005, cx, cy2) && pp(u + 0.070, v + 0.005, ex, ey)) {
            float R = hypotf(ex - cx, ey - cy2);
            drawAttitude(cx, cy2, R, g_pitch, g_bank);
        }
        drawTape(u - 0.080, v + 0.005, 0.036, 0.150, kt, 0.0022, 10, 20, true, wh, C(18, 22, 28, 235));
        drawTape(u + 0.080, v + 0.005, 0.040, 0.150, altft, 0.00034, 100, 500, false, wh, C(18, 22, 28, 235));
        char b[32];
        pRect(u - 0.105, v - 0.006, u - 0.062, v + 0.016, C(0, 0, 0, 255));
        snprintf(b, sizeof b, "%d", (int)kt); pText(b, u - 0.083, v + 0.0, 0.016, gr);
        pRect(u + 0.059, v - 0.006, u + 0.104, v + 0.016, C(0, 0, 0, 255));
        snprintf(b, sizeof b, "%d", (int)fmax(altft, 0.0)); pText(b, u + 0.081, v + 0.0, 0.0145, gr);
        snprintf(b, sizeof b, "VS %+d", (int)(vsFpm / 50) * 50); pText(b, u + 0.075, v - 0.088, 0.0105, vsFpm < -1800 ? red : cy);
        snprintf(b, sizeof b, "HDG %03d", hdg); pText(b, u, v - h / 2 + 0.010, 0.0135, wh);
        snprintf(b, sizeof b, "M%.2f", g_mach); pText(b, u - 0.075, v - 0.088, 0.0105, dim);
        // flight-mode annunciator
        pText(g_ap ? "A/P" : "MAN", u - 0.065, v + h / 2 - 0.011, 0.012, g_ap ? gr : am);
        pText(g_ap ? "ALT HDG" : (g_assist ? "NORMAL LAW" : "DIRECT"), u + 0.015, v + h / 2 - 0.011, 0.010, g_ap ? gr : dim);
        // speed references
        double vref = AT->vApp * 1.944, vr = AT->vRot * 1.944;
        double ref = (g_gearPos > 0.5 ? vref : vr);
        (void)ref;
        if (agl() < 25 && V < 30) { snprintf(b, sizeof b, "V1 %d  VR %d", (int)vr - 3, (int)vr); pText(b, u, v + h / 2 - 0.024, 0.0095, mg); }
        else { snprintf(b, sizeof b, "VAPP %d", (int)vref); pText(b, u - 0.065, v + h / 2 - 0.024, 0.0095, mg); }
        // g-load / radio altitude
        if (agl() < 800) { snprintf(b, sizeof b, "RA %d", (int)(fmax(agl(), 0.0) * 3.281)); pText(b, u + 0.075, v + 0.052, 0.0105, agl() < 150 ? am : wh); }
        pText("PFD", u - w / 2 + 0.016, v - h / 2 + 0.008, 0.009, dim);
    }
    // ---- ND (map) or engine page
    {
        double u = 0.115, v = 0.43, w = 0.215, h = 0.215;
        if (g_mfdL == 0) {
            drawMap(u, v, w, h, 15000);
            char b[24]; snprintf(b, sizeof b, "HDG %03d", hdg); pText(b, u, v + h / 2 - 0.012, 0.014, gr);
            snprintf(b, sizeof b, "GS %d", (int)kt); pText(b, u - w / 2 + 0.03, v - h / 2 + 0.012, 0.011, wh);
        } else {
            pRect(u - w / 2, v - h / 2, u + w / 2, v + h / 2, C(5, 8, 12, 255));
            pText("TERRAIN", u, v + 0.02, 0.016, dim);
            char b[48]; snprintf(b, sizeof b, "ALT %d FT  AGL %d", (int)fmax(altft, 0.0), (int)fmax(agl() * 3.281, 0.0)); pText(b, u, v - 0.02, 0.012, wh);
        }
        pText("ND", u - w / 2 + 0.014, v - h / 2 + 0.008, 0.009, dim);
    }
    // ---- engine / warning display
    {
        double u = 0.385, v = 0.53, w = 0.150, h = 0.150;
        pRect(u - w / 2, v - h / 2, u + w / 2, v + h / 2, C(5, 8, 12, 255));
        int n = AT->nEng;
        for (int e = 0; e < n; e++) {
            double eu = u - w * 0.38 + (n == 2 ? 0.17 + 0.36 * e : 0.08 + 0.28 * e) * w * 0.9 - 0.0;
            double lvl = AT->thrIdle + (1 - AT->thrIdle) * ctl.thr;
            double n1 = 20 + 80 * lvl;
            double bh = 0.075;
            pRect(eu - 0.009, v - 0.045, eu + 0.009, v - 0.045 + bh, C(30, 34, 40, 255));
            pRect(eu - 0.009, v - 0.045, eu + 0.009, v - 0.045 + bh * clampd(n1 / 105.0, 0, 1), n1 > 96 ? am : gr);
            char b[16]; snprintf(b, sizeof b, "%d", (int)n1); pText(b, eu, v - 0.058, 0.010, gr);
        }
        pText("N1 %", u, v + h / 2 - 0.010, 0.009, dim);
        char b[40]; snprintf(b, sizeof b, "FOB %d KG", (int)g_fuel); pText(b, u, v - h / 2 + 0.008, 0.0095, g_fuel < 2000 ? red : gr);
        if (g_rev) pText("REV", u, v + 0.045, 0.012, am);
    }
    // ---- system display
    {
        double u = 0.385, v = 0.33, w = 0.150, h = 0.150;
        pRect(u - w / 2, v - h / 2, u + w / 2, v + h / 2, C(5, 8, 12, 255));
        char b[48];
        snprintf(b, sizeof b, "GEAR %s", g_gearPos > 0.98 ? "DOWN" : (g_gearPos < 0.02 ? "UP" : "TRANSIT")); pText(b, u, v + 0.052, 0.0105, g_gearPos > 0.98 ? gr : (g_gearPos < 0.02 ? wh : am));
        const char* fl[4] = {"UP", "1", "2", "FULL"};
        int fs = AT->flapSteps; int fk = (int)floor(ctl.flap * fs + 0.5); if (fk > 3) fk = 3;
        snprintf(b, sizeof b, "FLAPS %s", fl[fs == 3 ? fk : (fk ? 3 : 0)]); pText(b, u, v + 0.030, 0.0105, ctl.flap > 0.05 ? gr : wh);
        snprintf(b, sizeof b, "SPLR %s", ctl.spbrk > 0.5 ? "OUT" : "RET"); pText(b, u, v + 0.008, 0.0105, ctl.spbrk > 0.5 ? am : wh);
        snprintf(b, sizeof b, "BRK %s", ctl.brake > 0.5 ? "ON" : "OFF"); pText(b, u, v - 0.014, 0.0105, ctl.brake > 0.5 ? am : wh);
        snprintf(b, sizeof b, "THR %d%%", (int)(ctl.thr * 100)); pText(b, u, v - 0.036, 0.0105, wh);
        snprintf(b, sizeof b, "WT %d T", (int)((AT->mass0 + g_fuel) / 1000)); pText(b, u, v - 0.058, 0.0095, dim);
        pText("SYS", u, v - h / 2 + 0.008, 0.009, dim);
    }
    // ---- standby gauges
    {
        double u = -0.42, v = 0.55, R = 0.055;
        dialScale(u, v, R, 225, -45, 400, 25, 4, 100, true, wh);
        double a = (225 - 270 * clampd(kt, 0, 400) / 400.0) * PI / 180; pPolar(u, v, R, -0.15, 0.82, a, g_ps * 0.0030f, am);
        pText("KT", u, v - R * 0.5, R * 0.24, dim);
        u = -0.42; v = 0.40;
        dialScale(u, v, R, 90, -270, 10, 0.2, 5, 1, true, wh);
        double ft = fmax(altft, 0.0);
        pPolar(u, v, R, -0.12, 0.84, (90 - 360 * fmod(ft / 1000.0, 10.0) / 10.0) * PI / 180, g_ps * 0.0026f, am);
        pPolar(u, v, R, 0.0, 0.5, (90 - 360 * fmod(ft / 10000.0, 10.0) / 10.0) * PI / 180, g_ps * 0.0045f, wh);
        pText("FT", u, v - R * 0.5, R * 0.22, dim);
    }
    // ---- annunciators
    {
        bool flash = ((int)(g_time * 3)) & 1;
        double agl_ = agl();
        bool stall = g_alphaDeg > AT->aLim * 57.3 && V > 20, lowfuel = g_fuel < 2500, pull = agl_ < 200 && ac.v.y < -12 && g_gearPos < 0.5, caut = stall || lowfuel || pull;
        const char* L[9] = {"MSTR", "GEAR", "FLAP", "SPLR", "A/P", "FUEL", "STALL", "PULL", "BRK"};
        SDL_Color col[9] = {am, gr, gr, am, gr, red, red, red, am};
        bool st[9] = {caut && flash, g_gearPos > 0.98 || (g_gearPos > 0.02 && flash), ctl.flap > 0.05, ctl.spbrk > 0.5, g_ap, lowfuel && flash, stall, pull && flash, ctl.brake > 0.5};
        if (g_gearPos > 0.02 && g_gearPos < 0.98) col[1] = red;
        for (int i = 0; i < 9; i++) lamp(-0.50 + i * 0.125, 0.665, L[i], col[i], st[i]);
    }
    // ---- labels and tap targets (gear lever, flaps, spoilers, autopilot, reverse)
    {
        float hx, hy, rx_, ry_;
        pText("GEAR", 0.385, 0.075, 0.0105, wh);
        pRect(0.345, 0.185, 0.425, 0.192, g_gearPos > 0.98 ? C(40, 200, 70) : (g_gearPos < 0.02 ? C(50, 55, 60) : C(220, 60, 50)));
        if (pp(0.385, 0.14, hx, hy) && pp(0.430, 0.14, rx_, ry_)) hot[nHot++] = Hot{hx, hy, hypotf(rx_ - hx, ry_ - hy), 6};
        if (projB(V3{EYE.x + 0.78, EYE.y - 0.42, EYE.z + 0.60}, hx, hy)) {
            pText("FLAP", 0, 0, 0.001, dim); hot[nHot++] = Hot{hx, hy, g_ps * 0.060f, 7};
        }
        if (projB(V3{EYE.x + 0.74, EYE.y - 0.44, EYE.z + 0.46}, hx, hy)) hot[nHot++] = Hot{hx, hy, g_ps * 0.060f, 8};
        if (projB(V3{EYE.x + 0.86, EYE.y - 0.135, EYE.z + 0.62}, hx, hy)) {
            hot[nHot++] = Hot{hx, hy, g_ps * 0.070f, 13};
            pRect(0.0, 0.0, 0.0, 0.0, wh);
        }
        pText("FLAP", -0.02, 0.0, 0.001, dim);
    }
}


// ================= HUD symbology (green, conformal, clipped to the combiner) =================
static bool combinerRect(float& x0, float& y0, float& x1, float& y1) {
    V3 b0{5.17, 0.945, 0}, t0{5.06, 1.205, 0};
    V3 P[4] = {b0 + V3{0, 0, -0.185}, b0 + V3{0, 0, 0.185}, t0 + V3{0, 0, 0.185}, t0 + V3{0, 0, -0.185}};
    x0 = y0 = 1e9f; x1 = y1 = -1e9f;
    for (int i = 0; i < 4; i++) { float x, y; if (!projB(P[i], x, y)) return false; x0 = fminf(x0, x); x1 = fmaxf(x1, x); y0 = fminf(y0, y); y1 = fmaxf(y1, y); }
    return true;
}
static void drawHUDSym(float rx0, float ry0, float rx1, float ry1) {
    float cx = (rx0 + rx1) * 0.5f, W = rx1 - rx0;
    SDL_Color g = C(90, 255, 120, 235);
    float th = fmaxf(1.6f, W * 0.0055f);
    float ts = W * 0.0125f;                                 // text scale
    V3 f = qrot(ac.q, V3{1, 0, 0}); double fl = sqrt(f.x * f.x + f.z * f.z);
    double psi = atan2(f.z, f.x);
    double V = len(ac.v), kt = V * 1.944, altft = (ac.p.y - BASE_Y - 2.0) * 3.281;
    auto dirPt = [&](double elev, double az, float& x, float& y) {
        double a = psi + az;
        V3 d{cos(elev) * cos(a), sin(elev), cos(elev) * sin(a)};
        return project(cam.pos + d * 600.0, x, y);
    };
    if (!g_declutter && fl > 0.02) {
        // pitch ladder
        for (int p = -30; p <= 30; p += 5) {
            double e = p * PI / 180.0;
            if (p == 0) {
                float a, b, c, d2;
                if (dirPt(0, -0.20, a, b) && dirPt(0, -0.035, c, d2)) hLine(a, b, c, d2, th, g);
                if (dirPt(0, 0.035, a, b) && dirPt(0, 0.20, c, d2)) hLine(a, b, c, d2, th, g);
                continue;
            }
            float a, b, c, d2, a2, b2, c2, d3;
            if (!(dirPt(e, -0.115, a, b) && dirPt(e, -0.035, c, d2) && dirPt(e, 0.035, a2, b2) && dirPt(e, 0.115, c2, d3))) continue;
            float tk = W * 0.025f * (p > 0 ? 1.0f : -1.0f);
            if (p > 0) { hLine(a, b, c, d2, th, g); hLine(a2, b2, c2, d3, th, g); }
            else {
                for (int k = 0; k < 3; k++) {
                    float t0 = k / 3.f + 0.04f, t1 = (k + 1) / 3.f - 0.04f;
                    hLine(a + (c - a) * t0, b + (d2 - b) * t0, a + (c - a) * t1, b + (d2 - b) * t1, th, g);
                    hLine(a2 + (c2 - a2) * t0, b2 + (d3 - b2) * t0, a2 + (c2 - a2) * t1, b2 + (d3 - b2) * t1, th, g);
                }
            }
            hLine(a, b, a, b + tk, th, g); hLine(c2, d3, c2, d3 + tk, th, g);
            if (p % 10 == 0) { char t[8]; snprintf(t, sizeof t, "%d", abs(p)); hText(t, a - ts * 1.2f, b - ts * 2, ts, g, 2); hText(t, c2 + ts * 1.2f, d3 - ts * 2, ts, g, 0); }
        }
    }
    // flight path marker
    float fx, fy;
    if (V > 5 && project(cam.pos + norm(ac.v) * 600.0, fx, fy)) {
        float r = W * 0.018f;
        hRing(fx, fy, r, th, g, 18);
        hLine(fx - r * 2.4f, fy, fx - r, fy, th, g); hLine(fx + r, fy, fx + r * 2.4f, fy, th, g); hLine(fx, fy - r, fx, fy - r * 1.9f, th, g);
    }
    // boresight cross
    {
        float bx, by; if (dirPt(0.0, 0.0, bx, by)) { (void)bx; }
        V3 bd = f; if (project(cam.pos + bd * 600.0, bx, by)) { hLine(bx - W * 0.012f, by, bx + W * 0.012f, by, th * 0.8f, g); hLine(bx, by - W * 0.012f, bx, by + W * 0.012f, th * 0.8f, g); }
    }
    // heading tape
    {
        int hdg = (int)(psi * 180 / PI); if (hdg < 0) hdg += 360;
        float ty = ry0 + W * 0.06f, kpx = W / 46.f;
        double hd = psi * 180 / PI; if (hd < 0) hd += 360;
        hLine(rx0 + W * 0.15f, ty, rx1 - W * 0.15f, ty, th * 0.7f, g);
        for (int m = (int)floor(hd / 5) * 5 - 20; m <= hd + 20; m += 5) {
            float x = cx + (float)(m - hd) * kpx;
            if (fabsf(x - cx) > W * 0.34f) continue;
            bool mj = (((m % 10) + 10) % 10) == 0;
            hLine(x, ty, x, ty + (mj ? W * 0.03f : W * 0.018f), th * 0.7f, g);
            if (mj) { char t[8]; int mm = ((m % 360) + 360) % 360; snprintf(t, sizeof t, "%02d", mm / 10); hText(t, x, ty + W * 0.04f, ts * 0.9f, g, 1); }
        }
        hLine(cx, ty - W * 0.025f, cx, ty, th, g);
        char t[16]; snprintf(t, sizeof t, "%03d", hdg); hText(t, cx, ty - W * 0.075f, ts * 1.2f, g, 1);
    }
    // speed (left) / altitude (right) readouts
    {
        char t[24];
        float ly = (ry0 + ry1) * 0.5f;
        snprintf(t, sizeof t, "%d", (int)kt); hText(t, rx0 + W * 0.02f, ly - ts * 2.2f, ts * 1.7f, g, 0);
        hRing(rx0 + W * 0.012f, ly, W * 0.004f, th, g, 6);
        snprintf(t, sizeof t, "%d", (int)fmax(altft, 0.0)); hText(t, rx1 - W * 0.02f, ly - ts * 2.2f, ts * 1.7f, g, 2);
        double a = agl() * 3.281;
        if (a < 1500) { snprintf(t, sizeof t, "R %d", (int)a); hText(t, rx1 - W * 0.02f, ly + ts * 3.2f, ts * 1.3f, g, 2); }
        snprintf(t, sizeof t, "M %.2f", g_mach); hText(t, rx0 + W * 0.02f, ry1 - ts * 11.f, ts * 1.2f, g, 0);
        snprintf(t, sizeof t, "G %.1f", g_nz); hText(t, rx0 + W * 0.02f, ry1 - ts * 7.f, ts * 1.2f, g, 0);
        snprintf(t, sizeof t, "AOA %.0f", g_alphaDeg); hText(t, rx1 - W * 0.02f, ry1 - ts * 7.f, ts * 1.2f, g, 2);
        if (ctl.ab > 0.5) hText("AB", rx1 - W * 0.02f, ry1 - ts * 11.f, ts * 1.2f, g, 2);
        else { snprintf(t, sizeof t, "%d%%", (int)(ctl.thr * 100)); hText(t, rx1 - W * 0.02f, ry1 - ts * 11.f, ts * 1.2f, g, 2); }
        if (g_gearPos > 0.9) hText("GEAR", cx, ry1 - ts * 7.f, ts * 1.2f, g, 1);
        if (g_alphaDeg > 22 && V > 20 && (((int)(g_time * 4)) & 1)) hText("STALL", cx, (ry0 + ry1) * 0.5f + W * 0.12f, ts * 2.2f, C(255, 90, 70), 1);
    }
}

// ================= touch controls overlay =================
static void drawControls() {
    float u = (float)Hd / 100.f;
    SDL_Color line = C(255, 255, 255, 150), fill = C(255, 255, 255, 28), on = C(80, 220, 120, 90);
    hRect(3 * u, 22 * u, 7 * u, 58 * u, fill);
    hLine(3 * u, 22 * u, 10 * u, 22 * u, 0.5f * u, line); hLine(3 * u, 80 * u, 10 * u, 80 * u, 0.5f * u, line);
    hLine(3 * u, 22 * u, 3 * u, 80 * u, 0.5f * u, line); hLine(10 * u, 22 * u, 10 * u, 80 * u, 0.5f * u, line);
    float ty = (float)(22 * u + (1 - g_thr) * 58 * u);
    hRect(3 * u, ty, 7 * u, 80 * u - ty, g_thr > 0.87 ? C(255, 120, 40, 170) : C(255, 190, 60, 150));
    hRect(1.5f * u, ty - 1.0f * u, 10 * u, 2 * u, C(255, 255, 255, 230));
    float ab = (float)(22 * u + (1 - 0.87) * 58 * u);
    hLine(3 * u, ab, 10 * u, ab, 0.35f * u, C(255, 120, 40, 230));
    hText("AB", 12.2f * u, ab - 1.2f * u, 1.0f * u, C(255, 140, 60));
    hText("THR", 6.5f * u, 15 * u, 1.1f * u, C(255, 255, 255), 1);
    Rf rs[3] = {rRudL(), rRudR(), rBrake()};
    const char* ls[3] = {"RUD L", "RUD R", "BRAKE"};
    for (int i = 0; i < 3; i++) {
        bool act = false;
        for (int k = 0; k < 10; k++) if (fg[k].used && fg[k].role == 3 + i) act = true;
        hRect(rs[i].x, rs[i].y, rs[i].w, rs[i].h, act ? on : fill);
        hLine(rs[i].x, rs[i].y, rs[i].x + rs[i].w, rs[i].y, 0.4f * u, line); hLine(rs[i].x, rs[i].y + rs[i].h, rs[i].x + rs[i].w, rs[i].y + rs[i].h, 0.4f * u, line);
        hLine(rs[i].x, rs[i].y, rs[i].x, rs[i].y + rs[i].h, 0.4f * u, line); hLine(rs[i].x + rs[i].w, rs[i].y, rs[i].x + rs[i].w, rs[i].y + rs[i].h, 0.4f * u, line);
        hText(ls[i], rs[i].x + rs[i].w * 0.5f, rs[i].y + rs[i].h * 0.5f - 1.6f * u, 0.9f * u, C(255, 255, 255), 1);
    }
    for (int k = 0; k < 10; k++) if (fg[k].used && fg[k].role == 1) {
        float R = 15 * u;
        hRing(fg[k].sx, fg[k].sy, R, 0.4f * u, C(255, 255, 255, 110));
        float dx = fg[k].x - fg[k].sx, dy = fg[k].y - fg[k].sy, l = sqrtf(dx * dx + dy * dy);
        if (l > R) { dx *= R / l; dy *= R / l; }
        hCircle(fg[k].sx + dx, fg[k].sy + dy, 4.5f * u, C(255, 255, 255, 110));
    }
    layoutUI();
    bool st[15] = {g_cockpit, g_assist, g_inv, false, false, paused, g_gearCmd > 0.5, g_flapCmd > 0.5, g_spCmd > 0.5, g_mfdL > 0, g_mfdR > 0, g_declutter, false, g_ap, g_rev};
    for (int i = 0; i < 15; i++) {
        Btn& b = btns[i];
        hRect(b.x, b.y, b.w, b.h, st[i] ? on : C(0, 0, 0, 100));
        hLine(b.x, b.y, b.x + b.w, b.y, 0.3f * u, line); hLine(b.x, b.y + b.h, b.x + b.w, b.y + b.h, 0.3f * u, line);
        hLine(b.x, b.y, b.x, b.y + b.h, 0.3f * u, line); hLine(b.x + b.w, b.y, b.x + b.w, b.y + b.h, 0.3f * u, line);
        { float bs = fminf(0.85f * u, b.w * 0.88f / (3.4f * (float)strlen(b.label))); hText(b.label, b.x + b.w * 0.5f, b.y + b.h * 0.5f - 2.0f * bs, bs, C(255, 255, 255), 1); }
    }
}

// ============================ CAMERA =================================
static V3 camPosS{-15, 5, 0}, camLookS{0, 0, 0};
static double g_orbYaw = 0, g_orbPit = 0, g_orbIdle = 99;   // swipe-to-orbit offsets for the chase camera
static const double COCK_PITCH = 11.0 * PI / 180.0, COCK_FOC = 0.66, COCK_SHIFT = 0.12;
static void updateCamera(double dt) {
    M3 Ra = m3q(ac.q);
    if (g_cockpit) {
        double sag = clampd((g_nz - 1.0) * 0.010, -0.03, 0.07);
        V3 e{EYE.x - sag * 0.4, EYE.y - sag, EYE.z};
        cam.pos = ac.p + m3v(Ra, e);
        cam.F = m3v(Ra, V3{cos(COCK_PITCH), -sin(COCK_PITCH), 0});
        cam.U = m3v(Ra, V3{sin(COCK_PITCH), cos(COCK_PITCH), 0});
        cam.R = m3v(Ra, V3{0, 0, 1});
        camInit = false; FOC = Hd * COCK_FOC; g_shiftY = COCK_SHIFT;
        return;
    }
    FOC = Hd * 0.95; g_shiftY = 0;
    V3 f = qrot(ac.q, V3{1, 0, 0}), r = qrot(ac.q, V3{0, 0, 1});
    g_orbIdle += dt;
    if (g_orbIdle > 3.0) { double k = exp(-dt * 2.0); g_orbYaw *= k; g_orbPit *= k; }     // drift back behind the aircraft after a pause
    double Dd = AT->chaseD, Hh = AT->chaseH, dist = sqrt(Dd * Dd + Hh * Hh), pit0 = atan2(Hh, Dd);
    double yaw0 = atan2(-f.z, -f.x), yw = yaw0 + g_orbYaw, pt = clampd(pit0 + g_orbPit, -1.2, 1.45);
    V3 want = ac.p + V3{cos(pt) * cos(yw), sin(pt), cos(pt) * sin(yw)} * dist;
    V3 tgt = ac.p + f * (Dd * 0.35 * clampd(1.0 - fabs(g_orbYaw) / 1.2, 0.0, 1.0));
    if (!camInit) { camPosS = want; camLookS = tgt; camInit = true; }
    camPosS = camPosS + (want - camPosS) * (1 - exp(-dt * (g_orbIdle < 0.5 ? 14.0 : 6.0)));   // (airliner chase distance scales with the aircraft)
    camLookS = camLookS + (tgt - camLookS) * (1 - exp(-dt * 9.0));
    V3 p = camPosS; double gh = terrainH(p.x, p.z) + 3.0; if (p.y < gh) p.y = gh;
    cam.pos = p;
    V3 F = norm(camLookS - p), up{0, 1, 0};
    V3 R = cross(F, up);
    if (len(R) < 1e-3) R = r;
    R = norm(R);
    cam.F = F; cam.R = R; cam.U = cross(R, F);
}

// ============================ GAME FRAME / MAIN ===================================
static double g_pa = 0, g_pe = 0, g_pr = 0;
static void buildAircraftMeshes(int t) {
    Mesh* all[] = {&mBody, &mGlass, &mStabL, &mStabR, &mRudL, &mRudR, &mSpbk, &mNoseGear, &mMainL, &mMainR, &mCockpit, &mStick, &mThrottle, &mGearHandle, &mPilot, &mHudGlass, &mFuse};
    for (Mesh* m : all) { m->v.clear(); m->idx.clear(); }
    g_type = t; AT = &TYPES[t];
    if (t == 0) {
        EYE = V3{4.20, 1.02, 0.0}; PST = V3{4.78, -0.04, 0.0}; THR0 = V3{3.98, 0.0, 0.0}; THR_TRAVEL = 0.52; PAN_O = V3{4.90, 0.04, 0};
        buildF15(); buildCockpit();
    } else {
        static const V3 EYES[3] = {V3{9.9, 0.45, -0.52}, V3{9.5, 0.42, -0.50}, V3{22.8, 4.05, -0.55}};
        EYE = EYES[t - 1];
        PAN_O = EYE + V3{0.70, -0.98, 0};
        THR0 = V3{EYE.x + 0.55, 0, 0}; THR_TRAVEL = 0.22;
        PST = (t == 1) ? EYE + V3{0.42, -0.62, -0.40} : EYE + V3{0.50, -0.68, 0.0};
        buildAirliner(t - 1); buildCockpitAirliner(t - 1);
    }
}
static void uploadAircraft() {
    uploadMesh(mBody, gBody); uploadMesh(mGlass, gGlass); uploadMesh(mStabL, gStabL); uploadMesh(mStabR, gStabR);
    uploadMesh(mRudL, gRudL); uploadMesh(mRudR, gRudR); uploadMesh(mSpbk, gSpbk); uploadMesh(mNoseGear, gNose);
    uploadMesh(mMainL, gMainL); uploadMesh(mMainR, gMainR); uploadMesh(mCockpit, gCockpit); uploadMesh(mStick, gStick);
    uploadMesh(mThrottle, gThrottle); uploadMesh(mGearHandle, gGearH); uploadMesh(mPilot, gPilot);
    uploadMesh(mHudGlass, gHudGlass); uploadMesh(mFuse, gFuse);
}
static void selectAircraft(int t) {
    buildAircraftMeshes(t);
    uploadAircraft();
    g_startX = t == 0 ? 0.0 : 60.0;
    resetSim(); g_thr = 0; g_gearCmd = 1; g_flapCmd = 0; g_spCmd = 0; g_spbkPos = 0; g_pitchHold = 0; g_ap = false; g_rev = false;
    g_stickX = g_stickY = 0; g_pa = g_pe = g_pr = 0; camInit = false;
}
static void gameInit() {
    SUN = norm(V3{0.35, 0.62, -0.55});
    initTypes();
    findTowns();
    buildAircraftMeshes(0); buildWorld();
    cloudsInit(); resetSim();
    g_quality = QUALITY_START;
    glInitAll(); ringInit();
    hv.reserve(60000);
}
static double g_acc = 0, g_lastSpd = 0;
static void gameFrame(double dt, int iw, int ih, const Uint8* ks, double nowSec) {
    Wd = iw; Hd = ih;
    float u = (float)Hd / 100.f;
    g_time += (float)dt;

    // ---------- pilot inputs ----------
    double rAil = 0, rEl = 0, rRud = 0, brk = 0;
    for (int k = 0; k < 10; k++) if (fg[k].used) {
        Fng& f = fg[k];
        if (f.role == 1) {
            double R = 15 * u;
            rAil += curveIn((f.x - f.sx) / R);
            rEl += (g_inv ? -1 : 1) * curveIn((f.y - f.sy) / R);
        } else if (f.role == 3) rRud -= 1; else if (f.role == 4) rRud += 1; else if (f.role == 5) brk = 1;
    }
    if (ks) {
        if (ks[SDL_SCANCODE_A] || ks[SDL_SCANCODE_LEFT]) rAil -= 1;
        if (ks[SDL_SCANCODE_D] || ks[SDL_SCANCODE_RIGHT]) rAil += 1;
        if (ks[SDL_SCANCODE_W] || ks[SDL_SCANCODE_UP]) rEl -= 1;
        if (ks[SDL_SCANCODE_S] || ks[SDL_SCANCODE_DOWN]) rEl += 1;
        if (ks[SDL_SCANCODE_Q]) rRud -= 1;
        if (ks[SDL_SCANCODE_E]) rRud += 1;
        if (ks[SDL_SCANCODE_SPACE]) brk = 1;
        if (ks[SDL_SCANCODE_LSHIFT]) g_thr = clampd(g_thr + 0.6 * dt, 0, 1);
        if (ks[SDL_SCANCODE_LCTRL]) g_thr = clampd(g_thr - 0.6 * dt, 0, 1);
    }
    rAil = clampd(rAil, -1, 1); rEl = clampd(rEl, -1, 1); rRud = clampd(rRud, -1, 1);
    double Va, alpha, beta; airData(Va, alpha, beta);
    V3 fwd = qrot(ac.q, V3{1, 0, 0}), upv = qrot(ac.q, V3{0, 1, 0}), rgt = qrot(ac.q, V3{0, 0, 1});
    g_pitch = asin(clampd(fwd.y, -1, 1)); g_bank = atan2(-rgt.y, upv.y);

    // ---------- slow actuators (engine, gear, flaps, brake) at frame rate; flight surfaces run inside the physics loop ----------
    // autothrottle (airliners and fighter alike) holds the speed captured when AP was engaged
    if (g_ap) {
        double spdErr = g_apSpd - len(ac.v);
        g_thr = clampd(g_thr + dt * (0.018 * spdErr - 0.05 * (len(ac.v) - g_lastSpd) / fmax(dt, 1e-3) * 0.2), 0.0, AT->hasAB ? 0.85 : 0.97);
    }
    g_lastSpd = len(ac.v);
    double thrT = AT->hasAB ? clampd(g_thr / 0.85, 0, 1) : clampd(g_thr, 0, 1), abT = (AT->hasAB && g_thr > 0.88) ? 1.0 : 0.0;
    ctl.thr += (thrT - ctl.thr) * (1 - exp(-dt / (thrT > ctl.thr ? AT->spoolUp : AT->spoolDn)));
    ctl.ab += (abT - ctl.ab) * (1 - exp(-dt / 0.45));
    g_abFx = ctl.ab; ctl.brake = brk; ctl.rev = g_rev ? 1.0 : 0.0;
    g_gearPos += clampd(g_gearCmd - g_gearPos, -dt / (AT->fighter ? 5.0 : 9.0), dt / (AT->fighter ? 5.0 : 9.0)); ctl.gear = g_gearPos;
    ctl.flap += clampd(g_flapCmd - ctl.flap, -dt / 6.0, dt / 6.0);
    ctl.spbrk += clampd(g_spCmd - ctl.spbrk, -dt / 1.2, dt / 1.2); g_spbkPos = ctl.spbrk;
    // pilot commands are smoothed so a finger twitch is not a step input
    double fa = 1 - exp(-dt / AT->cmdTc);
    g_pa += (rAil - g_pa) * fa; g_pe += (rEl - g_pe) * fa; g_pr += (rRud - g_pr) * (1 - exp(-dt / (AT->cmdTc * 1.5)));
    g_stickX += (float)((rAil - g_stickX) * (1 - exp(-dt * 18.0)));
    g_stickY += (float)((rEl - g_stickY) * (1 - exp(-dt * 18.0)));
    g_thrDisp += (g_thr - g_thrDisp) * (1 - exp(-dt * 20.0));

    // ---------- physics: fixed 240 Hz; the fly-by-wire law and the surface servos run at the same fixed rate ----------
    const double H_STEP = 1.0 / 240.0;
    if (!paused && !crashed) {
        g_acc += dt; int n = 0;
        while (g_acc >= H_STEP && n < 12) {
            double oEl, oAil, oRud;
            flyByWire(g_pe, g_pa, g_pr, g_assist, H_STEP, oEl, oAil, oRud);
            const double kk = 1 - exp(-H_STEP * (AT->fighter ? 16.0 : 9.0)), rate = (AT->fighter ? 3.5 : 1.4) * H_STEP;          // servo lag + hydraulic rate limit
            ctl.elev += clampd((oEl - ctl.elev) * kk, -rate, rate);
            ctl.ail += clampd((oAil - ctl.ail) * kk, -rate, rate);
            ctl.rud += clampd((oRud - ctl.rud) * kk, -rate, rate);
            rk4(H_STEP); g_acc -= H_STEP; n++;
            if (checkCrash()) { crashed = true; break; }
        }
        if (g_acc > H_STEP * 2) g_acc = fmod(g_acc, H_STEP);      // drop backlog instead of spiralling
    }

    // ---------- render (3D scene at reduced resolution, then FXAA upscale; overlay at full resolution) ----------
    static const double QSCALE[3] = {1.0, 0.86, 0.72};
    int sw, sh; bool off = fboBegin(iw, ih, RENDER_SCALE * QSCALE[g_quality < 0 ? 0 : (g_quality > 2 ? 2 : g_quality)], sw, sh);
    Wd = sw; Hd = sh; u = (float)Hd / 100.f;
    glViewport(0, 0, sw, sh);
    glDepthMask(GL_TRUE); glClear(GL_DEPTH_BUFFER_BIT);
    updateCamera(dt); buildVP();
    drawSky(); drawTerrain(); drawObjects(g_cockpit); drawClouds(); if (AT->fighter) drawFlames();
    hv.clear();
    if (g_cockpit) {
        drawCockpitStatic();
        if (AT->fighter) drawPanel2D(); else drawPanelAirliner();
        flushHUD();
        drawCockpitMoving();
    }
    drawGlass(g_cockpit);
    SDL_Color wh = C(255, 255, 255);
    char buf[64];
    if (g_cockpit && AT->fighter) {
        float a, b, c, d;
        if (combinerRect(a, b, c, d)) { hv.clear(); drawHUDSym(a, b, c, d); flushHUD(true, a - 2, b - 2, c + 2, d + 2); }
    } else if (!g_cockpit) {
        float fx, fy;
        if (Va > 3 && project(ac.p + ac.v * 80.0, fx, fy)) {
            SDL_Color gcol = C(110, 255, 140);
            hRing(fx, fy, 1.4f * u, 0.3f * u, gcol, 20);
            hLine(fx - 3.2f * u, fy, fx - 1.4f * u, fy, 0.3f * u, gcol); hLine(fx + 1.4f * u, fy, fx + 3.2f * u, fy, 0.3f * u, gcol);
            hLine(fx, fy - 1.4f * u, fx, fy - 2.6f * u, 0.3f * u, gcol);
        }
    }
    hv.clear();
    if (off) {                                    // back to the screen: tap hot-spots computed in scene pixels need rescaling
        float k = (float)iw / (float)sw;
        for (int i = 0; i < nHot; i++) { hot[i].x *= k; hot[i].y *= k; hot[i].r *= k; }
        fboEnd(iw, ih);
    }
    Wd = iw; Hd = ih; u = (float)Hd / 100.f;
    glViewport(0, 0, iw, ih);
    if (!g_cockpit) {
        snprintf(buf, sizeof buf, "SPD %d KT", (int)(len(ac.v) * 1.944)); hText(buf, 2 * u, 2 * u, 1.1f * u, wh);
        snprintf(buf, sizeof buf, "ALT %d FT", (int)fmax(0.0, (ac.p.y - BASE_Y - 2.0) * 3.281)); hText(buf, 2 * u, 8 * u, 1.1f * u, wh);
        snprintf(buf, sizeof buf, "MACH %.2f  G %.1f", g_mach, g_nz); hText(buf, 2 * u, 14 * u, 1.1f * u, wh);
    }
    snprintf(buf, sizeof buf, "FPS %d  Q%d", (int)g_fps, g_quality); hText(buf, (float)Wd * 0.5f, 1.2f * u, 0.8f * u, C(200, 200, 200), 1);
    hText(AT->name, (float)Wd * 0.5f, 4.2f * u, 0.8f * u, C(150, 220, 255), 1);
    if (alpha > AT->aLim - 0.02 && Va > 20 && agl() > 4 && (((int)(nowSec * 4)) & 1)) hText("STALL", (float)Wd * 0.5f, 22 * u, 2.6f * u, C(255, 70, 50), 1);
    if (crashed) {
        hText("CRASHED", (float)Wd * 0.5f, 36 * u, 4.0f * u, C(255, 70, 50), 1);
        hText("TAP RESET", (float)Wd * 0.5f, 54 * u, 2.2f * u, wh, 1);
    } else if (paused) hText("PAUSED", (float)Wd * 0.5f, 40 * u, 4.0f * u, wh, 1);
    drawControls();
    flushHUD();
}

#ifndef SKYFORGE_NO_MAIN
int main(int argc, char* argv[]) {
    (void)argc; (void)argv;
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
    if (SDL_Init(SDL_INIT_VIDEO) != 0) return 1;
    SDL_DisplayMode dm; SDL_GetDesktopDisplayMode(0, &dm);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 2);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
    for (int attempt = 0; attempt < 2 && !glctx; attempt++) {
        if (attempt == 0 && MSAA > 0) { SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 1); SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, MSAA); }
        else { SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, 0); SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, 0); }
        win = SDL_CreateWindow("Skyforge", SDL_WINDOWPOS_UNDEFINED, SDL_WINDOWPOS_UNDEFINED, dm.w, dm.h,
                               SDL_WINDOW_OPENGL | SDL_WINDOW_FULLSCREEN | SDL_WINDOW_SHOWN);
        if (!win) continue;
        glctx = SDL_GL_CreateContext(win);
        if (!glctx) { SDL_DestroyWindow(win); win = nullptr; }
    }
    if (!glctx) return 2;
    SDL_GL_SetSwapInterval(1);
    gameInit();

    const double freq = (double)SDL_GetPerformanceFrequency();
    Uint64 last = SDL_GetPerformanceCounter();
    bool running = true;
    int slow = 0;
    const double TARGET = 1.0 / TARGET_FPS;
    while (running) {
        SDL_Event e;
        while (SDL_PollEvent(&e)) {
            if (e.type == SDL_QUIT) running = false;
            else if (e.type == SDL_KEYDOWN) {
                SDL_Scancode sc = e.key.keysym.scancode;
                if (sc == SDL_SCANCODE_ESCAPE || sc == SDL_SCANCODE_AC_BACK) running = false;
                else if (sc == SDL_SCANCODE_C) doButton(0);
                else if (sc == SDL_SCANCODE_R) doButton(3);
                else if (sc == SDL_SCANCODE_P) doButton(5);
                else if (sc == SDL_SCANCODE_G) doButton(6);
                else if (sc == SDL_SCANCODE_F) doButton(7);
                else if (sc == SDL_SCANCODE_B) doButton(8);
            } else if (e.type == SDL_FINGERDOWN) onDown(e.tfinger.fingerId, (float)(e.tfinger.x * Wd), (float)(e.tfinger.y * Hd));
            else if (e.type == SDL_FINGERMOTION) {
                Fng* f = findF(e.tfinger.fingerId);
                if (f) {
                    float nx = (float)(e.tfinger.x * Wd), ny = (float)(e.tfinger.y * Hd);
                    if (f->role == 0 && !g_cockpit) { g_orbYaw -= (nx - f->x) * 0.006 * 100.0 / Hd; g_orbPit += (ny - f->y) * 0.006 * 100.0 / Hd; g_orbPit = clampd(g_orbPit, -1.5, 1.5); g_orbIdle = 0; }
                    f->x = nx; f->y = ny; if (f->role == 2) setThr(f->y);
                }
            } else if (e.type == SDL_FINGERUP) { Fng* f = findF(e.tfinger.fingerId); if (f) f->used = false; }
        }
        Uint64 now = SDL_GetPerformanceCounter();
        double dt = (now - last) / freq; last = now;
        if (dt > 0.05) dt = 0.05;
        if (dt > 1e-5) g_fps += (1.0 / dt - g_fps) * 0.05;
        // adaptive quality: drop detail if we cannot hold ~60 fps
        // (judged on the smoothed frame rate for several seconds, so vsync jitter on a 120/144 Hz panel cannot trigger it)
        static double lowT = 0, goodT = 0;
        if (g_fps < 49.0) { lowT += dt; goodT = 0; } else { lowT = fmax(lowT - dt, 0.0); goodT += dt; }
        if (lowT > 3.0 && g_quality < 2) { g_quality++; lowT = 0; goodT = -25.0; }
        else if (goodT > 20.0 && g_quality > 0) { g_quality--; goodT = -30.0; }          // try the better quality again after a long smooth spell
        int iw, ih; SDL_GL_GetDrawableSize(win, &iw, &ih);
        gameFrame(dt, iw, ih, SDL_GetKeyboardState(nullptr), (double)now / freq);
        SDL_GL_SwapWindow(win);
        // 60 fps limiter (the display may run at 120/144 Hz)
        for (;;) {
            double el = (SDL_GetPerformanceCounter() - now) / freq;
            if (el >= TARGET - 0.0004) break;
            if (TARGET - el > 0.0035) SDL_Delay((Uint32)((TARGET - el - 0.0025) * 1000.0));
        }
    }
    SDL_GL_DeleteContext(glctx);
    if (win) SDL_DestroyWindow(win);
    SDL_Quit();
    return 0;
}
#endif
