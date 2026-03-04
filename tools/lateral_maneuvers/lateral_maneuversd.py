#!/usr/bin/env python3
"""
Lateral maneuver daemon — three modes for profiling lateral performance.

Mode 1 (Highway): Detect-lock-hold on natural curves. Safe around traffic.
  Monitors actual vehicle curvature. When a steady curve is detected
  (constant curvature for DETECT_SECONDS), locks and holds it for HOLD_SECONDS.

Mode 2 (Scripted): Iterate through scripted maneuvers. EMPTY SPACE ONLY.
  Executes parking-lot and empty-road maneuvers (circles, S-curves, steps,
  sinusoids, ramps) to systematically profile lateral response.
  Selected via LateralManeuverScripted param.

Mode 3 (Road-Safe): Step response on normal roads. Safe around traffic.
  Commands small curvature deltas on top of current road curvature to measure
  wind-up/wind-down response. Stays within lane at 30-45 mph.
  Selected via LateralManeuverRoadSafe param.
"""
import collections
import math
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

from cereal import messaging, car
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

# curve detection (highway mode)
MIN_CURVATURE = 0.0015      # 1/m (~667m radius), ignores micro-curves
MAX_CURVATURE_STD = 0.001   # 1/m, max std to consider "steady"
MAX_HALF_DRIFT = 0.0005     # 1/m, max diff between first/second half means (rejects curve entry/exit)
DETECT_SECONDS = 2.0        # seconds of steady curvature to trigger
MIN_SPEED = 5.0             # m/s (~11 mph)

# hold phase
HOLD_SECONDS = 2.0          # how long to hold the locked curvature

# cooldown
COOLDOWN_SECONDS = 3.0      # wait between segments

DETECT_FRAMES = int(DETECT_SECONDS / DT_MDL)
HOLD_FRAMES = int(HOLD_SECONDS / DT_MDL)
COOLDOWN_FRAMES = int(COOLDOWN_SECONDS / DT_MDL)

# lateral accel limit for scripted maneuvers (ISO 11270)
MAX_LATERAL_ACCEL = 3.0  # m/s^2

# bins for grouping comparable highway curves (same bins as lateral_score.py)
SPEED_BINS = [0, 5, 10, 15, 20, 25, 30, 35, 45]       # m/s
CURVATURE_BINS = [0, 0.002, 0.005, 0.01, 0.02, 0.05]   # 1/m (absolute)


def bin_label(value, bins):
  """Find which bin a value falls into, return label string."""
  for i in range(len(bins) - 1):
    if bins[i] <= value < bins[i + 1]:
      return f'{bins[i]}-{bins[i + 1]}'
  return f'{bins[-1]}+'


@dataclass
class Maneuver:
  description: str
  min_speed: float     # m/s
  max_speed: float     # m/s
  duration: float      # seconds
  curvature_fn: Callable[[float, float], float]  # (time, max_curvature) -> curvature
  relative: bool = False  # if True, curvature_fn returns delta from baseline (road-safe mode)
  target_speed: float = 0.0  # m/s, 0 = no speed override (car uses cruise setpoint)


def max_curvature_for_speed(v_ego: float) -> float:
  """Max curvature at current speed: κ = a_lat_max / v²"""
  if v_ego < 1.0:
    return 0.08  # cap for near-zero speeds
  return MAX_LATERAL_ACCEL / (v_ego ** 2)


# Parking lot maneuvers — openpilot controls speed to 3 m/s (6.7 mph).
# At 3 m/s: κ=0.06 → a_lat=0.54 m/s², R=16.7m.
# Longest straight run (S-curve + cooldown): ~15.9m.
# Total per loop (11 maneuvers + cooldowns): ~60m.
# Minimum free space: ~20m × 20m.
_target = 3.0   # m/s (6.7 mph), commanded via desiredSpeed
_kstep = 0.06   # 1/m (R=16.7m), a_lat=1.5 m/s² at 5 m/s
_krev = 0.04    # 1/m (R=25m), a_lat=1.0 m/s² at 5 m/s
_kmax_eps = 0.5 # 1/m, extreme curvature to saturate EPS (clip_curvature limits actual rate)
PARKING_LOT_MANEUVERS = [
  # EPS saturation pulses (0.7s, extreme curvature — reveals max EPS rate)
  Maneuver("EPS max R", 2.0, 5.0, 0.7, lambda t, _kmax, k=_kmax_eps: k, target_speed=_target),
  Maneuver("EPS max L", 2.0, 5.0, 0.7, lambda t, _kmax, k=_kmax_eps: -k, target_speed=_target),
  Maneuver("EPS max R", 2.0, 5.0, 0.7, lambda t, _kmax, k=_kmax_eps: k, target_speed=_target),
  Maneuver("EPS max L", 2.0, 5.0, 0.7, lambda t, _kmax, k=_kmax_eps: -k, target_speed=_target),
  # Step up: 0.3s baseline, then step to κ for 1.2s (disp~1.1m)
  Maneuver("Step up", 2.0, 5.0, 1.5, lambda t, _kmax, k=_kstep: 0.0 if t < 0.3 else k, target_speed=_target),
  Maneuver("Step up", 2.0, 5.0, 1.5, lambda t, _kmax, k=_kstep: 0.0 if t < 0.3 else k, target_speed=_target),
  Maneuver("Step up", 2.0, 5.0, 1.5, lambda t, _kmax, k=_kstep: 0.0 if t < 0.3 else k, target_speed=_target),
  # Step down: 0.3s lead-in, hold κ for 1.0s, then step to 0 for 0.7s
  Maneuver("Step down", 2.0, 5.0, 2.0, lambda t, _kmax, k=_kstep: 0.0 if t < 0.3 else (k if t < 1.3 else 0.0), target_speed=_target),
  Maneuver("Step down", 2.0, 5.0, 2.0, lambda t, _kmax, k=_kstep: 0.0 if t < 0.3 else (k if t < 1.3 else 0.0), target_speed=_target),
  Maneuver("Step down", 2.0, 5.0, 2.0, lambda t, _kmax, k=_kstep: 0.0 if t < 0.3 else (k if t < 1.3 else 0.0), target_speed=_target),
  # S-curve reversal: 0.3s lead-in, +κ for 1.0s, then -κ for 1.0s
  Maneuver("S-curve reversal", 2.0, 5.0, 2.3, lambda t, _kmax, k=_krev: 0.0 if t < 0.3 else (k if t < 1.3 else -k), target_speed=_target),
  Maneuver("S-curve reversal", 2.0, 5.0, 2.3, lambda t, _kmax, k=_krev: 0.0 if t < 0.3 else (k if t < 1.3 else -k), target_speed=_target),
  Maneuver("S-curve reversal", 2.0, 5.0, 2.3, lambda t, _kmax, k=_krev: 0.0 if t < 0.3 else (k if t < 1.3 else -k), target_speed=_target),
  # Doublet 0.5Hz: half-cycle +κ then half-cycle -κ (centered)
  Maneuver("Doublet 0.5Hz", 2.0, 5.0, 2.0,
           lambda t, _kmax, k=_krev: k * math.sin(math.pi * t) if t < 1.0 else -k * math.sin(math.pi * (t - 1.0)), target_speed=_target),
  Maneuver("Doublet 0.5Hz", 2.0, 5.0, 2.0,
           lambda t, _kmax, k=_krev: k * math.sin(math.pi * t) if t < 1.0 else -k * math.sin(math.pi * (t - 1.0)), target_speed=_target),
]

# Empty road maneuvers (15-30 m/s, curvature scaled to speed)
EMPTY_ROAD_MANEUVERS = [
  Maneuver(
    description="Step from straight",
    min_speed=20.0, max_speed=30.0, duration=3.0,
    curvature_fn=lambda t, kmax: 0.5 * kmax,
  ),
  Maneuver(
    description="Pulse (step + release)",
    min_speed=15.0, max_speed=25.0, duration=3.0,
    curvature_fn=lambda t, kmax: 0.5 * kmax if t < 1.5 else 0.0,
  ),
  Maneuver(
    description="Doublet 0.3Hz",
    min_speed=20.0, max_speed=30.0, duration=10.0 / 3,
    curvature_fn=lambda t, kmax, hp=5.0 / 3: (0.5 * kmax * math.sin(math.pi * t / hp)) if t < hp else (-0.5 * kmax * math.sin(math.pi * (t - hp) / hp)),
  ),
  Maneuver(
    description="Doublet 0.5Hz",
    min_speed=20.0, max_speed=30.0, duration=2.0,
    curvature_fn=lambda t, kmax: (0.5 * kmax * math.sin(math.pi * t)) if t < 1.0 else (-0.5 * kmax * math.sin(math.pi * (t - 1.0))),
  ),
  Maneuver(
    description="Ramp (linear increase)",
    min_speed=15.0, max_speed=25.0, duration=5.0,
    curvature_fn=lambda t, kmax: (0.8 * kmax * t / 3.0) if t < 3.0 else 0.8 * kmax,
  ),
]

# Road-safe maneuvers: small curvature deltas on top of current road curvature.
# Safe on any road — lateral displacement stays within lane.
#
# Physics: lateral_displacement = 0.5 * kappa * v^2 * t_hold^2
# Budget: max 0.3m displacement (lane is 3.7m wide, half-lane 1.85m)
#
# At 30 mph (13.4 m/s, v²=180): dk=0.0016, disp=0.21m, a_lat=0.29 m/s²
# At 40 mph (17.9 m/s, v²=320): dk=0.0009, disp=0.21m, a_lat=0.29 m/s²
# At 50 mph (22.4 m/s, v²=502): dk=0.0006, disp=0.22m, a_lat=0.30 m/s²
# At 60 mph (26.8 m/s, v²=718): dk=0.0004, disp=0.21m, a_lat=0.29 m/s²
#
# Hold times kept short (~1-1.2s) because the steering response (200-500ms rise time)
# IS the measurement. controlsd ramp is only ~55ms at these deltas — not the bottleneck.
_dk30 = 0.0016   # 1/m, a_lat=0.29 m/s² at 30 mph
_dk40 = 0.0009   # 1/m, a_lat=0.29 m/s² at 40 mph
_dk50 = 0.0006   # 1/m, a_lat=0.30 m/s² at 50 mph
_dk60 = 0.0004   # 1/m, a_lat=0.29 m/s² at 60 mph

# curvature stabilization before starting relative maneuvers
STABLE_SECONDS = 0.5
STABLE_FRAMES = int(STABLE_SECONDS / DT_MDL)
STABLE_STD_THRESHOLD = 0.0001  # 1/m

# 70 mph road-safe
_dk70 = 0.0003   # 1/m, a_lat=0.29 m/s² at 70 mph (v^2=980)

# 2x amplitude for amplitude sweep
_dk30_2x = 0.0032
_dk40_2x = 0.0018
_dk50_2x = 0.0012
_dk60_2x = 0.0008
_dk70_2x = 0.0006

# doublet dk values
_dkd30 = 0.0012
_dkd40 = 0.0007
_dkd50 = 0.00045
_dkd60 = 0.0003
_dkd70 = 0.0002

# EPS saturation delta for road-safe mode — extreme curvature delta to max out EPS rate.
# clip_curvature limits the actual ramp rate, so this is safe. 0.7s duration.
_dk_eps30 = 0.05   # at 30 mph: a_lat=9.0 m/s² (clipped to 3.0 by controlsd)
_dk_eps40 = 0.03   # at 40 mph: a_lat=9.6 m/s² (clipped)
_dk_eps50 = 0.02   # at 50 mph: a_lat=10.0 m/s² (clipped)
_dk_eps60 = 0.014  # at 60 mph: a_lat=10.0 m/s² (clipped)
_dk_eps70 = 0.01   # at 70 mph: a_lat=9.8 m/s² (clipped)

# POC staircase amplitudes at 50 mph — bottleneck identification.
# At 50 mph (v²=502): controlsd wind-up rate = 5.0/502 = 0.00996 1/m/s
#   1x: dk=0.0006, controlsd ramp 60ms,  a_lat=0.30 m/s², disp=0.22m
#   3x: dk=0.0018, controlsd ramp 181ms, a_lat=0.90 m/s², disp=0.36m
#   6x: dk=0.0036, controlsd ramp 361ms, a_lat=1.81 m/s², disp=0.63m
# If actual rise time matches controlsd ramp → controlsd is bottleneck.
# If actual rise time exceeds it → EPS is bottleneck.
_poc_1x = _dk50           # 0.0006
_poc_3x = 0.0018          # 3x road-safe
_poc_6x = 0.0036          # 6x road-safe, a_lat=1.81 m/s² (under ISO 3.0)


def _multi_step(t, _k, dk=_dk60):
  """3 on/off pulses: 0.3s lead-in, then 3× (0.7s on / 0.7s off), 0.6s settling."""
  if t < 0.3:
    return 0.0
  tp = t - 0.3
  if tp < 0.7:
    return dk
  if tp < 1.4:
    return 0.0
  if tp < 2.1:
    return dk
  if tp < 2.8:
    return 0.0
  if tp < 3.5:
    return dk
  if tp < 4.2:
    return 0.0
  return 0.0


def _multi_step_30(t, _k, dk=_dk30):
  return _multi_step(t, _k, dk)


def _multi_step_40(t, _k, dk=_dk40):
  return _multi_step(t, _k, dk)


def _multi_step_50(t, _k, dk=_dk50):
  return _multi_step(t, _k, dk)


def _multi_step_70(t, _k, dk=_dk70):
  return _multi_step(t, _k, dk)


# Frequency chirp: sine sweep 0.1-2.0 Hz over 30s at road-safe amplitude.
# Gives complete Bode plot (gain + phase vs frequency) in one run.
# Max lateral displacement ~0.8m at lowest frequency (0.1 Hz at 50 mph).
#
# Amplitude staircase: 5 steps at 1×/3×/5×/7×/10× dk, each held 2s.
# Top level reaches ~3.0 m/s² lateral accel (ISO limit). EMPTY ROAD ONLY.
# Finds where EPS torque/rate saturates vs where software jerk limits dominate.
# Max lateral displacement ~4m at top level — needs empty straight road.
def _chirp(t, _kmax, dk, f_start=0.1, f_end=2.0, duration=30.0):
  """Linear frequency sweep from f_start to f_end Hz."""
  phase = 2 * math.pi * (f_start * t + (f_end - f_start) * t * t / (2 * duration))
  return dk * math.sin(phase)


_STAIR_LEVELS = (1, 3, 5, 7, 10)
_STAIR_STEP = 2.0  # seconds per level (0.3s baseline + 1.7s hold)


def _staircase(t, _kmax, dk):
  """Amplitude staircase: 5 increasing levels, each 0.3s baseline then 1.7s hold."""
  idx = int(t / _STAIR_STEP)
  if idx >= len(_STAIR_LEVELS):
    return 0.0
  t_in = t - idx * _STAIR_STEP
  return 0.0 if t_in < 0.3 else dk * _STAIR_LEVELS[idx]


def _chirp_30(t, _kmax): return _chirp(t, _kmax, _dk30)
def _chirp_40(t, _kmax): return _chirp(t, _kmax, _dk40)
def _chirp_50(t, _kmax): return _chirp(t, _kmax, _dk50)
def _chirp_60(t, _kmax): return _chirp(t, _kmax, _dk60)
def _chirp_70(t, _kmax): return _chirp(t, _kmax, _dk70)


def _staircase_30(t, _kmax): return _staircase(t, _kmax, _dk30)
def _staircase_40(t, _kmax): return _staircase(t, _kmax, _dk40)
def _staircase_50(t, _kmax): return _staircase(t, _kmax, _dk50)
def _staircase_60(t, _kmax): return _staircase(t, _kmax, _dk60)
def _staircase_70(t, _kmax): return _staircase(t, _kmax, _dk70)


# POC: repeatable pulse profiling for empty straight road with real-world disturbances.
# High-dk return-to-zero pulses at 40 mph, 10 repeats per direction.
#
# Why 40 mph: above Harald's 30 mph stability threshold, but controlsd jerk limit is
# permissive (5.0/320 = 0.0156 1/m/s), so car hardware is the bottleneck — which is
# what we want to measure. 10 repeats give mean +/- std for repeatability assessment.
#
# Why dk=0.004 (not 0.0006): wind gusts produce 0.2-0.5 m/s^2 lateral disturbance.
# At dk=0.0006 the signal (0.30 m/s^2) is IN the noise. At dk=0.004 the signal
# (1.28 m/s^2) is 3-6x above it. Each pulse returns to zero — no cumulative drift.
#
# At 40 mph (17.9 m/s, v^2=320):
#   a_lat = 1.28 m/s^2 (well under ISO 3.0)
#   displacement = 0.64m per pulse (safe on empty road)
#   controlsd ramp = 0.26s (visible in report — distinguishes controlsd vs car)
#
# Pulse shape: 0.3s baseline, 1.0s hold, 0.7s return to zero = 2.0s total.
# With 3s cooldown: 20 pulses x 5s = 100s per loop.
_dk_poc = 0.004
POC_MANEUVERS = (
  [Maneuver("Pulse R 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk_poc: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True)] * 10 +
  [Maneuver("Pulse L 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk_poc: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True)] * 10
)

# 30 mph: 12.0-16.0 m/s, 40 mph: 16.0-20.0 m/s, 50 mph: 20.0-25.0 m/s, 60 mph: 25.0-29.0 m/s, 70 mph: 29.0-34.0 m/s
ROAD_SAFE_MANEUVERS = [
  # --- 30 mph ---
  Maneuver("EPS max R 30mph", 12.0, 16.0, 0.7, lambda t, _k, dk=_dk_eps30: dk, relative=True),
  Maneuver("EPS max L 30mph", 12.0, 16.0, 0.7, lambda t, _k, dk=_dk_eps30: -dk, relative=True),
  Maneuver("Step up 30mph", 12.0, 16.0, 1.5, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 30mph", 12.0, 16.0, 1.5, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 30mph", 12.0, 16.0, 1.5, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up left 30mph", 12.0, 16.0, 1.5, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 30mph", 12.0, 16.0, 1.5, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 30mph", 12.0, 16.0, 1.5, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step down 30mph", 12.0, 16.0, 2.0, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 30mph", 12.0, 16.0, 2.0, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 30mph", 12.0, 16.0, 2.0, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 30mph", 12.0, 16.0, 2.0, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 30mph", 12.0, 16.0, 2.0, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 30mph", 12.0, 16.0, 2.0, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Reversal 30mph", 12.0, 16.0, 2.3, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 30mph", 12.0, 16.0, 2.3, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 30mph", 12.0, 16.0, 2.3, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Multi-step 30mph", 12.0, 16.0, 5.1, _multi_step_30, relative=True),
  Maneuver("Multi-step 30mph", 12.0, 16.0, 5.1, _multi_step_30, relative=True),
  Maneuver("Doublet 0.5Hz 30mph", 12.0, 16.0, 2.0,
           lambda t, _k, dk=_dkd30: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Doublet 0.5Hz 30mph", 12.0, 16.0, 2.0,
           lambda t, _k, dk=_dkd30: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Ramp 30mph", 12.0, 16.0, 2.3, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Ramp 30mph", 12.0, 16.0, 2.3, lambda t, _k, dk=_dk30: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Step up 2x 30mph", 12.0, 16.0, 1.2, lambda t, _k, dk=_dk30_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 2x 30mph", 12.0, 16.0, 1.2, lambda t, _k, dk=_dk30_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Chirp 0.1-2Hz 30mph", 12.0, 16.0, 30.0, _chirp_30, relative=True),
  Maneuver("Staircase 30mph", 12.0, 16.0, 10.0, _staircase_30, relative=True),
  # --- 40 mph ---
  Maneuver("EPS max R 40mph", 16.0, 20.0, 0.7, lambda t, _k, dk=_dk_eps40: dk, relative=True),
  Maneuver("EPS max L 40mph", 16.0, 20.0, 0.7, lambda t, _k, dk=_dk_eps40: -dk, relative=True),
  Maneuver("Step up 40mph", 16.0, 20.0, 1.5, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 40mph", 16.0, 20.0, 1.5, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 40mph", 16.0, 20.0, 1.5, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up left 40mph", 16.0, 20.0, 1.5, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 40mph", 16.0, 20.0, 1.5, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 40mph", 16.0, 20.0, 1.5, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step down 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 40mph", 16.0, 20.0, 2.0, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Reversal 40mph", 16.0, 20.0, 2.3, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 40mph", 16.0, 20.0, 2.3, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 40mph", 16.0, 20.0, 2.3, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Multi-step 40mph", 16.0, 20.0, 5.1, _multi_step_40, relative=True),
  Maneuver("Multi-step 40mph", 16.0, 20.0, 5.1, _multi_step_40, relative=True),
  Maneuver("Doublet 0.5Hz 40mph", 16.0, 20.0, 2.0,
           lambda t, _k, dk=_dkd40: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Doublet 0.5Hz 40mph", 16.0, 20.0, 2.0,
           lambda t, _k, dk=_dkd40: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Ramp 40mph", 16.0, 20.0, 2.3, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Ramp 40mph", 16.0, 20.0, 2.3, lambda t, _k, dk=_dk40: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Step up 2x 40mph", 16.0, 20.0, 1.2, lambda t, _k, dk=_dk40_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 2x 40mph", 16.0, 20.0, 1.2, lambda t, _k, dk=_dk40_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Chirp 0.1-2Hz 40mph", 16.0, 20.0, 30.0, _chirp_40, relative=True),
  Maneuver("Staircase 40mph", 16.0, 20.0, 10.0, _staircase_40, relative=True),
  # --- 50 mph ---
  Maneuver("EPS max R 50mph", 20.0, 25.0, 0.7, lambda t, _k, dk=_dk_eps50: dk, relative=True),
  Maneuver("EPS max L 50mph", 20.0, 25.0, 0.7, lambda t, _k, dk=_dk_eps50: -dk, relative=True),
  Maneuver("Step up 50mph", 20.0, 25.0, 1.5, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 50mph", 20.0, 25.0, 1.5, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 50mph", 20.0, 25.0, 1.5, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up left 50mph", 20.0, 25.0, 1.5, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 50mph", 20.0, 25.0, 1.5, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 50mph", 20.0, 25.0, 1.5, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step down 50mph", 20.0, 25.0, 2.0, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 50mph", 20.0, 25.0, 2.0, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 50mph", 20.0, 25.0, 2.0, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 50mph", 20.0, 25.0, 2.0, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 50mph", 20.0, 25.0, 2.0, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 50mph", 20.0, 25.0, 2.0, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Reversal 50mph", 20.0, 25.0, 2.3, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 50mph", 20.0, 25.0, 2.3, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 50mph", 20.0, 25.0, 2.3, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Multi-step 50mph", 20.0, 25.0, 5.1, _multi_step_50, relative=True),
  Maneuver("Multi-step 50mph", 20.0, 25.0, 5.1, _multi_step_50, relative=True),
  Maneuver("Doublet 0.5Hz 50mph", 20.0, 25.0, 2.0,
           lambda t, _k, dk=_dkd50: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Doublet 0.5Hz 50mph", 20.0, 25.0, 2.0,
           lambda t, _k, dk=_dkd50: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Ramp 50mph", 20.0, 25.0, 2.3, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Ramp 50mph", 20.0, 25.0, 2.3, lambda t, _k, dk=_dk50: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Step up 2x 50mph", 20.0, 25.0, 1.2, lambda t, _k, dk=_dk50_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 2x 50mph", 20.0, 25.0, 1.2, lambda t, _k, dk=_dk50_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Chirp 0.1-2Hz 50mph", 20.0, 25.0, 30.0, _chirp_50, relative=True),
  Maneuver("Staircase 50mph", 20.0, 25.0, 10.0, _staircase_50, relative=True),
  # --- 60 mph ---
  Maneuver("EPS max R 60mph", 25.0, 29.0, 0.7, lambda t, _k, dk=_dk_eps60: dk, relative=True),
  Maneuver("EPS max L 60mph", 25.0, 29.0, 0.7, lambda t, _k, dk=_dk_eps60: -dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up left 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.3, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.3, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.3, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Multi-step 60mph", 25.0, 29.0, 5.1, _multi_step, relative=True),
  Maneuver("Multi-step 60mph", 25.0, 29.0, 5.1, _multi_step, relative=True),
  Maneuver("Doublet 0.5Hz 60mph", 25.0, 29.0, 2.0,
           lambda t, _k, dk=_dkd60: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Doublet 0.5Hz 60mph", 25.0, 29.0, 2.0,
           lambda t, _k, dk=_dkd60: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Ramp 60mph", 25.0, 29.0, 2.3, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Ramp 60mph", 25.0, 29.0, 2.3, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Step up 2x 60mph", 25.0, 29.0, 1.2, lambda t, _k, dk=_dk60_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 2x 60mph", 25.0, 29.0, 1.2, lambda t, _k, dk=_dk60_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Chirp 0.1-2Hz 60mph", 25.0, 29.0, 30.0, _chirp_60, relative=True),
  Maneuver("Staircase 60mph", 25.0, 29.0, 10.0, _staircase_60, relative=True),
  # --- 70 mph ---
  Maneuver("EPS max R 70mph", 29.0, 34.0, 0.7, lambda t, _k, dk=_dk_eps70: dk, relative=True),
  Maneuver("EPS max L 70mph", 29.0, 34.0, 0.7, lambda t, _k, dk=_dk_eps70: -dk, relative=True),
  Maneuver("Step up 70mph", 29.0, 34.0, 1.5, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 70mph", 29.0, 34.0, 1.5, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 70mph", 29.0, 34.0, 1.5, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up left 70mph", 29.0, 34.0, 1.5, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 70mph", 29.0, 34.0, 1.5, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step up left 70mph", 29.0, 34.0, 1.5, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else -dk, relative=True),
  Maneuver("Step down 70mph", 29.0, 34.0, 2.0, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 70mph", 29.0, 34.0, 2.0, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 70mph", 29.0, 34.0, 2.0, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 70mph", 29.0, 34.0, 2.0, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 70mph", 29.0, 34.0, 2.0, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down left 70mph", 29.0, 34.0, 2.0, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (-dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Reversal 70mph", 29.0, 34.0, 2.3, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 70mph", 29.0, 34.0, 2.3, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Reversal 70mph", 29.0, 34.0, 2.3, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else (dk if t < 1.3 else -dk), relative=True),
  Maneuver("Multi-step 70mph", 29.0, 34.0, 5.1, _multi_step_70, relative=True),
  Maneuver("Multi-step 70mph", 29.0, 34.0, 5.1, _multi_step_70, relative=True),
  Maneuver("Doublet 0.5Hz 70mph", 29.0, 34.0, 2.0,
           lambda t, _k, dk=_dkd70: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Doublet 0.5Hz 70mph", 29.0, 34.0, 2.0,
           lambda t, _k, dk=_dkd70: dk * math.sin(math.pi * t) if t < 1.0 else -dk * math.sin(math.pi * (t - 1.0)), relative=True),
  Maneuver("Ramp 70mph", 29.0, 34.0, 2.3, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Ramp 70mph", 29.0, 34.0, 2.3, lambda t, _k, dk=_dk70: 0.0 if t < 0.3 else dk * min((t - 0.3) / 1.5, 1.0), relative=True),
  Maneuver("Step up 2x 70mph", 29.0, 34.0, 1.2, lambda t, _k, dk=_dk70_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 2x 70mph", 29.0, 34.0, 1.2, lambda t, _k, dk=_dk70_2x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Chirp 0.1-2Hz 70mph", 29.0, 34.0, 30.0, _chirp_70, relative=True),
  Maneuver("Staircase 70mph", 29.0, 34.0, 10.0, _staircase_70, relative=True),
]

# POC: Bottleneck identification at 50 mph on straight empty road.
# 8 maneuvers, ~1 min driving. Each maneuver is independent (cooldown resets heading).
# Increasing amplitude reveals where EPS can't keep up with controlsd's commanded rate.
# Step-down at 6x tests wind-down (jerk_down=10 vs jerk_up=5 m/s³).
STAIRCASE_POC = [
  # 1x: controlsd ramp finishes in 60ms — rise time is pure EPS response
  Maneuver("Step 1x", 20.0, 25.0, 1.5, lambda t, _k, dk=_poc_1x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step 1x", 20.0, 25.0, 1.5, lambda t, _k, dk=_poc_1x: 0.0 if t < 0.3 else dk, relative=True),
  # 3x: controlsd ramp takes 181ms — starts to be visible in the data
  Maneuver("Step 3x", 20.0, 25.0, 1.5, lambda t, _k, dk=_poc_3x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step 3x", 20.0, 25.0, 1.5, lambda t, _k, dk=_poc_3x: 0.0 if t < 0.3 else dk, relative=True),
  # 6x: controlsd ramp takes 361ms — if actual matches this, controlsd is the bottleneck
  Maneuver("Step 6x", 20.0, 25.0, 1.5, lambda t, _k, dk=_poc_6x: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step 6x", 20.0, 25.0, 1.5, lambda t, _k, dk=_poc_6x: 0.0 if t < 0.3 else dk, relative=True),
  # 6x step down: wind-down rate limit is 2x wind-up — fall should be visibly faster
  Maneuver("Step down 6x", 20.0, 25.0, 2.0, lambda t, _k, dk=_poc_6x: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
  Maneuver("Step down 6x", 20.0, 25.0, 2.0, lambda t, _k, dk=_poc_6x: 0.0 if t < 0.3 else (dk if t < 1.3 else 0.0), relative=True),
]


def run_highway_mode(sm, pm):
  """Detect-lock-hold on natural curves. Safe around traffic."""
  curvature_history = collections.deque(maxlen=DETECT_FRAMES)
  locked_curvature = 0.0
  hold_frames = 0
  cooldown_frames = 0
  segment_count = 0

  while True:
    sm.update()

    v_ego = max(sm['carState'].vEgo, 0)
    lat_active = sm['carControl'].latActive
    actual_curvature = sm['controlsState'].curvature

    alert_msg = messaging.new_message('alertDebug')
    alert_msg.valid = True

    plan_send = messaging.new_message('lateralManeuverPlan')
    curvature = 0.0

    if hold_frames > 0:
      hold_frames -= 1
      curvature = locked_curvature
      plan_send.valid = True

      direction = 'right' if locked_curvature > 0 else 'left'
      curv_bin = bin_label(abs(locked_curvature), CURVATURE_BINS)
      speed_bin = bin_label(v_ego, SPEED_BINS)
      alert_msg.alertDebug.alertText1 = f'Maneuver Active: {curvature:0.4f} 1/m ({hold_frames * DT_MDL:.1f}s left)'
      alert_msg.alertDebug.alertText2 = f'{direction} {curv_bin} 1/m at {speed_bin} m/s'

      if hold_frames == 0:
        cooldown_frames = COOLDOWN_FRAMES
        segment_count += 1

    elif cooldown_frames > 0:
      cooldown_frames -= 1
      plan_send.valid = False
      curvature_history.clear()
      alert_msg.alertDebug.alertText1 = f'Cooldown ({cooldown_frames * DT_MDL:.0f}s)'
      alert_msg.alertDebug.alertText2 = f'{segment_count} segments collected'

    elif lat_active and v_ego > MIN_SPEED:
      curvature_history.append(actual_curvature)
      plan_send.valid = False

      if len(curvature_history) == DETECT_FRAMES:
        curv_array = np.array(curvature_history)
        curv_mean = np.mean(curv_array)
        curv_std = np.std(curv_array)

        # half-window drift check: reject curve entry/exit where curvature is ramping
        half = DETECT_FRAMES // 2
        half_drift = abs(np.mean(curv_array[:half]) - np.mean(curv_array[half:]))

        if abs(curv_mean) > MIN_CURVATURE and curv_std < MAX_CURVATURE_STD and half_drift < MAX_HALF_DRIFT:
          locked_curvature = float(curv_mean)
          hold_frames = HOLD_FRAMES
          curvature_history.clear()

      alert_msg.alertDebug.alertText1 = f'Detecting curves ({v_ego:.0f} m/s)'
      alert_msg.alertDebug.alertText2 = f'{segment_count} segments collected'
    else:
      plan_send.valid = False
      curvature_history.clear()
      if v_ego <= MIN_SPEED:
        alert_msg.alertDebug.alertText1 = f'Too slow ({v_ego:.0f} m/s, need {MIN_SPEED:.0f})'
      elif not lat_active:
        alert_msg.alertDebug.alertText1 = 'Waiting for lateral control'
      alert_msg.alertDebug.alertText2 = f'{segment_count} segments collected'

    pm.send('alertDebug', alert_msg)

    plan_send.lateralManeuverPlan.desiredCurvature = curvature
    pm.send('lateralManeuverPlan', plan_send)


def run_scripted_mode(sm, pm, maneuvers):
  """Iterate scripted maneuvers."""
  maneuver_idx = 0
  frames_remaining = 0
  frames_total = 0
  cooldown_frames = 0
  segment_count = 0
  baseline_curvature = 0.0
  last_target_speed = 0.0
  curvature_window = collections.deque(maxlen=STABLE_FRAMES)

  while True:
    sm.update()

    v_ego = max(sm['carState'].vEgo, 0)
    lat_active = sm['carControl'].latActive
    actual_curvature = sm['controlsState'].curvature

    alert_msg = messaging.new_message('alertDebug')
    alert_msg.valid = True

    plan_send = messaging.new_message('lateralManeuverPlan')
    curvature = 0.0

    if maneuver_idx >= len(maneuvers):
      maneuver_idx = 0

    if frames_remaining > 0:
      # executing a maneuver
      m = maneuvers[maneuver_idx]
      t = (frames_total - frames_remaining) * DT_MDL
      kmax = max_curvature_for_speed(v_ego)
      raw = m.curvature_fn(t, kmax)
      curvature = baseline_curvature + raw if m.relative else raw
      frames_remaining -= 1
      plan_send.valid = True

      safety_note = m.description if m.relative else f'{m.description} EMPTY SPACE REQUIRED'
      alert_msg.alertDebug.alertText1 = f'Maneuver Active: {curvature:0.4f} 1/m ({frames_remaining * DT_MDL:.1f}s left)'
      alert_msg.alertDebug.alertText2 = safety_note

      if frames_remaining == 0:
        cooldown_frames = COOLDOWN_FRAMES
        segment_count += 1
        maneuver_idx += 1

    elif cooldown_frames > 0:
      cooldown_frames -= 1
      plan_send.valid = False
      loop = segment_count // len(maneuvers) + 1
      pos = segment_count % len(maneuvers) + 1
      alert_msg.alertDebug.alertText1 = f'Cooldown ({cooldown_frames * DT_MDL:.0f}s)'
      alert_msg.alertDebug.alertText2 = f'{pos}/{len(maneuvers)} (loop {loop})'

    elif lat_active:
      # waiting for speed window
      m = maneuvers[maneuver_idx]
      plan_send.valid = False

      if m.min_speed <= v_ego <= m.max_speed:
        if m.relative:
          curvature_window.append(actual_curvature)
          if len(curvature_window) >= STABLE_FRAMES and np.std(list(curvature_window)) < STABLE_STD_THRESHOLD:
            frames_total = int(m.duration / DT_MDL)
            frames_remaining = frames_total
            baseline_curvature = float(np.mean(list(curvature_window)))
            last_target_speed = m.target_speed
            curvature_window.clear()
          else:
            alert_msg.alertDebug.alertText1 = f'Stabilizing ({len(curvature_window)}/{STABLE_FRAMES})'
            alert_msg.alertDebug.alertText2 = f'Next: {m.description}'
        else:
          frames_total = int(m.duration / DT_MDL)
          frames_remaining = frames_total
          baseline_curvature = 0.0
          last_target_speed = m.target_speed
      else:
        curvature_window.clear()
        alert_msg.alertDebug.alertText1 = f'Need {m.min_speed:.0f}-{m.max_speed:.0f} m/s ({v_ego:.0f} m/s)'
        alert_msg.alertDebug.alertText2 = f'Next: {m.description}'
    else:
      plan_send.valid = False
      alert_msg.alertDebug.alertText1 = 'Waiting for lateral control'
      alert_msg.alertDebug.alertText2 = f'Next: {maneuvers[maneuver_idx].description}'

    pm.send('alertDebug', alert_msg)

    # Speed override: use last maneuver's speed during cooldown, next maneuver's speed while waiting
    if cooldown_frames > 0:
      target_speed = last_target_speed
    else:
      target_speed = maneuvers[maneuver_idx].target_speed

    plan_send.lateralManeuverPlan.desiredCurvature = curvature
    plan_send.lateralManeuverPlan.desiredSpeed = target_speed
    pm.send('lateralManeuverPlan', plan_send)


def main():
  params = Params()
  cloudlog.info("lateral_maneuversd is waiting for CarParams")
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)

  sm = messaging.SubMaster(['carState', 'carControl', 'controlsState', 'modelV2'], poll='modelV2')
  pm = messaging.PubMaster(['lateralManeuverPlan', 'alertDebug'])

  if params.get_bool("LateralManeuverPOC"):
    run_scripted_mode(sm, pm, POC_MANEUVERS)
  elif params.get_bool("LateralManeuverRoadSafe"):
    run_scripted_mode(sm, pm, ROAD_SAFE_MANEUVERS)
  elif params.get_bool("LateralManeuverScripted"):
    maneuvers = list(PARKING_LOT_MANEUVERS) + list(EMPTY_ROAD_MANEUVERS)
    run_scripted_mode(sm, pm, maneuvers)
  else:
    run_highway_mode(sm, pm)


if __name__ == "__main__":
  main()
