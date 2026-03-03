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


def max_curvature_for_speed(v_ego: float) -> float:
  """Max curvature at current speed: κ = a_lat_max / v²"""
  if v_ego < 1.0:
    return 0.08  # cap for near-zero speeds
  return MAX_LATERAL_ACCEL / (v_ego ** 2)


# Parking lot maneuvers (3-5 m/s / 7-11 mph, requires minSteerSpeed=0)
# Designed for small parking lots: ~200m total distance at 4 m/s.
# Fixed curvatures, safe up to 5 m/s (a_lat ≤ 2.0 m/s²).
# At these speeds, controlsd jerk limit is NOT the bottleneck (ramps 0→0.08 in 0.14-0.40s),
# so cross-times measure the car's actual mechanical steering response.
PARKING_LOT_MANEUVERS = [
  # Step up: 0.3s baseline, then step to κ=0.08 (R=12.5m) for 1.2s
  Maneuver("Step up", 3.0, 5.0, 1.5, lambda t, _kmax: 0.0 if t < 0.3 else 0.08),
  Maneuver("Step up", 3.0, 5.0, 1.5, lambda t, _kmax: 0.0 if t < 0.3 else 0.08),
  Maneuver("Step up", 3.0, 5.0, 1.5, lambda t, _kmax: 0.0 if t < 0.3 else 0.08),
  # Step down: hold κ=0.08 for 1.0s (converge), then step to 0 for 1.0s
  Maneuver("Step down", 3.0, 5.0, 2.0, lambda t, _kmax: 0.08 if t < 1.0 else 0.0),
  Maneuver("Step down", 3.0, 5.0, 2.0, lambda t, _kmax: 0.08 if t < 1.0 else 0.0),
  Maneuver("Step down", 3.0, 5.0, 2.0, lambda t, _kmax: 0.08 if t < 1.0 else 0.0),
  # S-curve reversal: +0.06 for 1.0s, then -0.06 for 1.0s (R=16.7m)
  Maneuver("S-curve reversal", 3.0, 5.0, 2.0, lambda t, _kmax: 0.06 if t < 1.0 else -0.06),
  Maneuver("S-curve reversal", 3.0, 5.0, 2.0, lambda t, _kmax: 0.06 if t < 1.0 else -0.06),
  Maneuver("S-curve reversal", 3.0, 5.0, 2.0, lambda t, _kmax: 0.06 if t < 1.0 else -0.06),
  # Sinusoidal 0.5Hz: 1 full cycle at ±0.04 (R=25m)
  Maneuver("Sinusoidal 0.5Hz", 3.0, 5.0, 2.0,
           lambda t, _kmax: 0.04 * math.sin(2 * math.pi * 0.5 * t)),
  Maneuver("Sinusoidal 0.5Hz", 3.0, 5.0, 2.0,
           lambda t, _kmax: 0.04 * math.sin(2 * math.pi * 0.5 * t)),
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
    description="Sinusoidal 0.3Hz",
    min_speed=20.0, max_speed=30.0, duration=10.0,
    curvature_fn=lambda t, kmax: 0.5 * kmax * math.sin(2 * math.pi * 0.3 * t),
  ),
  Maneuver(
    description="Sinusoidal 0.5Hz",
    min_speed=20.0, max_speed=30.0, duration=10.0,
    curvature_fn=lambda t, kmax: 0.5 * kmax * math.sin(2 * math.pi * 0.5 * t),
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
# At 60 mph (26.8 m/s, v²=718): dk=0.0004, 1.2s hold → disp=0.21m, a_lat=0.29 m/s²
#
# Hold times kept short (~1-1.2s) because the steering response (200-500ms rise time)
# IS the measurement. controlsd ramp is only ~55ms at these deltas — not the bottleneck.
DELTA_CURVATURE_60 = 0.0004  # 1/m, a_lat=0.29 m/s² at 60 mph

_dk60 = DELTA_CURVATURE_60
_dk_sin = 0.0003  # 1/m, reduced for sinusoidal safety (disp≤0.30m at 0.5Hz/4.0s)


def _multi_step(t, _k, dk=_dk60):
  """3 on/off pulses: 0.3s baseline, then 3× (0.3s on / 0.3s off), 0.6s baseline."""
  if t < 0.3:
    return 0.0
  if t < 0.6:
    return dk
  if t < 0.9:
    return 0.0
  if t < 1.2:
    return dk
  if t < 1.5:
    return 0.0
  if t < 1.8:
    return dk
  return 0.0


ROAD_SAFE_MANEUVERS = [
  # Wind-up step at 60 mph: 0.3s baseline, then step to +delta for 1.2s (disp≤0.21m)
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  Maneuver("Step up 60mph", 25.0, 29.0, 1.5, lambda t, _k, dk=_dk60: 0.0 if t < 0.3 else dk, relative=True),
  # Wind-down step at 60 mph: hold delta 1.0s (converge), then step to 0 for 1.0s (disp≤0.21m)
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else 0.0, relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else 0.0, relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else 0.0, relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else 0.0, relative=True),
  Maneuver("Step down 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else 0.0, relative=True),
  # Reversal at 60 mph: +delta for 1.0s, then -delta for 1.0s (disp≤0.14m per direction)
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else -dk, relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else -dk, relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else -dk, relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else -dk, relative=True),
  Maneuver("Reversal 60mph", 25.0, 29.0, 2.0, lambda t, _k, dk=_dk60: dk if t < 1.0 else -dk, relative=True),
  # Sinusoidal 0.5Hz at 60 mph: 2 full cycles in 4.0s (disp≤0.30m, within safety budget)
  Maneuver("Sinusoidal 0.5Hz 60mph", 25.0, 29.0, 4.0,
           lambda t, _k, dk=_dk_sin: dk * math.sin(2 * math.pi * 0.5 * t), relative=True),
  Maneuver("Sinusoidal 0.5Hz 60mph", 25.0, 29.0, 4.0,
           lambda t, _k, dk=_dk_sin: dk * math.sin(2 * math.pi * 0.5 * t), relative=True),
  Maneuver("Sinusoidal 0.5Hz 60mph", 25.0, 29.0, 4.0,
           lambda t, _k, dk=_dk_sin: dk * math.sin(2 * math.pi * 0.5 * t), relative=True),
  # Multi-step at 60 mph: 3 on/off pulses (disp≤0.23m)
  Maneuver("Multi-step 60mph", 25.0, 29.0, 2.4, _multi_step, relative=True),
  Maneuver("Multi-step 60mph", 25.0, 29.0, 2.4, _multi_step, relative=True),
  Maneuver("Multi-step 60mph", 25.0, 29.0, 2.4, _multi_step, relative=True),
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
      # all maneuvers complete
      plan_send.valid = False
      alert_msg.alertDebug.alertText1 = 'All maneuvers complete'
      alert_msg.alertDebug.alertText2 = f'{segment_count} segments collected'

    elif frames_remaining > 0:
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
      alert_msg.alertDebug.alertText1 = f'Cooldown ({cooldown_frames * DT_MDL:.0f}s)'
      alert_msg.alertDebug.alertText2 = f'{segment_count}/{len(maneuvers)}'

    elif lat_active:
      # waiting for speed window
      m = maneuvers[maneuver_idx]
      plan_send.valid = False

      if m.min_speed <= v_ego <= m.max_speed:
        frames_total = int(m.duration / DT_MDL)
        frames_remaining = frames_total
        baseline_curvature = actual_curvature if m.relative else 0.0
      else:
        alert_msg.alertDebug.alertText1 = f'Need {m.min_speed:.0f}-{m.max_speed:.0f} m/s ({v_ego:.0f} m/s)'
        alert_msg.alertDebug.alertText2 = f'Next: {m.description}'
    else:
      plan_send.valid = False
      alert_msg.alertDebug.alertText1 = 'Waiting for lateral control'
      alert_msg.alertDebug.alertText2 = f'Next: {maneuvers[maneuver_idx].description}'

    pm.send('alertDebug', alert_msg)

    plan_send.lateralManeuverPlan.desiredCurvature = curvature
    pm.send('lateralManeuverPlan', plan_send)


def main():
  params = Params()
  cloudlog.info("lateral_maneuversd is waiting for CarParams")
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)

  sm = messaging.SubMaster(['carState', 'carControl', 'controlsState', 'modelV2'], poll='modelV2')
  pm = messaging.PubMaster(['lateralManeuverPlan', 'alertDebug'])

  if params.get_bool("LateralManeuverRoadSafe"):
    run_scripted_mode(sm, pm, ROAD_SAFE_MANEUVERS)
  elif params.get_bool("LateralManeuverScripted"):
    maneuvers = []
    if CP.minSteerSpeed <= 0:
      maneuvers.extend(PARKING_LOT_MANEUVERS)
    maneuvers.extend(EMPTY_ROAD_MANEUVERS)
    run_scripted_mode(sm, pm, maneuvers)
  else:
    run_highway_mode(sm, pm)


if __name__ == "__main__":
  main()
