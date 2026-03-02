#!/usr/bin/env python3
"""
Lateral maneuver daemon — two modes for profiling lateral performance.

Mode 1 (Highway): Detect-lock-hold on natural curves. Safe around traffic.
  Monitors actual vehicle curvature. When a steady curve is detected
  (constant curvature for DETECT_SECONDS), locks and holds it for HOLD_SECONDS.

Mode 2 (Scripted): Iterate through scripted maneuvers. EMPTY SPACE ONLY.
  Executes parking-lot and empty-road maneuvers (circles, S-curves, steps,
  sinusoids, ramps) to systematically profile lateral response.
  Selected via LateralManeuverScripted param.
"""
import collections
import math
from dataclasses import dataclass
from collections.abc import Callable

import numpy as np

from cereal import messaging, car
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

# curve detection (highway mode)
MIN_CURVATURE = 0.001       # 1/m (~1000m radius), catches gentle highway curves
MAX_CURVATURE_STD = 0.001   # 1/m, max std to consider "steady"
DETECT_SECONDS = 2.0        # seconds of steady curvature to trigger
MIN_SPEED = 5.0             # m/s (~11 mph)

# hold phase
HOLD_SECONDS = 3.0          # how long to hold the locked curvature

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


def max_curvature_for_speed(v_ego: float) -> float:
  """Max curvature at current speed: κ = a_lat_max / v²"""
  if v_ego < 1.0:
    return 0.08  # cap for near-zero speeds
  return MAX_LATERAL_ACCEL / (v_ego ** 2)


# Parking lot maneuvers (5-8 m/s, requires minSteerSpeed=0)
PARKING_LOT_MANEUVERS = [
  Maneuver(
    description="Circle (large) — 33m radius",
    min_speed=5.0, max_speed=8.0, duration=5.0,
    curvature_fn=lambda t, _kmax: 0.03,
  ),
  Maneuver(
    description="Circle (tight) — 12.5m radius",
    min_speed=3.0, max_speed=5.0, duration=5.0,
    curvature_fn=lambda t, _kmax: 0.08,
  ),
  Maneuver(
    description="S-curve reversal",
    min_speed=5.0, max_speed=8.0, duration=4.0,
    curvature_fn=lambda t, _kmax: 0.03 if t < 2.0 else -0.03,
  ),
  Maneuver(
    description="Sinusoidal 0.2Hz (low-speed)",
    min_speed=5.0, max_speed=8.0, duration=10.0,
    curvature_fn=lambda t, _kmax: 0.02 * math.sin(2 * math.pi * 0.2 * t),
  ),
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


def run_highway_mode(sm, pm, CP):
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

        if abs(curv_mean) > MIN_CURVATURE and curv_std < MAX_CURVATURE_STD:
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

    publish_common(sm, pm, CP, v_ego)


def run_scripted_mode(sm, pm, CP):
  """Iterate scripted maneuvers. EMPTY SPACE ONLY."""
  # Build maneuver list, skipping parking lot maneuvers if minSteerSpeed > 0
  maneuvers = []
  if CP.minSteerSpeed <= 0:
    maneuvers.extend(PARKING_LOT_MANEUVERS)
  maneuvers.extend(EMPTY_ROAD_MANEUVERS)

  maneuver_idx = 0
  frames_remaining = 0
  frames_total = 0
  cooldown_frames = 0
  segment_count = 0

  while True:
    sm.update()

    v_ego = max(sm['carState'].vEgo, 0)
    lat_active = sm['carControl'].latActive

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
      curvature = m.curvature_fn(t, kmax)
      frames_remaining -= 1
      plan_send.valid = True

      alert_msg.alertDebug.alertText1 = f'Maneuver Active: {curvature:0.4f} 1/m ({frames_remaining * DT_MDL:.1f}s left)'
      alert_msg.alertDebug.alertText2 = f'{m.description} EMPTY SPACE REQUIRED'

      if frames_remaining == 0:
        cooldown_frames = COOLDOWN_FRAMES
        segment_count += 1
        maneuver_idx += 1

    elif cooldown_frames > 0:
      cooldown_frames -= 1
      plan_send.valid = False
      alert_msg.alertDebug.alertText1 = f'Cooldown ({cooldown_frames * DT_MDL:.0f}s)'
      alert_msg.alertDebug.alertText2 = f'{segment_count}/{len(maneuvers)} EMPTY SPACE REQUIRED'

    elif lat_active:
      # waiting for speed window
      m = maneuvers[maneuver_idx]
      plan_send.valid = False

      if m.min_speed <= v_ego <= m.max_speed:
        frames_total = int(m.duration / DT_MDL)
        frames_remaining = frames_total
      else:
        alert_msg.alertDebug.alertText1 = f'Need {m.min_speed:.0f}-{m.max_speed:.0f} m/s ({v_ego:.0f} m/s)'
        alert_msg.alertDebug.alertText2 = f'Next: {m.description} EMPTY SPACE REQUIRED'
    else:
      plan_send.valid = False
      alert_msg.alertDebug.alertText1 = 'Waiting for lateral control'
      alert_msg.alertDebug.alertText2 = 'EMPTY SPACE REQUIRED'

    pm.send('alertDebug', alert_msg)

    plan_send.lateralManeuverPlan.desiredCurvature = curvature
    pm.send('lateralManeuverPlan', plan_send)

    publish_common(sm, pm, CP, v_ego)


def publish_common(sm, pm, CP, v_ego):
  """Publish longitudinalPlan and driverAssistance (shared by both modes)."""
  long_plan_send = messaging.new_message('longitudinalPlan')
  long_plan_send.valid = sm.all_checks()
  longitudinalPlan = long_plan_send.longitudinalPlan

  v_cruise = sm['carState'].vCruise * CV.KPH_TO_MS
  longitudinalPlan.aTarget = 0.0
  longitudinalPlan.shouldStop = v_ego < CP.vEgoStopping
  longitudinalPlan.allowBrake = True
  longitudinalPlan.allowThrottle = True
  longitudinalPlan.hasLead = True
  longitudinalPlan.speeds = [max(v_cruise, 0.2)]
  pm.send('longitudinalPlan', long_plan_send)

  assistance_send = messaging.new_message('driverAssistance')
  assistance_send.valid = True
  pm.send('driverAssistance', assistance_send)


def main():
  params = Params()
  cloudlog.info("lateral_maneuversd is waiting for CarParams")
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)

  sm = messaging.SubMaster(['carState', 'carControl', 'controlsState', 'selfdriveState', 'modelV2'], poll='modelV2')
  pm = messaging.PubMaster(['lateralManeuverPlan', 'longitudinalPlan', 'driverAssistance', 'alertDebug'])

  if params.get_bool("LateralManeuverScripted"):
    run_scripted_mode(sm, pm, CP)
  else:
    run_highway_mode(sm, pm, CP)


if __name__ == "__main__":
  main()
