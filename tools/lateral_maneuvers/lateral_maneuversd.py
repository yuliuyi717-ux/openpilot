#!/usr/bin/env python3
"""
Lateral maneuver daemon — detect-lock-hold on natural curves.

Monitors actual vehicle curvature during normal driving. When a steady
curve is detected (constant curvature for DETECT_SECONDS), locks that
curvature and holds it for HOLD_SECONDS. This gives a clean constant
reference signal to measure lateral tracking quality against.

The more curvy roads the driver covers, the more data points across
different radii and speeds the report collects.
"""
import collections
import numpy as np

from cereal import messaging, car
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

# curve detection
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


def main():
  params = Params()
  cloudlog.info("lateral_maneuversd is waiting for CarParams")
  CP = messaging.log_from_bytes(params.get("CarParams", block=True), car.CarParams)

  sm = messaging.SubMaster(['carState', 'carControl', 'controlsState', 'selfdriveState', 'modelV2'], poll='modelV2')
  pm = messaging.PubMaster(['lateralManeuverPlan', 'longitudinalPlan', 'driverAssistance', 'alertDebug'])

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
      # holding phase: command the locked curvature
      hold_frames -= 1
      curvature = locked_curvature
      plan_send.valid = sm.all_checks()

      radius = abs(1.0 / locked_curvature) if abs(locked_curvature) > 1e-6 else float('inf')
      direction = 'right' if locked_curvature > 0 else 'left'
      remaining = hold_frames * DT_MDL
      alert_msg.alertDebug.alertText1 = f'Maneuver Active: {curvature:0.4f} 1/m'
      alert_msg.alertDebug.alertText2 = f'{direction} curve ~{radius:.0f}m radius ({remaining:.1f}s left)'

      if hold_frames == 0:
        cooldown_frames = COOLDOWN_FRAMES
        segment_count += 1

    elif cooldown_frames > 0:
      # cooldown: let the model take over, don't detect
      cooldown_frames -= 1
      plan_send.valid = False
      curvature_history.clear()
      alert_msg.alertDebug.alertText1 = f'Cooldown ({cooldown_frames * DT_MDL:.0f}s)'
      alert_msg.alertDebug.alertText2 = f'{segment_count} segments collected'

    elif lat_active and v_ego > MIN_SPEED:
      # detection phase: collect curvature and check for steady curve
      curvature_history.append(actual_curvature)
      plan_send.valid = False

      if len(curvature_history) == DETECT_FRAMES:
        curv_array = np.array(curvature_history)
        curv_mean = np.mean(curv_array)
        curv_std = np.std(curv_array)

        if abs(curv_mean) > MIN_CURVATURE and curv_std < MAX_CURVATURE_STD:
          # steady curve detected — lock and hold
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

    # publish longitudinalPlan to keep plannerd disabled
    long_plan_send = messaging.new_message('longitudinalPlan')
    long_plan_send.valid = sm.all_checks()
    longitudinalPlan = long_plan_send.longitudinalPlan

    # maintain cruise set speed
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


if __name__ == "__main__":
  main()
