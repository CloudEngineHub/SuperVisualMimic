"""The G1 behind ``Robot``, over Unitree's Python SDK (``unitree_sdk2py``).

NOT RUN YET. The message fields used here (``LowState_``, ``LowCmd_``,
``MotorCmd_``, ``MotorState_``, ``IMUState_`` of ``unitree_hg``) were checked
against the SDK's source. The channel calls and the CRC were written from the
SDK's low-level example as remembered and have not been executed: read them
against ``example/g1/low_level/g1_low_level_example.py`` before the first use,
and make the first run with ``run.py --dry-run``, which sends nothing.

The robot has to be in its debug mode, with Unitree's own motion service
released, before low-level commands act; this module does not do that.
"""

from __future__ import annotations

import threading
import time
from typing import Optional

import numpy as np

from g1_deploy.interface import G1_MOTORS, LowCmd, LowState, Robot, parse_remote

_COUNT = len(G1_MOTORS)
_ENABLE = 1
"""A motor command's ``mode`` that lets the motor act on it."""


class UnitreeG1(Robot):
  def __init__(self, interface: str, domain: int = 0, dry_run: bool = False) -> None:
    """``interface`` is the network interface wired to the robot. With
    ``dry_run`` states are read and no command is ever published."""
    from unitree_sdk2py.core.channel import (
      ChannelFactoryInitialize,
      ChannelPublisher,
      ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    ChannelFactoryInitialize(domain, interface)
    self._dry_run = dry_run
    self._crc = CRC()
    self._message = unitree_hg_msg_dds__LowCmd_()
    for name in ("mode_pr", "mode_machine", "motor_cmd", "crc"):
      if not hasattr(self._message, name):
        raise RuntimeError(f"this SDK's LowCmd_ has no field '{name}'")
    for name in ("mode", "q", "dq", "kp", "kd", "tau"):
      if not hasattr(self._message.motor_cmd[0], name):
        raise RuntimeError(f"this SDK's MotorCmd_ has no field '{name}'")
    self._lock = threading.Lock()
    self._state: Optional[tuple] = None
    self._publisher = ChannelPublisher("rt/lowcmd", LowCmd_)
    self._publisher.Init()
    self._subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    self._subscriber.Init(self._on_state, 10)

  def _on_state(self, message) -> None:
    with self._lock:
      self._state = (time.time(), message)

  def wait(self, timeout: float = 5.0) -> None:
    """Block until the robot's first state has arrived."""
    deadline = time.time() + timeout
    while self._state is None:
      if time.time() > deadline:
        raise TimeoutError("no LowState from the robot: check the interface")
      time.sleep(0.01)

  def read(self) -> LowState:
    with self._lock:
      if self._state is None:
        raise RuntimeError("no state yet: call wait() first")
      stamp, message = self._state
    motors = message.motor_state[:_COUNT]
    return LowState(
      stamp=stamp,
      quaternion=np.array(message.imu_state.quaternion, dtype=np.float64),
      gyroscope=np.array(message.imu_state.gyroscope, dtype=np.float64),
      q=np.array([motor.q for motor in motors], dtype=np.float64),
      dq=np.array([motor.dq for motor in motors], dtype=np.float64),
      remote=parse_remote(bytes(message.wireless_remote)),
    )

  def write(self, command: LowCmd) -> None:
    if self._dry_run:
      return
    with self._lock:
      if self._state is None:
        raise RuntimeError("no state yet: call wait() first")
      _, state = self._state
    message = self._message
    # The ankles' mode and the machine type are echoed back as the robot reports them.
    message.mode_pr = state.mode_pr
    message.mode_machine = state.mode_machine
    for index in range(_COUNT):
      motor = message.motor_cmd[index]
      motor.mode = _ENABLE
      motor.q = float(command.q[index])
      motor.dq = float(command.dq[index])
      motor.kp = float(command.kp[index])
      motor.kd = float(command.kd[index])
      motor.tau = float(command.tau[index])
    message.crc = self._crc.Crc(message)
    self._publisher.Write(message)
