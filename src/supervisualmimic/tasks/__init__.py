"""Register the SuperVisualMimic tasks with mjlab."""

from mjlab.tasks.registry import load_rl_cfg, register_mjlab_task

from .env_cfgs import gencoord_env_cfg, maxcoord_env_cfg
from .terrain_env_cfgs import (
  terrain_delay_env_cfg,
  terrain_gencoord_env_cfg,
  terrain_robust_env_cfg,
)

MAIN_TASK = "SuperVisualMimic-G1"
"""Tracking over box terrain: the task of the paper."""
ROBUST_TASK = "SuperVisualMimic-G1-Robust"
"""The same under pushes and randomized motor gains."""
DELAY_TASK = "SuperVisualMimic-G1-Robust-Delay"
"""The robust task with joint targets that reach the motors late."""
FLAT_TASK = "SuperVisualMimic-Flat-G1"
"""Tracking on flat ground, for clips without terrain."""
FLAT_MAXCOORD_TASK = "SuperVisualMimic-Flat-MaxCoord-G1"
"""The same in maximal coordinates."""

_ENV_CFGS = {
  MAIN_TASK: terrain_gencoord_env_cfg,
  ROBUST_TASK: terrain_robust_env_cfg,
  DELAY_TASK: terrain_delay_env_cfg,
  FLAT_TASK: gencoord_env_cfg,
  FLAT_MAXCOORD_TASK: maxcoord_env_cfg,
}

_FORMER_NAMES = {
  "SuperMimic-Terrain-G1": MAIN_TASK,
  "SuperMimic-Terrain-G1-Robust": ROBUST_TASK,
  "SuperMimic-Terrain-G1-Robust-Delay": DELAY_TASK,
}
"""Task names in the ``meta.json`` of exports made before the project's rename."""

# The RL config is that of mjlab's own tracking task.
_BASE_TASK_ID = "Mjlab-Tracking-Flat-Unitree-G1"

for _task_id, _make in _ENV_CFGS.items():
  try:
    register_mjlab_task(
      task_id=_task_id,
      env_cfg=_make(),
      play_env_cfg=_make(play=True),
      rl_cfg=load_rl_cfg(_BASE_TASK_ID),
    )
  except ValueError:
    # Already registered.
    pass


def task_ids() -> list[str]:
  return list(_ENV_CFGS)


def canonical_task(task_id: str) -> str:
  """``task_id`` under its current name."""
  return _FORMER_NAMES.get(task_id, task_id)
