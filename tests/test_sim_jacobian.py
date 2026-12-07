"""The plain-MuJoCo side of the Jacobian check reads a state as the model does."""

from __future__ import annotations

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply

from supervisualmimic.scripts import sim_jacobian
from supervisualmimic.utils.gencoord_helpers import compute_gencoord_state


def test_state_matches_the_world_models_coordinates():
  generator = np.random.default_rng(0)
  num_joints = 5
  # A free joint first, then the joints in an order that is not the policy's.
  joint_qpos = 7 + generator.permutation(num_joints)
  joint_dofs = joint_qpos - 1
  origin = np.array([17.0, -16.0, 0.0])
  for _ in range(20):
    qpos = generator.normal(size=7 + num_joints)
    qpos[3:7] /= np.linalg.norm(qpos[3:7])
    qvel = generator.normal(size=6 + num_joints)

    ours = sim_jacobian.model_state(qpos, qvel, joint_qpos, joint_dofs, origin)

    # The simulator's full state: velocities of the root in the world frame.
    quat = torch.from_numpy(qpos[3:7])
    full = torch.cat(
      [
        torch.from_numpy(qpos[0:3] - origin),
        quat,
        torch.from_numpy(qpos[joint_qpos]),
        torch.from_numpy(qvel[0:3]),
        quat_apply(quat, torch.from_numpy(qvel[3:6])),
        torch.from_numpy(qvel[joint_dofs]),
      ]
    )
    theirs = torch.cat([full[:7], compute_gencoord_state(full[None])[0]]).numpy()
    np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)
