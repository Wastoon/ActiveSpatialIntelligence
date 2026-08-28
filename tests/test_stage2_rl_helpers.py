import json

import torch

from scripts.run_stage2_rl_fine_tune import (
    _batch_prompt,
    _discretize_robot_action,
    _reward_from_batch,
)


def test_stage2_prefers_oxe_reward_and_prompt():
    batch = {
        "language_instruction": [("look at mug",), ("pick mug",)],
        "has_reward": torch.tensor([True]),
        "reward": torch.tensor([[0.0, 1.25]]),
    }
    reward, reward_value, source = _reward_from_batch(
        batch,
        sampled_action=torch.tensor([0]),
        brain_entropy=9.0,
        config={
            "reward": {
                "task_success_reward": 10.0,
                "heavy_tool_call_penalty": -0.2,
                "high_entropy_action_penalty": -1.0,
                "action_fail_penalty": -5.0,
            },
            "active_perception": {"uncertainty_threshold": 2.5},
        },
        device=torch.device("cpu"),
    )

    assert _batch_prompt(batch) == "pick mug"
    assert source == "oxe_reward"
    assert reward.shape == (1,)
    assert reward_value == 1.25


def test_discretize_robot_action_uses_schema_gripper_position():
    schema = {
        "type": "split_concat",
        "parts": [
            {"key": "steps/action/world_vector", "start": 0, "dim": 3},
            {"key": "steps/action/rotation_delta", "start": 3, "dim": 3},
            {"key": "steps/action/open_gripper", "start": 6, "dim": 1},
        ],
    }
    batch = {
        "has_robot_action": torch.tensor([True]),
        "robot_action": torch.tensor([[[0.0, 0.0, 0.0, 0, 0, 0, 0.0], [0.0, 0.0, 0.0, 0, 0, 0, 1.0]]]),
        "robot_action_mask": torch.ones(1, 2, 7, dtype=torch.bool),
        "action_schema": [json.dumps(schema)],
    }

    label = _discretize_robot_action(batch, device=torch.device("cpu"))
    assert label.tolist() == [4]


def test_discretize_robot_action_keeps_future_action_as_motion():
    schema = {
        "type": "split_concat",
        "parts": [
            {"key": "steps/action/future/xyz_residual", "start": 0, "dim": 30},
            {"key": "steps/action/future/target_close", "start": 60, "dim": 10},
        ],
    }
    action = torch.zeros(1, 1, 128)
    action[:, :, 0] = 0.25
    mask = torch.zeros(1, 1, 128, dtype=torch.bool)
    mask[:, :, :70] = True
    batch = {
        "has_robot_action": torch.tensor([True]),
        "robot_action": action,
        "robot_action_mask": mask,
        "action_schema": [json.dumps(schema)],
    }

    label = _discretize_robot_action(batch, device=torch.device("cpu"))
    assert label.tolist() == [3]
