"""The checkpoint loading contract, with a freshly initialized actor (no trained model needed)."""

import json

import numpy as np
import pytest
import torch
from tianshou.utils.net.common import Net
from tianshou.utils.net.continuous import ContinuousActorProbabilistic

from app.infrastructure.policy import HIDDEN_SIZES, Policy, PolicyStore


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    actor = ContinuousActorProbabilistic(
        preprocess_net=Net(state_shape=(19,), hidden_sizes=HIDDEN_SIZES), action_shape=(1,), unbounded=True
    )
    path = tmp_path / "policy.pth"
    torch.save({f"policy.actor.{k}": v for k, v in actor.state_dict().items()}, path)
    (tmp_path / "run_config.json").write_text(json.dumps({"deadline_s": 7680}))
    return path


def test_action_is_the_mapped_gaussian_mean(checkpoint):
    policy = Policy.load(checkpoint)
    raw, a = policy.act(np.zeros(19, dtype=np.float32))
    assert 0.0 <= a <= 1.0
    assert a == pytest.approx((np.clip(raw, -1, 1) + 1) / 2)
    assert policy.act(np.zeros(19, dtype=np.float32)) == (raw, a)  # deterministic


def test_deadline_comes_from_run_config(checkpoint):
    assert Policy.load(checkpoint).default_deadline_s() == 7680


def test_a_missing_checkpoint_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        Policy.load(tmp_path / "nope.pth")


def test_a_non_policy_checkpoint_is_rejected(tmp_path):
    path = tmp_path / "other.pth"
    torch.save({"weight": torch.zeros(1)}, path)
    with pytest.raises(ValueError, match="not a continuous-policy checkpoint"):
        Policy.load(path)


def test_store_loads_each_checkpoint_once(checkpoint):
    store = PolicyStore()
    assert store.get(checkpoint) is store.get(checkpoint)
