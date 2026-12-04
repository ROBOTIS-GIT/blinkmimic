"""Opt-in value bounds leave the critic regression and default updates intact."""

import argparse
import ast
from pathlib import Path

import pytest
import torch
from torch import nn

from blinkmimic.learner import PolicyLearner, PolicyUpdateCfg
from blinkmimic.objective import actor_objective


def make_learner(**overrides):
    settings = dict(hist=1, goal_frames=1, horizon=3, pi_batch=2, gamma=0.99, lam=0.95,
                    contact_reward=0.25, critic_epochs=1, critic_minibatches=1,
                    pi_clip_value=0.1, pi_ema=0.0)
    settings.update(overrides)
    return PolicyLearner(PolicyUpdateCfg(**settings), nn.Linear(1, 1), nn.Linear(1, 1),
                         None, None, None, None, None, lambda x: x)


def original_targets(cfg, values, rewards, dones):
    result, targets = values[-1], []
    for t in range(cfg.horizon - 1, -1, -1):
        result = rewards[t] + cfg.gamma * (1 - dones[t]) * (
            (1 - cfg.lam) * values[t + 1] + cfg.lam * result)
        targets.append(result)
    return torch.stack(targets[::-1])


def test_native_value_cap_flag_is_opt_in():
    tree = ast.parse((Path(__file__).parents[1] / "src/blinkmimic/train.py").read_text())
    argument = next(n for n in tree.body if isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Call) and n.value.args
                    and isinstance(n.value.args[0], ast.Constant)
                    and n.value.args[0].value == "--critic_value_cap")
    parser = argparse.ArgumentParser()
    exec(compile(ast.Module(body=[argument], type_ignores=[]), "train.py", "exec"), {"parser": parser})
    assert parser.parse_args([]).critic_value_cap is False
    assert parser.parse_args(["--critic_value_cap"]).critic_value_cap is True


def test_default_keeps_original_values_targets_and_gradients():
    learner = make_learner()
    values = torch.tensor([[5., -20.], [100., -30.], [500., -40.], [1000., -50.]])
    rewards = torch.tensor([[0.1, -2.], [0.05, -3.], [0.11, -4.]])
    dones = torch.tensor([[0., 0.], [0.2, 1.], [0., 0.]])
    assert learner.value_cap is None
    assert learner._cap_value(values) is values
    assert torch.equal(learner._gae_targets(values, rewards, dones),
                       original_targets(learner.cfg, values, rewards, dones))
    bootstrap = torch.tensor([-100., 5., 1000.], requires_grad=True)
    learner._cap_value(bootstrap).sum().backward()
    assert torch.equal(bootstrap.grad, torch.ones_like(bootstrap))


@pytest.mark.parametrize("contact_reward,expected", [(0., 10.), (0.25, 11.), (-0.25, 10.)])
def test_bound_includes_contact_reward(contact_reward, expected):
    learner = make_learner(critic_value_cap=True, contact_reward=contact_reward)
    assert learner.value_cap == pytest.approx(expected)


@pytest.mark.parametrize("gamma", [-0.1, 1.0, float("nan")])
def test_cap_requires_discounted_finite_return(gamma):
    with pytest.raises(ValueError, match="0 <= gamma < 1"):
        make_learner(critic_value_cap=True, gamma=gamma)


def test_gae_caps_input_values_and_final_targets_without_lower_bound():
    learner = make_learner(critic_value_cap=True)
    values = torch.tensor([[5., -20.], [100., -30.], [500., -40.], [1000., -50.]])
    rewards = torch.tensor([[0.1, -2.], [0.05, -3.], [20., -4.]])
    dones = torch.tensor([[0., 0.], [0.2, 1.], [0., 0.]])
    result = learner._gae_targets(values, rewards, dones)
    expected = original_targets(learner.cfg, values.clamp(max=11.), rewards, dones).clamp(max=11.)
    torch.testing.assert_close(result, expected)
    assert result.max() <= 11.
    assert result.min() < -11.


def test_bootstrap_cap_blocks_overestimated_value_gradient_only():
    learner = make_learner(critic_value_cap=True)
    bootstrap = torch.tensor([-100., 5., 1000.], requires_grad=True)
    reward = torch.zeros(3, 3, requires_grad=True)
    objective, _, _ = actor_objective(reward, torch.zeros_like(reward),
                                     learner._cap_value(bootstrap), learner.cfg.gamma)
    objective.sum().backward()
    torch.testing.assert_close(bootstrap.grad, torch.tensor([0.99 ** 3, 0.99 ** 3, 0.]))
    assert (reward.grad > 0).all()  # reward learning continues even above the bootstrap cap


def test_critic_regression_still_corrects_output_above_bound():
    learner = make_learner(critic_value_cap=True)
    with torch.no_grad():
        learner.critic.weight.zero_()
        learner.critic.bias.fill_(100.)
    loss = learner._critic_loss(torch.zeros(2, 1), torch.full((2, 1), 11.))
    loss.backward()
    assert loss.item() == pytest.approx(89. ** 2)
    assert learner.critic.bias.grad.item() == pytest.approx(178.)
