import ast
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from blinkmimic.evaluation import evaluate_queued


class Motion:
    names = ["long", "fails", "short", "medium"]
    clip_len = torch.tensor([9, 6, 2, 4])
    clip_start = torch.tensor([0, 9, 15, 17])
    clip_end = clip_start + clip_len - 1
    clip_id = torch.repeat_interleave(torch.arange(4), clip_len)

    def goal(self, frames, _):
        return frames[:, None].float()


class Env:
    def __init__(self, width, motion):
        self.num_envs, self.motion = width, motion
        self.f = torch.zeros(width, dtype=torch.long)
        self.done_eval = torch.zeros(width, dtype=torch.bool)
        self.failed_eval = self.done_eval.clone()
        self.fresh = self.done_eval.clone()
        self.started = []
        self.steps = 0

    def reset(self, ids, frames):
        self.f[ids] = frames
        self.fresh[ids] = True
        self.started.extend(self.motion.clip_id[frames].tolist())

    def state(self):
        return None

    def observe(self):
        return self.f[:, None].float()

    def step(self, action):
        assert action.shape[0] == self.num_envs
        clips = self.motion.clip_id[self.f]
        self.f += 1
        failed = (clips == 1) & (self.f - self.motion.clip_start[clips] >= 2)
        self.failed_eval |= failed & ~self.done_eval
        self.done_eval |= failed | (self.f >= self.motion.clip_end[clips])
        self.steps += 1
        return {"r": clips.float() + 1}


class Policy:
    def __init__(self, env):
        self.env = env

    def __call__(self, hist, goal):
        # Reusing a world must not leak the preceding clip's observation history.
        fresh = self.env.fresh
        torch.testing.assert_close(hist[fresh], goal[fresh, None].expand(-1, hist.shape[1], -1))
        self.env.fresh.zero_()
        return torch.zeros(len(hist), 1)

    def load_state_dict(self, state):
        pass

    def eval(self):
        return self

    def to(self, device):
        return self


@pytest.mark.parametrize("width", [1, 2, 3, 8])
def test_queued_results_match_original_with_repeats_and_early_failures(width):
    motion = Motion()
    clips = torch.arange(8) % 4
    env = Env(width, motion)
    returns, failed = evaluate_queued(env, Policy(env), motion, clips, 1, 3)
    torch.testing.assert_close(returns, torch.tensor([8., 4., 3., 12.] * 2))
    assert failed.tolist() == [False, True, False, False] * 2
    assert Counter(env.started) == {0: 2, 1: 2, 2: 2, 3: 2}

    # Compare the complete reported metrics through the real evaluator dispatch.
    tree = ast.parse((Path(__file__).parents[1] / "src/blinkmimic/evaluate.py").read_text())
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("evaluate", "evaluation_result")]
    ns = dict(torch=torch, TrackingSim=Env, motion=motion, dev="cpu", C=4, N=8, W=width,
              clip_of=clips, MAX_STEP_REWARD=1., args=SimpleNamespace(repeats=2),
              networks=SimpleNamespace(), mdp=SimpleNamespace(obs_dim=1), robot=SimpleNamespace(num_joints=1),
              policy_kwargs=lambda *a: {}, Policy=lambda *a, **k: Policy(ns["active_env"]))
    motion.goal_dim = lambda k: 1
    exec(compile(ast.Module(body=funcs, type_ignores=[]), "evaluate.py", "exec"), ns)
    checkpoint = {"args": {"goal_frames": 1, "hist": 3}, "pi": {}}
    ns["active_env"] = Env(width, motion)
    limited = ns["evaluate"](ns["active_env"], checkpoint)
    ns["W"] = 8
    ns["active_env"] = Env(8, motion)
    original = ns["evaluate"](ns["active_env"], checkpoint)
    assert limited == original
