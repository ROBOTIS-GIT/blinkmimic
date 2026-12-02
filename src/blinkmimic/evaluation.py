"""Bounded-memory evaluation with completed worlds refilled from a clip queue."""

import torch


@torch.no_grad()
def evaluate_queued(env, policy, motion, clip_of, goal_frames, history):
    """Return rewards and failures in ``clip_of`` order, including repeated clips.

    Evaluate every requested rollout once. Simulator width stays fixed, but worlds
    start the next clip as soon as they finish. Batch-dependent physics roundoff
    and randomization draws need not match an all-worlds-at-once evaluation.
    """
    device = clip_of.device
    total, width = len(clip_of), env.num_envs
    order = torch.argsort(motion.clip_len[clip_of], descending=True, stable=True)
    jobs = order[:width].clone()
    next_job = width
    clips = clip_of[jobs]
    active = torch.ones(width, dtype=torch.bool, device=device)
    fresh = active.clone()
    returns = torch.zeros(total, device=device)
    failures = torch.zeros(total, dtype=torch.bool, device=device)
    running = torch.zeros(width, device=device)
    env.done_eval.zero_()
    env.failed_eval.zero_()
    env.reset(torch.arange(width, device=device), motion.clip_start[clips].clone())
    hist = None
    while bool(active.any()):
        obs = env.observe().unsqueeze(1)
        initial = obs.expand(-1, history, -1)
        hist = initial.clone() if hist is None else torch.where(
            fresh[:, None, None], initial, torch.cat((hist[:, 1:], obs), 1)
        )
        action = policy(hist, motion.goal(env.f, goal_frames))
        alive = active & ~env.done_eval
        out = env.step(action)
        running += torch.where(alive, out["r"], 0.0)
        finished = (active & env.done_eval).nonzero(as_tuple=False).flatten()
        fresh.zero_()
        if len(finished):
            returns[jobs[finished]] = running[finished]
            failures[jobs[finished]] = env.failed_eval[finished]
            count = min(len(finished), total - next_job)
            active[finished] = False
            if count:
                ids = finished[:count]
                jobs[ids] = order[next_job:next_job + count]
                next_job += count
                clips[ids] = clip_of[jobs[ids]]
                env.done_eval[ids] = False
                env.failed_eval[ids] = False
                env.reset(ids, motion.clip_start[clips[ids]].clone())
                running[ids] = 0
                active[ids] = True
                fresh[ids] = True
        # Finished idle worlds still step alongside active worlds.
        env.f = torch.minimum(env.f, motion.clip_end[clips] - 1)
    return returns, failures
