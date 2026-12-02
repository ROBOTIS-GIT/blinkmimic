from types import SimpleNamespace

import torch

from blinkmimic.motion import MotionLib


def make_motion():
    lengths = [2, 50, 51, 300, 301, 302, 351]
    frames = sum(lengths)
    motion = MotionLib.__new__(MotionLib)
    motion.device = "cpu"
    motion.root_p = torch.zeros(frames, 3)
    motion.root_R = torch.eye(3).repeat(frames, 1, 1)
    motion.root_v = torch.zeros(frames, 3)
    motion.root_w = torch.zeros(frames, 3)
    motion.q = motion.qd = torch.zeros(frames, 1)
    kin = SimpleNamespace(forward=lambda p, R, v, w, q, qd: (p[:, None], R[:, None], v[:, None], w[:, None]))
    motion.prepare_reference(lengths, kin, chunk_size=128)
    return motion


def test_bins_cover_valid_transitions_without_terminal_only_bins():
    motion = make_motion()
    assert torch.bincount(motion.bin_clip).tolist() == [1, 1, 1, 6, 6, 7, 7]
    assert torch.all(motion.bin_start < motion.clip_end[motion.bin_clip])
    # The terminal frame remains part of its own clip and its last valid bin.
    assert torch.equal(motion.bin_clip[motion.frame_bin], motion.clip_id)
    assert torch.equal(motion.frame_bin[motion.clip_end], motion.frame_bin[motion.clip_end - 1])
    assert torch.equal(motion.future_frames(motion.clip_end - 1, 2), motion.clip_end[:, None].expand(-1, 2))


def test_sampling_every_bin_keeps_next_frame_in_same_clip(monkeypatch):
    from blinkmimic.env import TrackingSim

    motion = make_motion()
    count = motion.num_bins
    env = SimpleNamespace(
        motion=motion, device="cpu", bin_G=torch.zeros(count),
        bin_w_avg=torch.full((count,), 1 / count), bin_fail=torch.zeros(count),
        bin_prev=torch.arange(count), G_max=1.0, fail_reset=0.0,
        focus_static=False, focus_q=None,
    )
    # Exercise every bin, including the final bin of each clip, deterministically.
    monkeypatch.setattr(torch, "multinomial", lambda probs, n, replacement: torch.arange(count))
    for fraction in (0.0, 0.999):
        monkeypatch.setattr(torch, "rand", lambda n, device: torch.full((n,), fraction, device=device))
        frames, bins = TrackingSim.sample_frames(env, count)
        assert torch.equal(motion.frame_bin[frames], bins)
        assert torch.equal(motion.clip_id[frames + 1], motion.bin_clip[bins])
