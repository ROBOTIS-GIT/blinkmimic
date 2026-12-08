"""Evaluation-guided probe sweeps: tiles, sweep bounds and decay.

Shared by ``train.py`` and external trainers that run the sweep in another simulator.
Everything here is plain tensor arithmetic; no simulator, no RNG draws.
"""

import torch


def probe_tiles(clip_start: torch.Tensor, clip_end: torch.Tensor, tile: int) -> torch.Tensor:
    """First frame of every probe tile: one per ``tile`` frames of each clip, in clip order.

    ``clip_end`` is each clip's last frame; tiles start before the clip's second-to-last frame.
    """
    return torch.cat([torch.arange(int(start), int(end) - 1, tile)
                      for start, end in zip(clip_start.tolist(), clip_end.tolist())]).to(clip_start.device)


def sweep_bounds(tiles, lead, cid, clip_start, clip_end, tile):
    """Start, stop and frame cap of each probe of a sweep; ``cid`` is each tile's clip.

    A probe starts ``lead`` frames before its tile (within the clip) and is done at its tile end
    or at the clip's last frame; finished probes keep stepping with the frame capped at ``fcap``
    so that ``f + 1`` stays in the clip.
    """
    f0 = torch.maximum(tiles - lead, clip_start[cid])
    stop = torch.minimum(tiles + tile, clip_end[cid])
    fcap = torch.minimum(stop, clip_end[cid] - 1)
    return f0, stop, fcap


def sweep_decay(decay: float, count: int, total: int, cycled: bool) -> float:
    """Per-sweep decay. Over one complete cycle of partial sweeps the factors multiply to ``decay``.

    Partial sweeps use different policy snapshots, so this remains an approximation.
    """
    return decay ** (count / total) if cycled else decay
