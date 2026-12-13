"""Input times are seconds. Feature y grows downward; the foot coordinates are hip-relative."""
import numpy as np


def landing_shift(grid, features, names, tcn_labels, event_s, fps):
    step = 1 / fps
    offsets = np.arange(-1, 2)
    candidates = event_s + offsets * step
    stencil = candidates[:, None] + offsets * step
    onset = np.flatnonzero(tcn_labels == 1)
    if not len(onset) or stencil.min() < grid[0] or stencil.max() > grid[-1]:
        return 0, 'incomplete_window'
    distances = np.abs(candidates - grid[onset[0]])
    nearest = np.flatnonzero(np.isclose(distances, distances.min(), rtol=0, atol=1e-12))
    if len(nearest) != 1:
        return 0, 'tcn_tie'
    vote = int(nearest[0])
    for joint, vis_name in [('heel', 'heel'), ('foot_index', 'toe')]:
        def sample(name):
            return np.interp(stencil.ravel(), grid, features[:, names.index(name)]).reshape(3, 3)
        vis = sample(f'tracked_{vis_name}_visibility')
        y = sample(f'tracked_{joint}_y')
        if not np.isfinite(y).all() or not np.isfinite(vis).all() or vis.min() < .5:
            return 0, 'visibility_or_missing'
        before, after = np.diff(y, axis=1).T
        decel = before - after
        eligible = (before > 0) & (decel > 0)
        if not eligible.any():
            return 0, 'no_downward_deceleration'
        winners = np.flatnonzero(eligible & np.isclose(decel, decel[eligible].max(), rtol=0, atol=1e-12))
        if len(winners) != 1 or winners[0] != vote:
            return 0, 'disagreement_or_tie'
    return int(offsets[vote]), 'agreement'
