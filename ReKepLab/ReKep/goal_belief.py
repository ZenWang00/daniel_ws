"""Target belief of the paper's Eq. (2): VLM prior, proximity and recent progress."""

import numpy as np


DESIGN_RATIO = 3.       # rho: bounds the odds that distance alone can produce
EVIDENCE_GAIN = 2.5     # kappa
MEMORY_LENGTH_M = .10   # L: commanded travel over which old steering is forgotten


class GoalBelief:
    """b_k ~ w_k exp(-d_k/s_d + kappa E_k), with s_d = D_max / ln(rho).

    E_k is a travel-weighted average of the signed fraction of commanded planar
    travel that closes the distance to anchor k. Zero travel changes nothing.
    """

    def __init__(self, prior):
        w = np.asarray(prior, dtype=float)
        if w.ndim != 1 or not len(w) or not np.isfinite(w).all() or np.any(w <= 0.):
            raise ValueError("Each target needs a positive finite prior")
        self.prior = w / w.sum()
        self.evidence = np.zeros(len(w))
        self.belief = self.prior.copy()

    def predict(self, start, end, anchors):
        """Return (belief, evidence) after the command moves from start to end."""
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        anchors = np.asarray(anchors, dtype=float)
        if anchors.shape != (len(self.prior), 2) or not np.isfinite(anchors).all():
            raise ValueError("Expected one finite tabletop anchor per target")
        travel = np.linalg.norm(end - start)
        if travel <= 1e-12:
            return self.belief.copy(), self.evidence.copy()
        after = np.linalg.norm(end - anchors, axis=1)
        progress = (np.linalg.norm(start - anchors, axis=1) - after) / travel
        keep = np.exp(-travel / MEMORY_LENGTH_M)
        evidence = keep * self.evidence + (1. - keep) * progress
        logits = np.log(self.prior) + EVIDENCE_GAIN * evidence
        spacing = np.linalg.norm(anchors[:, None] - anchors[None, :], axis=-1).max()
        if spacing > 1e-9:
            logits -= after * np.log(DESIGN_RATIO) / spacing
        belief = np.exp(logits - logits.max())
        return belief / belief.sum(), evidence

    def update(self, start, end, anchors):
        self.belief, self.evidence = self.predict(start, end, anchors)
        return self.belief.copy()
