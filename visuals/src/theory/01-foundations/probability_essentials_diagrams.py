"""Diagrams for theory/01-foundations/probability-essentials.md."""

import numpy as np

from common.diagram import *


def cross_entropy_split():
    """DT2: cross-entropy as the entropy plus the KL divergence, and the KL divergence in both directions."""
    p, q = np.array([0.8, 0.15, 0.05]), np.array([0.3, 0.3, 0.4])      # the two distributions of the note's code
    entropy = -(p * np.log(p)).sum()
    cross = -(p * np.log(q)).sum()
    kl, reverse = (p * np.log(p / q)).sum(), (q * np.log(q / p)).sum()
    assert [f"{v:.3f}" for v in (entropy, cross, kl, reverse)] == ["0.613", "1.190", "0.577", "0.745"]
    assert np.isclose(cross, entropy + kl)

    SCALE = (WIDTH - 2 * MARGIN) / (entropy + reverse)                 # pixels per nat, the same for every bar
    page = Page(height=232)

    # The whole and its two parts.
    whole = Box(MARGIN, 56, cross * SCALE, 48)
    page.bracket(whole.x, whole.x2, whole.y - 8, f"cross-entropy H(p, q) = {cross:.3f} nats", "above", size=BODY,
                 color=INK)
    floor, extra = page.bar(whole.x, whole.y, whole.h, [(entropy, f"entropy H(p)  {entropy:.3f}", PRIMARY),
                                                        (kl, f"KL(p ‖ q)  {kl:.3f}", HOT)], SCALE, BODY)
    page.text(floor.x, floor.y2 + 18, "the floor: no model gets below it", SMALL, PRIMARY)
    page.text(extra.x + 10, extra.y2 + 18, "the cost of being wrong", SMALL, HOT)

    # The KL divergence the other way round, measured from the same line, with the first one's length marked.
    other = page.bar(extra.x, 162, whole.h, [(reverse, f"KL(q ‖ p)  {reverse:.3f}", VIOLET)], SCALE, BODY)[0]
    page.line([(extra.x, extra.y2), (extra.x, other.y2)])
    page.line([(extra.x2, extra.y2), (extra.x2, other.y)], HOT, dashed=True)
    page.line([(extra.x2, other.y), (extra.x2, other.y2)], BG, dashed=True)
    page.text(extra.x - 16, other.cy - 11, "p and q swapped", BODY, INK, "right")
    page.text(extra.x - 16, other.cy + 11, "a different cost", SMALL, VIOLET, "right")
    return page
