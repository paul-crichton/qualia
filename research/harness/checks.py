"""Design checks that void a comparison when it can't be interpreted."""
from __future__ import annotations


class BaselineFailedError(AssertionError):
    pass


def assert_learns_in_distribution(name: str, id_score: float, chance: float, min_margin: float = 0.25) -> None:
    """A baseline must clear chance by a real margin in-distribution before any OOD comparison.

    Exp 16, 28, 39, 51, 55, 60 and 69 compared against baselines at or near chance at their
    own training length. `min_margin` is the fraction of the gap between chance and 1.0
    that the baseline must cover.
    """
    floor = chance + min_margin * (1.0 - chance)
    if id_score < floor:
        raise BaselineFailedError(
            f"baseline '{name}' scores {id_score:.3f} in-distribution (chance {chance:.3f}, required >= {floor:.3f}); "
            "an OOD comparison against it is void. Fix the baseline's training first."
        )
