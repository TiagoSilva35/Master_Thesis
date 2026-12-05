import numpy as np


class Term:
    """What every term shares. A subclass gives `weights` (one weight per height, for
    each person) and sets `heights` and `covariance`; the value, the band and the
    zero-average directions follow from them.

        term(x) = weights(x) @ heights
    """

    heights: np.ndarray
    covariance: np.ndarray | None  # how unsure the heights are; set when the node is fitted

    def weights(self, *values) -> np.ndarray:
        raise NotImplementedError

    def __call__(self, *values):
        return self.weights(*values) @ self.heights

    def band(self, *values, width: float = 1.96):
        """The term ± width × its spread at these values. 1.96 spreads hold about 95% of a bell."""
        if self.covariance is None:
            raise ValueError("this term has no spread yet; fit its node first")
        weights = self.weights(*values)
        variance = np.sum((weights @ self.covariance) * weights, axis=-1)
        spread = np.sqrt(np.maximum(variance, 0.0))
        middle = weights @ self.heights
        return middle - width * spread, middle + width * spread

    def zero_average_basis(self, *values) -> np.ndarray:
        """Columns spanning every set of heights whose term averages zero over these values.

        The term's average is `average @ heights`, so these are the directions at right
        angles to `average` (the rows after the first in its singular value decomposition).
        """
        average = self.weights(*values).mean(axis=0)
        _, _, directions = np.linalg.svd(average[None, :])
        return directions[1:].T
