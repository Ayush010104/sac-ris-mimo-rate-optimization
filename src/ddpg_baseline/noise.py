"""I.i.d. Gaussian exploration noise with an optional decay schedule."""

import numpy as np


class GaussianNoise:
    def __init__(self, mu: float, sigma: float, size=None):
        self.mu = mu
        self.sigma = sigma
        self.size = size

    def __call__(self):
        return np.random.normal(self.mu, self.sigma, self.size)
