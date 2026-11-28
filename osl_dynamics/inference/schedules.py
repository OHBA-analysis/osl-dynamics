"""Values that change with the epoch during training.

Each function returns the value to use in a given epoch (counting from 0).
"""

import numpy as np


def learning_rate(
    epoch: int, initial_learning_rate: float, decay: float, start: int = 0
) -> float:
    """Exponentially decaying learning rate.

    :code:`initial_learning_rate * exp(-decay * max(0, epoch - start))`.

    Parameters
    ----------
    epoch : int
        Epoch.
    initial_learning_rate : float
        Learning rate before the decay starts.
    decay : float
        Decay rate.
    start : int, optional
        Epoch the decay starts.

    Returns
    -------
    learning_rate : float
    """
    return initial_learning_rate * np.exp(-decay * max(0, epoch - start))


def ema_decay(epoch: int, delay: float, forget: float, n_epochs: int) -> float:
    """Decay of the exponential moving average update of a Markov chain.

    :code:`(100 * epoch / n_epochs + 1 + delay) ** -forget`.

    Parameters
    ----------
    epoch : int
        Epoch.
    delay : float
        Delay parameter.
    forget : float
        Forget parameter.
    n_epochs : int
        Total number of epochs.

    Returns
    -------
    decay : float
    """
    return (100 * epoch / n_epochs + 1 + delay) ** -forget
