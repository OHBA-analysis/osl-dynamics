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


def kl_annealing_factor(
    epoch: int, curve: str, sharpness: float, n_epochs: int
) -> float:
    """Factor the KL loss is multiplied by.

    The factor increases from 0 to 1 over :code:`n_epochs` and is 1 after.

    Parameters
    ----------
    epoch : int
        Epoch.
    curve : str
        :code:`'linear'` for :code:`epoch / n_epochs` or :code:`'tanh'` for
        :code:`0.5 * tanh(sharpness * (epoch - 0.5 * n_epochs) / n_epochs)
        + 0.5`.
    sharpness : float
        Sharpness of the :code:`'tanh'` curve.
    n_epochs : int
        Number of annealing epochs.

    Returns
    -------
    factor : float
    """
    if epoch >= n_epochs:
        return 1.0
    if curve == "tanh":
        return 0.5 * np.tanh(sharpness * (epoch - 0.5 * n_epochs) / n_epochs) + 0.5
    if curve == "linear":
        return epoch / n_epochs
    raise NotImplementedError(curve)


def gumbel_temperature(
    epoch: int,
    *,
    curve: str,
    initial_temperature: float,
    final_temperature: float,
    slope: float,
    n_epochs: int,
) -> float:
    """Temperature of a Gumbel-Softmax distribution.

    Parameters
    ----------
    epoch : int
        Epoch.
    curve : str
        :code:`'linear'` decreases the temperature linearly from the initial
        to the final value over :code:`n_epochs`. :code:`'exp'` gives
        :code:`max(final_temperature, initial_temperature * exp(-slope *
        epoch))`.
    initial_temperature : float
        Temperature in the first epoch.
    final_temperature : float
        Final temperature.
    slope : float
        Slope of the :code:`'exp'` curve.
    n_epochs : int
        Number of epochs over which the :code:`'linear'` curve decreases.

    Returns
    -------
    temperature : float
    """
    if curve == "linear":
        temperatures = np.linspace(initial_temperature, final_temperature, n_epochs)
        return temperatures[min(epoch, n_epochs - 1)]
    if curve == "exp":
        return max(final_temperature, initial_temperature * np.exp(-slope * epoch))
    raise NotImplementedError(curve)
