"""Recurrent and multi-layer perceptron layers."""

from typing import List, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers


def n_trainable_weights(*layers_: layers.Layer) -> int:
    """Number of trainable values in the weights of layers.

    Parameters
    ----------
    *layers_ : tf.keras.layers.Layer
        Layers.

    Returns
    -------
    n : int
        Number of trainable values.
    """
    return sum(
        int(np.prod(weight.shape))
        for layer in layers_
        for weight in layer.trainable_weights
    )


class RNNLayer(layers.Layer):
    """Stack of recurrent layers with dense output layers.

    Each recurrent layer is followed by normalization, an activation and
    dropout. The biases of LSTM layers (including the forget gate) are
    initialized to zero.

    Parameters
    ----------
    rnn_type : str
        Either :code:`'lstm'` or :code:`'gru'`.
    normalization : str
        Either :code:`None`, :code:`'layer'` or :code:`'batch'`.
    activation : str
        Activation after the normalization, e.g. :code:`'elu'`. :code:`None`
        for no activation.
    n_layers : int
        Number of recurrent layers.
    n_units : int
        Number of units in each recurrent layer.
    dropout : float
        Dropout rate after each recurrent layer.
    regularizer : str
        Keras regularizer for the recurrent layers.
    outputs : dict
        Maps the name of each output to :code:`(n_units, activation)` for its
        dense layer.
    bidirectional : bool, optional
        Should the recurrent layers be bidirectional?
    input_dropout : float, optional
        Dropout rate applied to the inputs.
    """

    def __init__(
        self,
        *,
        rnn_type: str,
        normalization: Optional[str],
        activation: Optional[str],
        n_layers: int,
        n_units: int,
        dropout: float,
        regularizer: Optional[str],
        outputs: dict,
        bidirectional: bool = False,
        input_dropout: float = 0.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        rnn_types = {"lstm": layers.LSTM, "gru": layers.GRU}
        if rnn_type not in rnn_types:
            raise NotImplementedError(rnn_type)
        normalizations = {
            "layer": layers.LayerNormalization,
            "batch": layers.BatchNormalization,
        }
        if normalization is not None and normalization not in normalizations:
            raise NotImplementedError(normalization)

        self.description = f"{rnn_type.upper()}, {n_layers} x {n_units} units"
        if bidirectional:
            self.description = f"bidirectional {self.description}"
        if normalization is not None:
            self.description += f", {normalization} normalization"

        self.input_dropout = layers.Dropout(input_dropout)
        self.hidden_layers = []
        rnn_kwargs = {"unit_forget_bias": False} if rnn_type == "lstm" else {}
        for _ in range(n_layers):
            rnn = rnn_types[rnn_type](
                n_units,
                kernel_regularizer=regularizer,
                recurrent_regularizer=regularizer,
                bias_regularizer=regularizer,
                activity_regularizer=regularizer,
                return_sequences=True,
                **rnn_kwargs,
            )
            if bidirectional:
                rnn = layers.Bidirectional(rnn)
            self.hidden_layers.append(rnn)
            if normalization is not None:
                self.hidden_layers.append(normalizations[normalization]())
            self.hidden_layers.append(layers.Activation(activation))
            self.hidden_layers.append(layers.Dropout(dropout))
        self.output_layers = {
            name: layers.Dense(units, activation=output_activation, name=name)
            for name, (units, output_activation) in outputs.items()
        }

    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> dict:
        x = self.input_dropout(inputs, training=training)
        for layer in self.hidden_layers:
            x = layer(x, training=training)
        return {name: layer(x) for name, layer in self.output_layers.items()}

    def summary_rows(self) -> List[tuple]:
        """Rows for the layer in the summary of a model.

        Returns
        -------
        rows : list of tuple
            :code:`(name, details, learned by, number of learned values)`
            for each row.
        """
        return [
            (
                self.name.replace("_", " ").capitalize().replace("rnn", "RNN"),
                self.description,
                "gradient descent",
                n_trainable_weights(self),
            )
        ]


class MultiLayerPerceptronLayer(layers.Layer):
    """Stack of dense layers.

    Each dense layer is followed by normalization, an activation and dropout.

    Parameters
    ----------
    n_layers : int
        Number of dense layers.
    n_units : int
        Number of units in each layer.
    normalization : str
        Either :code:`None`, :code:`'layer'` or :code:`'batch'`.
    activation : str
        Activation after the normalization. :code:`None` for no activation.
    dropout : float
        Dropout rate.
    regularizer : str, optional
        Keras regularizer for the kernels and biases, e.g. :code:`'l1'`.
    regularizer_factor : float, optional
        Factor the regularization is multiplied by.
    """

    def __init__(
        self,
        *,
        n_layers: int,
        n_units: int,
        normalization: Optional[str],
        activation: Optional[str],
        dropout: float,
        regularizer: Optional[str] = None,
        regularizer_factor: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        normalizations = {
            "layer": layers.LayerNormalization,
            "batch": layers.BatchNormalization,
        }
        if normalization is not None and normalization not in normalizations:
            raise NotImplementedError(normalization)
        self.regularizer = tf.keras.regularizers.get(regularizer)
        self.regularizer_factor = regularizer_factor
        if n_layers == 0:
            self.description = "linear"
        else:
            self.description = f"MLP, {n_layers} x {n_units} units"
            if normalization is not None:
                self.description += f", {normalization} normalization"
        self.dense_layers = []
        self.mlp_layers = []
        for _ in range(n_layers):
            dense = layers.Dense(n_units)
            self.dense_layers.append(dense)
            self.mlp_layers.append(dense)
            if normalization is not None:
                self.mlp_layers.append(normalizations[normalization]())
            self.mlp_layers.append(layers.Activation(activation))
            self.mlp_layers.append(layers.Dropout(dropout))

    def call(self, inputs: tf.Tensor, training: Optional[bool] = None) -> tf.Tensor:
        for layer in self.mlp_layers:
            inputs = layer(inputs, training=training)
        return inputs

    def regularization(self) -> tf.Tensor:
        """Regularization of the kernels and biases.

        Returns
        -------
        regularization : tf.Tensor
            Scalar.
        """
        if self.regularizer is None or not self.dense_layers:
            return tf.constant(0.0)
        reg = 0.0
        for layer in self.dense_layers:
            reg += self.regularizer(layer.kernel)
            reg += self.regularizer(layer.bias)
        return reg * self.regularizer_factor
