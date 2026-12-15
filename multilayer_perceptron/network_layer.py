from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from .activation_function import AbstractActivationFunction, get_activation
from .parameter_initializer import AbstractInitializer, get_initializer
from .registry import Registry


class AbstractNetworkLayer(ABC):
    """Base class for network layers.

    A layer owns its trainable parameters and the gradients.
    """

    layer_type: str
    _input_shape: tuple[int, ...]
    _output_shape: tuple[int, ...]

    def __init__(self) -> None:
        """Initializes a layer with no parameters."""
        self._parameters: dict[str, NDArray[np.float64]] = {}
        self._gradients: dict[str, NDArray[np.float64]] = {}

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Input shape without the batch dimension."""
        return self._input_shape

    @property
    def output_shape(self) -> tuple[int, ...]:
        """Output shape without the batch dimension."""
        return self._output_shape

    def _validate_input(self, input_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        input_matrix = np.asarray(input_matrix, dtype=np.float64)
        if input_matrix.shape[1:] != self.input_shape:
            raise ValueError(f"Expected shape (batch, {self.input_shape}), got {input_matrix.shape}")
        return input_matrix

    def _validate_gradient(self, output_gradient: NDArray[np.float64],
                           batch_size: int | None) -> NDArray[np.float64]:
        if batch_size is None:
            raise RuntimeError("backward() was called before forward()")
        output_gradient = np.asarray(output_gradient, dtype=np.float64)
        expected = (batch_size, *self.output_shape)
        if output_gradient.shape != expected:
            raise ValueError(f"Expected gradient shape {expected}, got {output_gradient.shape}")
        return output_gradient

    @property
    def parameters(self) -> dict[str, NDArray[np.float64]]:
        """Trainable parameters."""
        return self._parameters

    @property
    def gradients(self) -> dict[str, NDArray[np.float64]]:
        """Gradients of the loss with respect to each parameter."""
        return self._gradients

    def set_parameters(self, parameters: dict[str, NDArray[np.float64]]) -> None:
        """Copies parameter values into the layer.

        Args:
            parameters (dict[str, NDArray[np.float64]]): New values by name.

        Raises:
            KeyError: If a name is not a parameter of this layer.
            ValueError: If a value shape differs from the parameter shape.
        """
        converted: dict[str, NDArray[np.float64]] = {}
        for name, value in parameters.items():
            if name not in self._parameters:
                expected_names: str = ", ".join(sorted(self._parameters))
                raise KeyError(f"Unknown parameter '{name}'. Expected one of: {expected_names}")
            array: NDArray[np.float64] = np.asarray(value, dtype=np.float64)
            expected_shape: tuple[int, ...] = self._parameters[name].shape
            if array.shape != expected_shape:
                raise ValueError(f"Parameter '{name}' must have shape {expected_shape}, got {array.shape}")
            converted[name] = array

        for name, array in converted.items():
            self._parameters[name][...] = array

    @property
    @abstractmethod
    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to recreate this layer."""
    
    @abstractmethod
    def forward(self, input_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        """Computes the layer output and caches what backward needs."""

    @abstractmethod
    def backward(self, output_gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        """Stores parameter gradients and returns the gradient for the input."""


_LAYER_REGISTRY: Registry[AbstractNetworkLayer] = Registry("Layers")


@_LAYER_REGISTRY.register("dense")
class DenseNetworkLayer(AbstractNetworkLayer):
    """Fully connected layer: y = activation(x @ W + b)."""

    layer_type = "dense"

    def __init__(self, in_features: int, out_features: int, activation_name: str,
                 initialization_name: str, *, rng: np.random.Generator | int | None = None,
                 activation_kwargs: dict[str, Any] | None = None) -> None:
        """Initializes the layer and its parameters.

        Args:
            in_features (int): The number of input features.
            out_features (int): The number of output features.
            activation_name (str): Registered activation name.
            initialization_name (str): Registered initializer name.
            rng (np.random.Generator | int | None): Random number generator
                or seed for weight initialization.
            activation_kwargs (dict[str, Any] | None): Extra keyword arguments
                for the activation.

        Raises:
            KeyError: If the activation or initializer name is not registered.
            ValueError: If a dimension is not a positive integer or the activation
                arguments are invalid.
        """
        super().__init__()
        for name, value in (("in_features", in_features), ("out_features", out_features)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        
        self._in_features: int = in_features
        self._out_features: int = out_features
        self._input_shape = (in_features,)
        self._output_shape = (out_features,)
        self._activation_name: str = activation_name
        self._initialization_name: str = initialization_name
        self._activation_kwargs: dict[str, Any] = dict(activation_kwargs or {})

        self._activation_function: AbstractActivationFunction = \
            get_activation(activation_name, **(activation_kwargs or {}))
        self._initializer: AbstractInitializer = \
            get_initializer(initialization_name, in_features, out_features, self._activation_function.gain)

        self._input_matrix: NDArray[np.float64] | None = None
        self._parameters = self._initializer.init_parameters(rng)
        self._gradients = {name: np.zeros_like(value) for name, value in self._parameters.items()}

    def forward(self, input_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        """Computes activation(x @ W + b).

        Args:
            input_matrix (NDArray[np.float64]): Activation of the previous layer.

        Returns:
            NDArray[np.float64]: Activation of the current layer.

        Raises:
            ValueError: If the input is the wrong size.
        """
        input_matrix = np.asarray(input_matrix, dtype=np.float64)
        if input_matrix.ndim != 2 or input_matrix.shape[1] != self._in_features:
            raise ValueError(f"Expected input of shape (batch, {self._in_features}), got {input_matrix.shape}")
        self._input_matrix = input_matrix
        pre_activation: NDArray[np.float64] = input_matrix @ self._parameters["weight"] + self._parameters["bias"]
        return self._activation_function.forward(pre_activation)

    def backward(self, output_gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        """Computes parameter gradients and the gradient for the input.

        Args:
            output_gradient (NDArray[np.float64]): Gradient of the loss with
                respect to the layer output.

        Returns:
            NDArray[np.float64]: Gradient of the loss with respect to the layer input.

        Raises:
            RuntimeError: If called before forward.
            ValueError: If the gradient shape differs from the output shape.
        """
        if self._input_matrix is None:
            raise RuntimeError("backward() was called before forward()")
        delta: NDArray[np.float64] = self._activation_function.backward(output_gradient)
        self._gradients["weight"][...] = self._input_matrix.T @ delta
        self._gradients["bias"][...] = np.sum(delta, axis=0)
        return delta @ self._parameters["weight"].T

    @property
    def config(self) -> dict[str, Any]:
        """Constructor arguments needed to recreate this layer."""
        return {
            "in_features": self._in_features,
            "out_features": self._out_features,
            "activation_name": self._activation_name,
            "initialization_name": self._initialization_name,
            "activation_kwargs": dict(self._activation_kwargs)
        }


def _check_shape(shape: tuple[int, ...], ndim: int | None = None) -> tuple[int, ...]:
    shape = tuple(shape)
    if not shape or (ndim is not None and len(shape) != ndim) or any(
        type(size) is not int or size <= 0 for size in shape
    ):
        raise ValueError(f"Invalid input shape: {shape}")
    return shape


@_LAYER_REGISTRY.register("conv2d")
class Conv2DLayer(AbstractNetworkLayer):
    """Trainable NHWC convolution with stride 1 and no padding."""

    layer_type = "conv2d"

    def __init__(self, input_shape: tuple[int, int, int], out_channels: int,
                 kernel_size: int, activation_name: str, initialization_name: str, *,
                 rng: np.random.Generator | int | None = None,
                 activation_kwargs: dict[str, Any] | None = None) -> None:
        super().__init__()
        self._input_shape = _check_shape(input_shape, 3)
        height, width, channels = self.input_shape
        if type(kernel_size) is not int or not 1 <= kernel_size <= min(height, width):
            raise ValueError("kernel_size must be positive and fit the input image")
        if type(out_channels) is not int or out_channels <= 0:
            raise ValueError("out_channels must be a positive integer")

        self._kernel_size = kernel_size
        self._output_shape = (height - kernel_size + 1, width - kernel_size + 1, out_channels)
        self._activation_name = activation_name
        self._initialization_name = initialization_name
        self._activation_kwargs = dict(activation_kwargs or {})

        self._activation_function = get_activation(activation_name, **self._activation_kwargs)
        patch_size = kernel_size ** 2 * channels
        initializer = get_initializer(initialization_name, patch_size, out_channels,
                                      self._activation_function.gain)
        self._parameters = initializer.init_parameters(rng)
        self._gradients = {name: np.zeros_like(value) for name, value in self._parameters.items()}
        self._patches: NDArray[np.float64] | None = None
        self._batch_size: int | None = None

    @property
    def config(self) -> dict[str, Any]:
        return {
            "input_shape": self.input_shape,
            "out_channels": self.output_shape[-1],
            "kernel_size": self._kernel_size,
            "activation_name": self._activation_name,
            "initialization_name": self._initialization_name,
            "activation_kwargs": dict(self._activation_kwargs),
        }

    def forward(self, input_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        input_matrix = self._validate_input(input_matrix)
        self._batch_size = len(input_matrix)
        k = self._kernel_size
        windows = sliding_window_view(input_matrix, (k, k), axis=(1, 2))
        self._patches = windows.transpose(0, 1, 2, 4, 5, 3).reshape(
            -1, k * k * self.input_shape[-1]
        )
        output = self._patches @ self._parameters["weight"] + self._parameters["bias"]
        return self._activation_function.forward(output.reshape(self._batch_size, *self.output_shape))

    def backward(self, output_gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        output_gradient = self._validate_gradient(output_gradient, self._batch_size)
        assert self._patches is not None and self._batch_size is not None
        height, width, filters = self.output_shape
        k, channels = self._kernel_size, self.input_shape[-1]
        delta = self._activation_function.backward(output_gradient).reshape(-1, filters)

        self._gradients["weight"][...] = self._patches.T @ delta
        self._gradients["bias"][...] = delta.sum(axis=0)
        patch_gradient = (delta @ self._parameters["weight"].T).reshape(
            self._batch_size, height, width, k, k, channels
        )

        input_gradient = np.zeros((self._batch_size, *self.input_shape), dtype=np.float64)
        for row in range(k):
            for col in range(k):
                input_gradient[:, row:row + height, col:col + width, :] += patch_gradient[:, :, :, row, col, :]
        return input_gradient


@_LAYER_REGISTRY.register("maxpool2d")
class MaxPooling2DLayer(AbstractNetworkLayer):
    """2 x 2 max pooling with stride 2. Unpaired bottom/right pixels are dropped."""

    layer_type = "maxpool2d"

    def __init__(self, input_shape: tuple[int, int, int]) -> None:
        super().__init__()
        self._input_shape = _check_shape(input_shape, 3)
        height, width, channels = self.input_shape
        if min(height, width) < 2:
            raise ValueError("Max pooling requires height and width of at least two")
        self._output_shape = (height // 2, width // 2, channels)
        self._indices: NDArray[np.intp] | None = None

    @property
    def config(self) -> dict[str, Any]:
        return {"input_shape": self.input_shape}

    def forward(self, input_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        input_matrix = self._validate_input(input_matrix)
        height, width, channels = self.output_shape
        windows = input_matrix[:, :2 * height, :2 * width, :].reshape(
            len(input_matrix), height, 2, width, 2, channels
        )
        windows = windows.transpose(0, 1, 3, 5, 2, 4).reshape(
            len(input_matrix), height, width, channels, 4
        )
        self._indices = windows.argmax(axis=-1, keepdims=True)
        return np.take_along_axis(windows, self._indices, axis=-1)[..., 0]

    def backward(self, output_gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        output_gradient = self._validate_gradient(
            output_gradient, None if self._indices is None else len(self._indices)
        )
        assert self._indices is not None
        height, width, channels = self.output_shape
        windows = np.zeros((*output_gradient.shape, 4), dtype=np.float64)
        np.put_along_axis(windows, self._indices, output_gradient[..., None], axis=-1)
        windows = windows.reshape(len(output_gradient), height, width, channels, 2, 2)
        input_gradient = np.zeros((len(output_gradient), *self.input_shape), dtype=np.float64)
        input_gradient[:, :2 * height, :2 * width, :] = windows.transpose(0, 1, 4, 2, 5, 3).reshape(
            len(output_gradient), 2 * height, 2 * width, channels
        )
        return input_gradient


@_LAYER_REGISTRY.register("flatten")
class FlattenLayer(AbstractNetworkLayer):
    """Flattens each sample without merging the batch dimension."""

    layer_type = "flatten"

    def __init__(self, input_shape: tuple[int, ...]) -> None:
        super().__init__()
        self._input_shape = _check_shape(input_shape)
        self._output_shape = (int(np.prod(input_shape)),)
        self._batch_size: int | None = None

    @property
    def config(self) -> dict[str, Any]:
        return {"input_shape": self.input_shape}

    def forward(self, input_matrix: NDArray[np.float64]) -> NDArray[np.float64]:
        input_matrix = self._validate_input(input_matrix)
        self._batch_size = len(input_matrix)
        return input_matrix.reshape(self._batch_size, *self.output_shape)

    def backward(self, output_gradient: NDArray[np.float64]) -> NDArray[np.float64]:
        output_gradient = self._validate_gradient(output_gradient, self._batch_size)
        return output_gradient.reshape(len(output_gradient), *self.input_shape)


def get_layer(layer_name: str, **kwargs: Any) -> AbstractNetworkLayer:
    """Creates a layer by its registered name."""
    return _LAYER_REGISTRY.create(layer_name, **kwargs)
