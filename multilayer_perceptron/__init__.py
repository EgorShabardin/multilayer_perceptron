"""A multilayer perceptron library built on NumPy."""

from .activation_function import AbstractActivationFunction, get_activation
from .loss_function import AbstractLossFunction, TaskType, get_loss_function
from .network import PerceptronNetwork
from .network_layer import AbstractNetworkLayer, Conv2DLayer, DenseNetworkLayer, FlattenLayer, MaxPooling2DLayer, get_layer
from .optimizers import AbstractOptimizer, get_optimizer
from .parameter_initializer import AbstractInitializer, get_initializer

__all__ = [
    "AbstractActivationFunction",
    "AbstractInitializer",
    "AbstractLossFunction",
    "AbstractNetworkLayer",
    "AbstractOptimizer",
    "Conv2DLayer",
    "DenseNetworkLayer",
    "FlattenLayer",
    "MaxPooling2DLayer",
    "PerceptronNetwork",
    "TaskType",
    "get_activation",
    "get_initializer",
    "get_layer",
    "get_loss_function",
    "get_optimizer",
]

__version__ = "0.1.0"