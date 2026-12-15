from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from multilayer_perceptron import (
    Conv2DLayer, DenseNetworkLayer, FlattenLayer, MaxPooling2DLayer, PerceptronNetwork,
)


class ConvTests(unittest.TestCase):
    def test_forward_matches_direct_convolution(self):
        rng = np.random.default_rng(42)
        layer = Conv2DLayer((4, 5, 2), 3, 2, "identity", "xavier_normal", rng=rng)
        inputs = rng.normal(size=(2, 4, 5, 2))
        outputs = layer.forward(inputs)
        expected = np.empty((2, 3, 4, 3))
        weights = layer.parameters["weight"].reshape(2, 2, 2, 3)
        for n, i, j, f in np.ndindex(expected.shape):
            expected[n, i, j, f] = (inputs[n, i:i + 2, j:j + 2] * weights[..., f]).sum()
            expected[n, i, j, f] += layer.parameters["bias"][f]
        np.testing.assert_allclose(outputs, expected, atol=1e-12)

    def test_backward_matches_finite_differences(self):
        rng = np.random.default_rng(42)
        layer = Conv2DLayer((4, 5, 2), 3, 2, "tanh", "xavier_normal", rng=rng)
        inputs = rng.normal(size=(2, 4, 5, 2))
        grad = rng.normal(size=layer.forward(inputs).shape)
        input_gradient = layer.backward(grad)
        arrays = [(inputs, input_gradient)] + [
            (parameter, layer.gradients[name].copy()) for name, parameter in layer.parameters.items()
        ]
        for array, expected in arrays:
            numerical = np.empty_like(array)
            for index in np.ndindex(array.shape):
                value = array[index]
                array[index] = value + 1e-5
                plus = np.sum(layer.forward(inputs) * grad)
                array[index] = value - 1e-5
                minus = np.sum(layer.forward(inputs) * grad)
                array[index] = value
                numerical[index] = (plus - minus) / 2e-5
            np.testing.assert_allclose(numerical, expected, atol=1e-8, rtol=1e-6)


class ShapeTests(unittest.TestCase):
    def test_pool_and_flatten(self):
        layer = MaxPooling2DLayer((3, 5, 2))
        inputs = np.arange(60, dtype=np.float64).reshape(2, 3, 5, 2)
        inputs[..., 1] *= -1
        expected = np.stack((inputs[:, 1:2, 1:4:2, 0], inputs[:, :1, :4:2, 1]), axis=-1)
        output = layer.forward(inputs)
        np.testing.assert_array_equal(output, expected)
        grad = np.zeros_like(inputs)
        grad[:, 1:2, 1:4:2, 0] = 1
        grad[:, :1, :4:2, 1] = 1
        np.testing.assert_array_equal(layer.backward(np.ones_like(output)), grad)
        flatten = FlattenLayer(layer.output_shape)
        np.testing.assert_array_equal(flatten.backward(flatten.forward(output)), output)
        with self.assertRaises(ValueError):
            flatten.forward(inputs)

    def test_rejects_mismatched_layers(self):
        conv = Conv2DLayer((6, 6, 3), 2, 3, "relu", "kaiming_normal")
        layer = FlattenLayer((3, 4, 2))
        with self.assertRaisesRegex(ValueError, "Layer 0"):
            PerceptronNetwork([conv, layer], "mse", "sgd")


class NetworkTests(unittest.TestCase):
    def test_trains_and_round_trips(self):
        rng = np.random.default_rng(1)
        x = rng.normal(0, 0.02, (20, 6, 6, 2))
        labels = np.tile([0, 1], 10)
        x[np.arange(20), :, :, labels] += 1
        y = np.eye(2)[labels]
        conv = Conv2DLayer((6, 6, 2), 3, 3, "relu", "kaiming_normal", rng=rng)
        pool = MaxPooling2DLayer(conv.output_shape)
        flat = FlattenLayer(pool.output_shape)
        dense = DenseNetworkLayer(flat.output_shape[0], 2, "identity", "xavier_normal", rng=rng)
        model = PerceptronNetwork([conv, pool, flat, dense], "cce_with_logits", "adam",
                                  optimizer_parameters={"learning_rate": 0.025}, seed=1)
        before, _ = model.evaluate(x, y)
        original_weights = conv.parameters["weight"].copy()
        model.fit(x, y, epochs=8, batch_size=4, validation=(x, y))
        loss, accuracy = model.evaluate(x, y)
        self.assertLess(loss, before)
        self.assertEqual(accuracy, 1.0)
        self.assertFalse(np.array_equal(original_weights, conv.parameters["weight"]))
        with TemporaryDirectory() as folder:
            path = model.save_network(Path(folder) / "test", classes=np.array(["a", "b"]))
            loaded, extra = PerceptronNetwork.load_network(path)
            np.testing.assert_array_equal(loaded.predict(x), model.predict(x))
            np.testing.assert_array_equal(extra["classes"], ["a", "b"])

    def test_loads_repositorys_existing_dense_model(self):
        path = Path(__file__).resolve().parents[1] / "models" / "tumor_class.npz"
        model, extra = PerceptronNetwork.load_network(path)
        self.assertEqual(model.predict(np.zeros((2, 30))).shape, (2, 2))
        self.assertIn("mean", extra)


if __name__ == "__main__":
    unittest.main()
