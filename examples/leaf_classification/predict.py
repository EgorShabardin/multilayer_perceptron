import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from multilayer_perceptron import PerceptronNetwork

if __package__:
    from .train import read_image
else:
    from train import read_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the class of a leaf image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("leaves_model.zip"))
    args = parser.parse_args()

    with ZipFile(args.model) as archive, TemporaryDirectory() as temp:
        path = Path(temp) / "model.npz"
        with archive.open("model.npz") as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        network, metadata = PerceptronNetwork.load_network(path)

    image = read_image(args.image, int(metadata["image_size"].item()))
    inputs = np.asarray(image, dtype=np.float64)[None] / 255.0
    label = int(network.predict(inputs)[0].argmax())
    print(metadata["classes"][label])


if __name__ == "__main__":
    main()
