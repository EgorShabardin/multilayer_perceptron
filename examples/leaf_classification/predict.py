import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

if __package__:
    from .project_io import IMAGE_TYPES, PROJECT_ROOT, dialogs
    from .train import read_image
else:
    from project_io import IMAGE_TYPES, PROJECT_ROOT, dialogs
    sys.path.insert(0, str(PROJECT_ROOT))
    from train import read_image

from multilayer_perceptron import PerceptronNetwork


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the class of a leaf image.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("leaves_model.zip"))
    gui = len(sys.argv) == 1
    if gui:
        with dialogs() as (files, _, _):
            model = files.askopenfilename(title="Выбери модель", initialdir=PROJECT_ROOT / "models",
                                          filetypes=[("Архив ZIP", "*.zip")])
            if not model:
                return
            image = files.askopenfilename(title="Выбери фото", initialdir=PROJECT_ROOT,
                                          filetypes=IMAGE_TYPES)
            if not image:
                return
        args = parser.parse_args([image, "--model", model])
    else:
        args = parser.parse_args()

    with ZipFile(args.model) as archive, TemporaryDirectory() as temp:
        path = Path(temp) / "model.npz"
        with archive.open("model.npz") as source, path.open("wb") as target:
            shutil.copyfileobj(source, target)
        network, metadata = PerceptronNetwork.load_network(path)

    image = read_image(args.image, int(metadata["image_size"].item()))
    inputs = np.asarray(image, dtype=np.float64)[None] / 255.0
    label = int(network.predict(inputs)[0].argmax())
    result = str(metadata["classes"][label])
    print(result)
    if gui:
        with dialogs() as (_, messages, _):
            messages.showinfo("Класс изображения", result)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        if len(sys.argv) != 1:
            raise
        with dialogs() as (_, messages, _):
            messages.showerror("Ошибка предсказания", str(exc))
