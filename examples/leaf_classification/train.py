import argparse
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

if __package__:
    from .project_io import PROJECT_ROOT, class_folders, dialogs
else:
    from project_io import PROJECT_ROOT, class_folders, dialogs
    sys.path.insert(0, str(PROJECT_ROOT))

from multilayer_perceptron import (
    Conv2DLayer, DenseNetworkLayer, FlattenLayer, MaxPooling2DLayer, PerceptronNetwork,
)


AUGMENTATIONS = ("flip", "rotate", "translate", "crop", "brightness", "contrast")


def read_image(path: Path, size: int) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def split_images(folder: Path, validation_fraction: float, rng: np.random.Generator):
    classes = class_folders(folder)
    if len(classes) < 2:
        raise ValueError("Provide at least two class subdirectories containing images")

    train, validation = [], []
    for name, paths in classes.items():
        if len(paths) < 2:
            raise ValueError(f"{name}: need at least two images for the train/validation split")
        order = rng.permutation(len(paths))
        count = min(len(paths) - 1, max(1, round(len(paths) * validation_fraction)))
        validation.append([paths[i] for i in order[:count]])
        train.append([paths[i] for i in order[count:]])
    return list(classes), train, validation


def augment(image: Image.Image, name: str, rng: np.random.Generator) -> Image.Image:
    width, height = image.size
    size = min(width, height)
    match name:
        case "flip":
            return ImageOps.mirror(image)
        case "rotate":
            return image.rotate(float(rng.choice([-1, 1]) * rng.uniform(8, 24)),
                                resample=Image.Resampling.BILINEAR, fillcolor=image.getpixel((0, 0)))
        case "translate":
            shift = max(1, size // 12)
            dx, dy = rng.choice([-shift, shift], size=2)
            return image.transform(image.size, Image.Transform.AFFINE,
                                   (1, 0, int(dx), 0, 1, int(dy)),
                                   resample=Image.Resampling.BILINEAR, fillcolor=image.getpixel((0, 0)))
        case "crop":
            border = max(1, size // 12)
            return image.crop((border, border, width - border, height - border)).resize(
                image.size, Image.Resampling.BILINEAR
            )
        case "brightness":
            return ImageEnhance.Brightness(image).enhance(float(rng.choice([0.75, 1.25])))
        case "contrast":
            return ImageEnhance.Contrast(image).enhance(float(rng.choice([0.75, 1.25])))
    raise ValueError(f"Unknown augmentation: {name}")


def prepare_training(classes, split, size, rng, archive):
    target_size = max(map(len, split))
    samples = np.empty((len(classes) * target_size, size, size, 3), dtype=np.float64)
    labels = np.repeat(np.arange(len(classes)), target_size)
    for label, (name, paths) in enumerate(zip(classes, split)):
        start = label * target_size
        originals = [read_image(path, size) for path in paths]
        for i, image in enumerate(originals):
            samples[start + i] = np.asarray(image) / 255.0
        for i in range(len(originals), target_size):
            index = int(rng.integers(len(originals)))
            kind = AUGMENTATIONS[(i - len(originals)) % len(AUGMENTATIONS)]
            image = augment(originals[index], kind, rng)
            samples[start + i] = np.asarray(image) / 255.0
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            archive.writestr(f"augmented/{name}/{paths[index].stem}_{i}_{kind}.png", buffer.getvalue())
    return samples, np.eye(len(classes))[labels]


def prepare_validation(split, size):
    images = [np.asarray(read_image(path, size)) for paths in split for path in paths]
    labels = [label for label, paths in enumerate(split) for _ in paths]
    return np.asarray(images, dtype=np.float64) / 255.0, np.eye(len(split))[labels]


def create_network(size: int, classes: int, seed: int) -> PerceptronNetwork:
    rng = np.random.default_rng(seed)
    conv1 = Conv2DLayer((size, size, 3), 8, 3, "relu", "kaiming_normal", rng=rng)
    pool1 = MaxPooling2DLayer(conv1.output_shape)
    conv2 = Conv2DLayer(pool1.output_shape, 16, 3, "relu", "kaiming_normal", rng=rng)
    pool2 = MaxPooling2DLayer(conv2.output_shape)
    flatten = FlattenLayer(pool2.output_shape)
    hidden = DenseNetworkLayer(flatten.output_shape[0], 32, "relu", "kaiming_normal", rng=rng)
    output = DenseNetworkLayer(32, classes, "identity", "xavier_normal", rng=rng)
    return PerceptronNetwork([conv1, pool1, conv2, pool2, flatten, hidden, output],
                             "cce_with_logits", "adam", seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a NumPy CNN on class folders.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=Path("leaves_model.zip"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    gui = len(sys.argv) == 1
    if gui:
        with dialogs() as (files, _, simple):
            folder = files.askdirectory(title="Папка исходных изображений", initialdir=PROJECT_ROOT)
            if not folder:
                return
            epochs = simple.askinteger("Обучение", "Число эпох", initialvalue=15, minvalue=1)
            if epochs is None:
                return
            output = files.asksaveasfilename(
                title="Куда сохранить модель", initialdir=PROJECT_ROOT / "models",
                initialfile="leaves_model.zip", defaultextension=".zip",
                filetypes=[("Архив ZIP", "*.zip")],
            )
            if not output:
                return
        args = parser.parse_args([folder, "--epochs", str(epochs), "--output", output])
    else:
        args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error("folder must be an existing directory")
    if args.size < 10 or min(args.epochs, args.batch_size) < 1:
        parser.error("size must be at least 10; epochs and batch size must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("validation fraction must be between zero and one")
    if args.output.suffix.lower() != ".zip":
        parser.error("output must end in .zip")

    rng = np.random.default_rng(args.seed)
    classes, train, validation = split_images(args.folder, args.validation_fraction, rng)
    validation_data = prepare_validation(validation, args.size)
    network = create_network(args.size, len(classes), args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        archive_path = Path(temp) / "model.zip"
        with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
            inputs, targets = prepare_training(classes, train, args.size, rng, archive)
            history = network.fit(inputs, targets, epochs=args.epochs, batch_size=args.batch_size,
                                  validation=validation_data)
            model = network.save_network(Path(temp) / "model.npz", classes=np.asarray(classes),
                                         image_size=np.array(args.size))
            archive.write(model, "model.npz")
        archive_path.replace(args.output)
    print(f"Validation accuracy: {history['val_acc'][-1]:.2%}")
    print(f"Saved: {args.output}")
    if gui:
        with dialogs() as (_, messages, _):
            messages.showinfo("Обучение завершено",
                              f"Точность на проверочной выборке: {history['val_acc'][-1]:.2%}\n{args.output}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        if len(sys.argv) != 1:
            raise
        with dialogs() as (_, messages, _):
            messages.showerror("Ошибка обучения", str(exc))
