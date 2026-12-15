import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

if __package__:
    from .project_io import choose_source, class_folders, dialogs, images_in, plant_key, safe_output, show_images
    from .train import AUGMENTATIONS, augment
else:
    from project_io import choose_source, class_folders, dialogs, images_in, plant_key, safe_output, show_images
    from train import AUGMENTATIONS, augment


AUGMENTATION_NAMES = {
    "flip": "Отражение", "rotate": "Поворот", "translate": "Сдвиг",
    "crop": "Кадрирование", "brightness": "Яркость", "contrast": "Контраст",
}


def open_image(path: Path) -> Image.Image:
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")
    if min(image.size) < 3:
        raise ValueError(f"Изображение слишком маленькое: {path.name}")
    return image


def single_image(source: Path, output: Path, rng: np.random.Generator, show=True) -> None:
    image = open_image(source)
    output.mkdir(parents=True, exist_ok=True)
    variants = {}
    for kind in AUGMENTATIONS:
        result = augment(image, kind, rng)
        result.save(output / f"{source.stem}_{kind}.png")
        variants[AUGMENTATION_NAMES[kind]] = result
    if show:
        show_images(source.name, image, variants)


def all_variants(source: Path, output: Path, rng: np.random.Generator) -> int:
    safe_output(source, output)
    paths = images_in(source)
    if not paths:
        raise ValueError("Изображения не найдены.")
    for path in paths:
        directory = output / path.relative_to(source).parent / path.name
        single_image(path, directory, rng, show=False)
    return len(paths) * len(AUGMENTATIONS)


def balance(source: Path, output: Path, rng: np.random.Generator) -> int:
    safe_output(source, output)
    classes = class_folders(source)
    if not classes:
        raise ValueError("В выбранной папке не найдены папки классов.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Для сбалансированной копии выбери пустую папку.")
    targets = {}
    for label, paths in classes.items():
        key = plant_key(label)
        targets[key] = max(targets.get(key, 0), len(paths))

    added = 0
    for label, paths in classes.items():
        directory = output / label
        directory.mkdir(parents=True, exist_ok=True)
        for source_path in paths:
            copy_path = output / source_path.relative_to(source)
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, copy_path)
        for i in range(targets[plant_key(label)] - len(paths)):
            path = paths[int(rng.integers(len(paths)))]
            kind = AUGMENTATIONS[i % len(AUGMENTATIONS)]
            variant = augment(open_image(path), kind, rng)
            name = directory / f"{path.stem}_{i+1}_{kind}.png"
            while name.exists():
                name = name.with_name(f"aug_{name.name}")
            variant.save(name)
            added += 1
    return added


def main():
    if len(sys.argv) == 1:
        selected = choose_source("Аугментация")
        if selected:
            source, output = selected
            with dialogs() as (_, messages, _):
                try:
                    rng = np.random.default_rng(42)
                    if source.is_dir():
                        mode = messages.askyesnocancel(
                            "Режим обработки",
                            "Да — сбалансированная копия. Нет — шесть вариантов каждого фото.",
                        )
                        if mode is None:
                            return
                        count = (balance if mode else all_variants)(source, output, rng)
                        messages.showinfo("Готово", f"Создано дополнительных изображений: {count}.")
                    else:
                        single_image(source, output, rng)
                except (ValueError, OSError) as exc:
                    messages.showerror("Аугментация", str(exc))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--variants", action="store_true", help="Save all six variants per file")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.source.is_dir():
        print((all_variants if args.variants else balance)(args.source, args.output, rng))
    else:
        single_image(args.source, args.output, rng, not args.no_show)


if __name__ == "__main__":
    main()
