import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

if __package__:
    from .project_io import choose_source, dialogs, images_in, safe_output, show_images
else:
    from project_io import choose_source, dialogs, images_in, safe_output, show_images


TRANSFORM_NAMES = {
    "gray": "Оттенки серого", "blur": "Размытие", "mask": "Цветовая маска",
    "segmented": "Лист по маске", "edges": "Границы", "contour": "Контур маски",
}


def transformations(image: Image.Image) -> dict[str, Image.Image]:
    gray = ImageOps.grayscale(image)
    blur = image.filter(ImageFilter.GaussianBlur(radius=2))
    _, saturation, value = image.convert("HSV").split()
    mask_pixels = (np.asarray(saturation) > 40) & (np.asarray(value) > 32)
    mask = Image.fromarray(mask_pixels.astype(np.uint8) * 255).filter(ImageFilter.MedianFilter(3))
    segmented = Image.composite(image, Image.new("RGB", image.size), mask)
    edges = ImageOps.autocontrast(gray.filter(ImageFilter.GaussianBlur(1)).filter(ImageFilter.FIND_EDGES))
    contour = ImageChops.subtract(mask, mask.filter(ImageFilter.MinFilter(3)))
    return {"gray": gray, "blur": blur, "mask": mask, "segmented": segmented,
            "edges": edges, "contour": contour}


def process(source: Path, output: Path, show: bool = True) -> int:
    safe_output(source, output)
    paths = images_in(source) if source.is_dir() else [source]
    if not paths:
        raise ValueError("Изображения не найдены.")
    for path in paths:
        with Image.open(path) as raw:
            image = ImageOps.exif_transpose(raw).convert("RGB")
        variants = transformations(image)
        directory = output / path.relative_to(source).parent if source.is_dir() else output
        directory.mkdir(parents=True, exist_ok=True)
        for key, variant in variants.items():
            variant.save(directory / f"{path.stem}_{path.suffix[1:].lower()}_{key}.png")
        if show and source.is_file():
            show_images(path.name, image, {TRANSFORM_NAMES[key]: x for key, x in variants.items()})
    return len(paths)


def main():
    if len(sys.argv) == 1:
        selected = choose_source("Преобразования изображений")
        if selected:
            with dialogs() as (_, messages, _):
                try:
                    count = process(*selected)
                    messages.showinfo("Готово", f"Обработано изображений: {count}.")
                except (ValueError, OSError) as exc:
                    messages.showerror("Преобразования", str(exc))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    print(process(args.source, args.output, not args.no_show))


if __name__ == "__main__":
    main()
