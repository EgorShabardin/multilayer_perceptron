from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
IMAGE_TYPES = [("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
               ("Все файлы", "*.*")]


def images_in(folder: Path, recursive: bool = True) -> list[Path]:
    paths = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(path for path in paths if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def class_folders(folder: Path) -> dict[str, list[Path]]:
    classes = {}
    for child in sorted(folder.iterdir()):
        if not child.is_dir():
            continue
        direct = images_in(child, recursive=False)
        if direct:
            classes[child.name] = images_in(child)
            continue
        for group in sorted(child.iterdir()):
            if group.is_dir():
                paths = images_in(group)
                if paths:
                    classes[f"{child.name}/{group.name}"] = paths
    return classes


def plant_key(label: str) -> str:
    if "/" in label:
        return label.split("/", 1)[0]
    if "_" in label:
        return label.split("_", 1)[0]
    if " " in label:
        return label.split(" ", 1)[0]
    return "Все классы"


def safe_output(source: Path, output: Path) -> None:
    if source.is_dir() and output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Папка результатов должна быть вне папки исходных изображений.")


@contextmanager
def dialogs():
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog

    root = tk.Tk()
    root.withdraw()
    try:
        yield filedialog, messagebox, simpledialog
    finally:
        root.destroy()


def choose_source(title: str) -> tuple[Path, Path] | None:
    with dialogs() as (files, messages, _):
        mode = messages.askyesnocancel(title, "Обработать папку? Да — папка, Нет — одно фото.")
        if mode is None:
            return None
        if mode:
            source = files.askdirectory(title="Папка с изображениями", initialdir=PROJECT_ROOT)
        else:
            source = files.askopenfilename(title="Выбери фото", initialdir=PROJECT_ROOT,
                                           filetypes=IMAGE_TYPES)
        if not source:
            return None
        output = files.askdirectory(title="Отдельная папка для результатов",
                                    initialdir=Path(source).parent)
        if not output:
            return None
        return Path(source), Path(output)


def show_images(title: str, original, variants) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, (name, image) in zip(axes.flat, [("Исходное фото", original), *variants.items()]):
        axis.imshow(image, cmap="gray")
        axis.set_title(name)
    figure.suptitle(title)
    plt.show()
    plt.close(figure)
