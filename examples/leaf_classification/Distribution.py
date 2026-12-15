import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

if __package__:
    from .project_io import PROJECT_ROOT, class_folders, dialogs, plant_key, safe_output
else:
    from project_io import PROJECT_ROOT, class_folders, dialogs, plant_key, safe_output


def plot_distribution(source: Path, output: Path, show: bool = True) -> list[Path]:
    safe_output(source, output)
    classes = class_folders(source)
    if not classes:
        raise ValueError("В выбранной папке не найдены папки классов с изображениями.")
    plants = {}
    for label, paths in classes.items():
        plants.setdefault(plant_key(label), {})[label] = len(paths)

    output.mkdir(parents=True, exist_ok=True)
    saved = []
    for index, (plant, counts) in enumerate(plants.items(), start=1):
        labels = [label.rsplit("/", 1)[-1] for label in counts]
        sizes = list(counts.values())
        height = max(4.5, 0.4 * len(labels) + 1.5)
        figure, (pie, bars) = plt.subplots(1, 2, figsize=(12, height), layout="constrained")
        wedges, _, _ = pie.pie(sizes, autopct="%1.0f%%", startangle=90)
        pie.set_title("Доли классов")
        bars.barh(labels, sizes, color=[wedge.get_facecolor() for wedge in wedges])
        bars.invert_yaxis()
        bars.set_xlabel("Количество изображений")
        bars.set_title("Число изображений")
        figure.suptitle(f"{source.name}: {plant} • всего {sum(sizes)}")
        path = output / f"distribution_{index:02}.png"
        figure.savefig(path, dpi=160)
        saved.append(path)
        if not show:
            plt.close(figure)
    if show:
        plt.show()
        plt.close("all")
    return saved


def main():
    if len(sys.argv) == 1:
        with dialogs() as (files, messages, _):
            source = files.askdirectory(title="Папка с классами листьев", initialdir=PROJECT_ROOT)
            if not source:
                return
            output = files.askdirectory(title="Куда сохранить диаграммы",
                                        initialdir=Path(source).parent)
            if output:
                try:
                    plot_distribution(Path(source), Path(output))
                except (ValueError, OSError) as exc:
                    messages.showerror("Диаграммы", str(exc))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    plot_distribution(args.source, args.output, not args.no_show)


if __name__ == "__main__":
    main()
