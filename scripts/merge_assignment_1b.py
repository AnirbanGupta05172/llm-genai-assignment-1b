from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
import nbformat


def merge_notebooks(inputs: list[Path], out_ipynb: Path) -> None:
    merged = nbformat.v4.new_notebook()
    merged.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    for path in inputs:
        nb = nbformat.read(path, as_version=4)
        merged.cells.append(nbformat.v4.new_markdown_cell(f"---\n# Section from `{path.name}`"))
        merged.cells.extend(nb.cells)
    out_ipynb.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(merged, out_ipynb)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-ipynb", type=Path, default=Path("notebooks/Assignment_1B_Final.ipynb"))
    parser.add_argument("--out-html", type=Path, default=Path("notebooks/Assignment_1B_Final.html"))
    args = parser.parse_args()

    parts = [
        Path("notebooks/01_part_A_and_B1.ipynb"),
        Path("notebooks/02_part_B2_and_B3.ipynb"),
        Path("notebooks/03_part_C.ipynb"),
    ]
    merge_notebooks(parts, args.out_ipynb)
    subprocess.run(
        ["jupyter", "nbconvert", "--to", "html", str(args.out_ipynb), "--output", str(args.out_html.name), "--output-dir", str(args.out_html.parent)],
        check=True,
    )
    print(f"Merged -> {args.out_ipynb} and exported -> {args.out_html}")


if __name__ == "__main__":
    main()
