# EnvBridge

Move a saved Python notebook between Google Colab, Kaggle, Jupyter and VS Code. EnvBridge writes a separate notebook and a cell-by-cell report. Conversion runs locally without executing cells or installing their dependencies.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Unique50101/envbridge/blob/main/examples/EnvBridge.ipynb) [![Kaggle demo](https://img.shields.io/badge/Kaggle-Import_demo-1684aa)](https://github.com/Unique50101/envbridge/blob/main/README.md#kaggle) [![View notebook](https://img.shields.io/badge/Jupyter-View_demo-e76f00)](https://github.com/Unique50101/envbridge/blob/main/examples/EnvBridge.ipynb) [![Open in VS Code](https://img.shields.io/badge/VS_Code-Open_demo-007ACC)](https://vscode.dev/github/Unique50101/envbridge/blob/main/examples/EnvBridge.ipynb) [![PyPI](https://img.shields.io/pypi/v/envbridge)](https://pypi.org/project/envbridge/)

## Quick start

```sh
python -m pip install envbridge
envbridge training.ipynb --to kaggle --gpu auto
```

This creates `training.kaggle.ipynb`. Python 3.10+ is required. Existing output files are protected. Markdown is retained, and code outputs and execution counts are cleared so a new run starts clean.

| Target | Default dataset root | Default working root |
| --- | --- | --- |
| Colab | /content/data | /content |
| Kaggle | /kaggle/input | /kaggle/working |
| Jupyter | ./data | . |
| VS Code | ./data | . |

## What changes

| Source | Example Kaggle result |
| --- | --- |
| `pd.read_csv('/content/drive/MyDrive/flowers/train.csv')` | `pd.read_csv('/kaggle/input/flowers/train.csv')` |
| `!pip install pandas` | `%pip install pandas` in the active kernel |
| Standalone Colab Drive import and mount cell | A note indicating where to supply data |
| `torch.device('cuda')` with `--gpu auto` | A CUDA availability check with a CPU fallback |

Attach or copy the dataset yourself. Kaggle dataset slugs can differ from Drive folder names. Use `--data-root` and `--work-root` to override the defaults. A dataset path rewrite does not transfer files. Other Colab APIs and shell commands stay in the notebook with review notes. Computed paths, custom imports, arbitrary GPU code and dependency version solving need manual review. Enable accelerator and internet access in the host's own settings when the workload requires them.

## Python API

```python
from envbridge import convert

report = convert("training.ipynb", "jupyter", data_root="./datasets", gpu="auto")
for item in report["cells"]:
    print(item["cell"], item["notes"])
```

Use `--json` for structured CLI output. Use `--output filename.ipynb` to choose the destination. To generate four sample outputs in a checkout, run `envbridge examples/source.ipynb --to TARGET` once for each target in the table, using lowercase.

## Kaggle

Download [EnvBridge.ipynb](https://raw.githubusercontent.com/Unique50101/envbridge/main/examples/EnvBridge.ipynb), create a notebook in Kaggle, and import the downloaded file. Enable internet for the installation cell. The sample creates its own input notebook and prints the resulting Kaggle code.

## Development

Run `python -m unittest discover -s tests -v`. The project uses the MIT license.
