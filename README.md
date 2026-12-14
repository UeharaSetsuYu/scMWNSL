# Multi-View Clustering of Single-Cell Multi-Omics via Modality-Weighted Neural Spectral Learning

The original model definition and training routine are preserved. The package includes data loading, configuration, loss functions, clustering evaluation, logging, and checkpoint support.

| Path | Description |
| --- | --- |
| `scmaf/my_model.py` | Custom model architecture. |
| `scmaf/trainer.py` | Original `fit_my()` routine and shared training and evaluation utilities. |
| `train.py`, `scmaf/cli.py` | Command-line entry points for single and multiple runs. |
| `config/multiomics/` | Multi-omics configuration files. |
| `data/spector.h5` | Spector dataset included for use with the provided configuration. |

## Running Spector

Activate the `scmaf312` environment and run the following command from the project directory:

```powershell
python train.py --config config/multiomics/spector.yaml --model_select My_model --device auto
```

For Spector, the default training method uses a modality-weighted neural spectral objective without distillation. Results are saved to `outputs/` by default. For other datasets, provide the input files referenced by the selected configuration or set the input path with `--data-path`.

