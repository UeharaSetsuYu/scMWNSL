"""Train or evaluate paired multi-omics models."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .config import parse_config
from .data import load_data
from .metrics import METRIC_LABELS, format_scores
from .trainer import evaluate, fit_my
from .prototype_training import build_prototype, fit_prototype
from .utils import configure_logging, resolve_device, seed_everything, write_json

from .my_model import build_model_Mymodel


def _aggregate(results: list[dict[str, float]]) -> dict[str, object]:
    aggregate: dict[str, object] = {"runs": results}
    for name in METRIC_LABELS:
        values = np.asarray([result[name] for result in results], dtype=np.float64)
        aggregate[name] = {"mean": float(values.mean()), "std": float(values.std())}
    return aggregate


def main(argv: Sequence[str] | None = None) -> int:
    config = parse_config(argv)
    device = resolve_device(config.device)
    checkpoint = None
    if config.evaluate_checkpoint or config.resume:
        checkpoint = torch.load(config.evaluate_checkpoint or config.resume, map_location="cpu")
        saved = checkpoint.get("config", {})
        for key in ("model_select", "prototype_matching", "prototype_prior", "prototype_slots",
                    "prototype_temperature", "prototype_cycle", "kmeans_n_init"):
            if key in saved:
                setattr(config, key, saved[key])
        if saved.get("model_select") == "PrototypeFusion" and "ATAC" in saved.get("data_type", []):
            if config.dataset != saved["dataset"] or tuple(config.data_type) != ("RNA", "ATAC"):
                raise ValueError("Select the ATAC checkpoint's matching dataset with --config")
            # All runs drawn from a subsample share the original data sampling seed.
            config.sample_seed = saved.get("sample_seed", saved["seed"])
            for key in ("f1", "f2", "filter1", "filter2", "max_samples", "atac_loss", "atac_graph",
                        "atac_mask_rate", "atac_depth_threshold", "atac_min_cells", "atac_weight_cap"):
                if key in saved:
                    setattr(config, key, saved[key])
        config.seed = int(checkpoint.get("run_seed", config.seed))
    prototype = config.model_select == "PrototypeFusion"

    if config.evaluate_checkpoint is not None:
        checkpoint_path = Path(config.evaluate_checkpoint)
        logger = configure_logging(checkpoint_path.parent, verbose=config.verbose, append=True)
        logger.info("Evaluating checkpoint: %s", checkpoint_path)
        logger.info("Configuration: %s", config.config)
        seed_everything(int(config.seed), bool(config.deterministic))
        bundle = load_data(config)
        if prototype:
            model = build_prototype(config, bundle)
        elif config.model_select == "My_model":
            model = build_model_Mymodel(config, bundle.input_dims, bundle.modality_types)
        else:
            raise ValueError(f"Unknown model selection: {config.model_select}")

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        evaluation_seed = int(checkpoint.get("run_seed", config.seed))
        scores, _, _, _ = evaluate(model, bundle, config, device, evaluation_seed)
        result = {
            "checkpoint": str(checkpoint_path),
            "epoch": int(checkpoint.get("epoch", -1)),
            "seed": evaluation_seed,
            **scores,
        }
        result_path = checkpoint_path.with_name(f"{checkpoint_path.stem}_evaluation.json")
        write_json(result_path, result)
        logger.info("Checkpoint epoch %d | %s", result["epoch"], format_scores(scores))
        logger.info("Evaluation saved to %s", result_path)
        return 0

    variant = "prototype"
    if prototype and "ATAC" in config.data_type:
        variant += f"_{config.atac_loss}_{config.atac_graph}"
    if not config.prototype_matching:
        variant += "_no_match"
    if not config.prototype_prior:
        variant += "_no_prior"
    experiment_name = config.experiment_name or (
        f"{config.dataset}_{variant}_seed{config.seed}_epochs{config.epochs}" if prototype else
        f"{config.dataset}_epochs{config.epochs}_bs{config.batch_size}_lr{config.lr}"
    )
    experiment_dir = Path(config.output_dir) / experiment_name
    logger = configure_logging(
        experiment_dir, verbose=config.verbose, append=config.resume is not None
    )
    logger.info("Configuration: %s", config.config)
    logger.info("Dataset type: %s; data: %s", config.dataset_type, config.data_path)
    logger.info("Output directory: %s", experiment_dir)
    write_json(experiment_dir / "config.json", vars(config))

    seed_everything(int(config.seed), bool(config.deterministic))
    bundle = load_data(config)
    results: list[dict[str, float]] = []
    for run_index in range(int(config.runs)):
        run_seed = int(config.seed) + run_index
        seed_everything(run_seed, bool(config.deterministic))
        if prototype:
            model = build_prototype(config, bundle)
        elif config.model_select == "My_model":
            model = build_model_Mymodel(config, bundle.input_dims, bundle.modality_types)
        else:
            raise ValueError(f"Unknown model selection: {config.model_select}")
        run_dir = experiment_dir if int(config.runs) == 1 else experiment_dir / f"run_{run_index + 1:02d}"
        logger.info("Starting run %d/%d with seed %d", run_index + 1, config.runs, run_seed)
        resume_path = Path(config.resume) if config.resume is not None and run_index == 0 else None
        train = fit_prototype if prototype else fit_my
        results.append(train(model, bundle, config, device, run_dir, run_seed, resume_path=resume_path))


    summary = _aggregate(results)
    write_json(experiment_dir / "summary.json", summary)
    summary_text = " | ".join(
        f"{label} {summary[name]['mean']:.4f}±{summary[name]['std']:.4f}"
        for name, label in METRIC_LABELS.items()
    )
    logger.info("Summary | %s", summary_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
