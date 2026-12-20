# Cross-View Prototype Matching with Modality-Specific Self-Supervision for Single-Cell Multi-Omics Clustering

The default Spector path uses PrototypeFusion (paired RNA, ADT). The previous My_model path is available for comparison. Run commands from this directory with the scmaf312 environment activated.

## Reproduce

~~~powershell
conda activate scmaf312
python -B train.py --config config/multiomics/spector.yaml --runs 5 --experiment-name prototype_reproduction
python -B prototype_report.py outputs/prototype_reproduction
python -B train.py --evaluate-checkpoint outputs/prototype_reproduction/run_01/last.pt
python -B train.py --no-prototype-matching --seed 42 --experiment-name control_local
python -B train.py --no-prototype-prior --seed 42 --experiment-name control_no_prior
python -B train.py --model_select My_model --experiment-name legacy_spector
~~~

Use a distinct experiment name for each run. For a continuation, pass --resume with a last.pt, the original config, a higher --epochs and --runs 1. Native training checkpoints contain model and EMA parameters, matching buffers, optimizer, scheduler, RNG states and history. The independent Experiment/train_four.py snapshots have another format.

## Paired RNA and ATAC

Run these commands in the project root with scmaf312. The examples use 400 epochs and seed 42 across all three datasets. The standalone YAML defaults for PBMC and Ma2020B retain their original seed and epoch choices.

~~~powershell
python -B train.py -c config/multiomics/pbmc3k.yaml --epochs 400 --seed 42
python -B train.py -c config/multiomics/ma2020_1.yaml --epochs 400 --seed 42
python -B train.py -c config/multiomics/ma2020_4.yaml --epochs 400 --seed 42
python -B Experiment/atac_validation.py --train --root outputs/atac_reproduction
python -B -m unittest discover -s tests -v
~~~

The three configs point to PBMC.h5, Ma2020A.h5 and Ma2020B.h5, respectively. Verify the source sample identifiers before attributing the A/B files to published cohorts. HDF5 inputs must contain row-paired RNA counts (X1), peak counts (X2), and a label vector (Y). The class count sets the embedding width and the number of clusters. For checkpoint evaluation and resume, pass the same dataset configuration. Keep the original input file and cell order.

The ATAC loader scans peak counts in row blocks. It excludes peaks detected in fewer than 10 cells or all cells and takes up to 2,000 peaks by binary variance, breaking ties by column order. The second pass retains only the selected columns. After paired QC, the encoder consumes row-L2-normalized TF-IDF of binary accessibility. The peak decoder predicts logits. Weighted BCE uses a 20% mask with token -1, a positive weight of sqrt(negatives / positives) clipped to [1,20], and normalization by the sum of masked weights. RNA uses the original 15% masked MSE. Their average enters the existing curriculum. The graph uses 60 RNA PCs and up to 30 uncentered TF-IDF SVD components. It skips component 1 when absolute correlation with full peak count depth exceeds 0.5. Graph construction still allocates dense cell-by-cell matrices.

For controlled comparisons, --atac-loss mse uses the same binary targets and mask with squared error on linear outputs. --atac-graph pca uses the original log/centering PCA path on selected binary peaks. Output files include recon_rna and recon_atac histories and atac_profiles.json. When peak names are absent, identifiers are zero-based source column indices. Legacy checkpoint buffer names rna_to_adt and adt_to_rna refer to the two directions of transport, including in ATAC runs.

Run python -B Experiment/atac_validation.py to verify outputs/atac_validation, export the 81 evaluation records and nine fixed endpoints, and plot the trajectories from epoch 50. The single-seed comparison does not estimate variation across training seeds.

## Spector model

- Independent LayerNorm/GELU encoders map 2,000 selected RNA and 49 ADT features to 64 dimensions each. The input rows must index the same cells in the same order. Two learned banks have 48 slots each; slots can represent multiple states per type. There is no assumption that slot numbers match between views.
- Each cell has two cosine-softmax membership vectors (temperature 0.12). With local memberships R and P, build M = RᵀP across paired rows. Row-normalize M and Mᵀ independently to obtain transitions T and U. A cycle penalty minimizes the mean negative log of the diagonal of TU and UT. We do not force equal cluster counts per slot or apply a hard permutation.
- The fusion inputs are the local codes plus normalized dictionary reconstructions from (R + PU)/2 and (P + RT)/2. Concatenate the two residual blocks and project 128 → 128 → 16. There is no Transformer or attention gate. Each decoder uses the shared code plus eight private coordinates from its own view. The no-matching control keeps local dictionaries but removes transport and the cycle term.
- Training uses the entire Spector dataset, four Adam/AMSGrad steps per epoch, gradient norm limit 10, EMA 0.99 and a cosine learning rate from 0.001 to 0.000001 over 175 epochs. The last learning rate is held thereafter. Every step computes masked reconstruction (RNA 15%, ADT 5%). The two-corruption regularizer adds MSE invariance, unit standard-deviation floor and off-diagonal covariance penalty (0.04).
- A single training-only neighborhood prior uses PyTorch low-rank PCA (RNA 60, centered log ADT 30), 20 neighbors, local scales and symmetric degree normalization with 0.7/0.3 mixing. It is not the final fusion or a source of cluster labels. It uses quadratic memory, so this full-batch configuration targets Spector. The no-prior option skips graph construction and uses the self-supervised objective at full weight from the start.
- With cosine progress p from 0 at epoch 45 to 1 at 140, the objective is (1−0.88p) × whitened graph energy + (0.05+0.65p) × reconstruction + 0.7p × augmentation regularization + 0.008 × min(1, epoch/60) × cycle. The nonzero floor differs from Experiment D. Reconstruction and both regularizers act on neural outputs. KMeans is used for evaluation only.
- At evaluation, the EMA model calibrates the two maps using the clean training pairs and saves them in the checkpoint. Inference uses those fixed maps and row-normalized 16-D embeddings. best.pt maximizes the average ARI between clean and three perturbed partitions; last.pt is the fixed endpoint. Stability mixes noise and KMeans random initialization. True labels determine K and external scores only. The evaluation is transductive, not an independent test of unseen donors.

## Outputs and interpretation

Each run includes history.json, metrics.json, training_curves.pdf, representations.npz and prototype_evidence.npz. The latter stores the maps, local/consensus probabilities, feature names, detection fractions and standardized means. The rna_profiles.json and adt_profiles.json files use consensus memberships. The report independently computes local-only expression profiles before transport in prototype_pairs.csv; a mutual pair is a reciprocal maximum, not a validated cell type. Cell-level rows in cell_prototypes.csv are zero-based indices after preprocessing. cross_change is the L2 change in the normalized code when transport is turned off at inference.

The report emits all_points.csv, by_epoch.csv, stability.csv (epoch 100 onward), replay.csv, kmeans_trials.csv, kmeans_by_seed.csv and comparison.json. It recomputes 20 random states on each fixed endpoint embedding for both one and twenty internal KMeans initializations. ASW and graph cLISI do not depend on KMeans and are reused from the same embedding. Reported spreads across training seeds use population standard deviations. The original paper comparison applies only to Spector, known K, NMI/ARI/ACC. Consult the original multi-omics inputs and the saved config to reproduce preprocessing.

## Source map

- scMWA/prototype.py: encoders, dictionaries, bidirectional matching, auxiliary objectives.
- scMWA/prototype_training.py: full-batch training, selection, evidence export.
- scMWA/metrics.py: six evaluation scores shared with the original training path.
- scMWA/cli.py and config/multiomics/spector.yaml: training and checkpoint dispatch.
- scMWA/my_model.py and scMWA/trainer.py: historical model and baseline trainer.
- prototype_report.py: repeated clustering, trajectory and expression summaries.

The paired prototype walk adapts the cycle-matching idea from Prototype_FIMVC. The shared code plus private reconstruction channels follow the complementary-representation principle in Paper_4. Neither reference repository is imported at runtime.

