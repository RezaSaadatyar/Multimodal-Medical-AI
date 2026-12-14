# Spatial Intelligence & Multimodal Omics

MMAI06 | Presented by Reza Saadatyar (2026).

An educational research programme on molecular measurement, sparse transcriptomics, gene/value representation learning, spatial image–omics, tissue graphs and conditional estimation of an unobserved assay. The independent tasks preserve donor and specimen boundaries, distinguish simulated from measured data and keep estimated molecular features separate from laboratory evidence.

![Conceptual MMAI06 scientific workflow](images/study_overview.svg)

*Figure 1. Conceptual learning programme, not experimental results. Molecular, spatial and conditional prediction tasks use distinct compatible cohorts and protocols.*

**Status:** The seven notebooks, supporting code and teaching diagrams have been revised. Full notebook execution, main model training, optional measured-data acquisition and scientific evaluation remain pending. See [Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) and the [programme overview](../README.md).

## 1. Dataset and Experimental Protocol

The default teaching pathway creates separately generated references: a multi-donor non-spatial RNA count matrix; paired simulated image descriptors, RNA/protein and calibrated spatial coordinates; independent simulated blood–tissue and IR–MSI pairs. These are not real patient records, biological assays or images. The spatial endpoint is a generated tissue organisation class, not diagnosis. Source namespaces and composite donor/specimen/section/observation identities prevent invalid cross-cohort joins.

Optional measured routes are separate: a bounded RNA slice from a dated [CZ CELLxGENE Census](https://chanzuckerberg.github.io/cellxgene-census/notebooks/api_demo/census_query_extract.html) release for one dataset and assay, and [10x Visium Human Breast Cancer (Block A Section 1)](https://www.10xgenomics.com/datasets/human-breast-cancer-block-a-section-1-1-standard-1-0-0) (CC BY 4.0) for actual paired H&E/spot inspection. The Visium section has no demonstrated independent donor population. Neither optional route has been acquired or tested. Verify the exact data release, terms, consent and cloud processing permissions before enabling; keep measured data outside the default stage archives and Git. GSE96583, HEST, GTEx, HuBMAP, TCGA/GDC and METASPACE remain candidate sources, not automatically paired data.

Train, Validation, Calibration and Test are donor-disjoint in the simulated modelling tasks. Learn preprocessing on Train, use Validation for epoch/model configuration and abstention decisions, use Calibration for donor-level intervals and Test for frozen comparison. Real-data claims require the actual eligible donor IDs, assay, reference and compatible source-specific protocol.

## 2. Experimental Programme

| ID | Notebook | Scientific role and dependency |
|---|---|---|
| MMAI06.01 | [Molecular Biology, Genomics and Multi-omics Foundations](code/notebooks/01_molecular_biology_genomics_multiomics.ipynb) | Assay hierarchy, count mathematics, QC, identity and provenance; independent. |
| MMAI06.02 | [Single-cell and Transcriptomic Data Processing](code/notebooks/02_single_cell_transcriptomic_processing.ipynb) | AnnData, Scanpy, sparse counts, HVG, PCA/UMAP, clustering and pseudobulk; reads stage 01 schema. |
| MMAI06.03 | [Molecular Embeddings and Biological Foundation Models](code/notebooks/03_molecular_embeddings_foundation_models.ipynb) | Small PyTorch gene/value transformer, masked and contrastive learning, PCA, frozen/adapted probes; reads stage 02 H5AD and split. No pretrained checkpoint is loaded. |
| MMAI06.04 | [Spatial Transcriptomics and Image–Omics Alignment](code/notebooks/04_spatial_transcriptomics_image_omics_alignment.ipynb) | Independent spatial reference, affine geometry, CCA, Ridge and contrastive retrieval; optional measured single-section inspection and MIP10 inventory adapter. |
| MMAI06.05 | [Cellular Graphs, Tissue Ecosystems and Multimodal Omics Fusion](code/notebooks/05_cellular_graphs_tissue_ecosystems_omics_fusion.ipynb) | Physical graphs, GCN, GAT, positional tissue tokens, MIL, gated/attention fusion and negative controls; reads stage 04. |
| MMAI06.06 | [Virtual Omics and Cross-modal Molecular Prediction](code/notebooks/06_virtual_omics_cross_modal_prediction.ipynb) | Mean, Ridge, composition proxy, MLP and conditional Gaussian/spatial decoder; reads stage 04 for image-to-expression; independent blood/tissue and IR/MSI tasks. |
| MMAI06.07 | [Donor-level Evaluation, Molecular Reliability and Biological Interpretation](code/notebooks/07_donor_level_molecular_reliability_interpretation.ipynb) | Task-specific donor/gene metrics, paired bootstrap, spatial null, molecular module stability, uncertainty and qualified feature export; reads stages 03–06. |

## 3. Main Results

No full notebook has been run and no experimental performance values are distributed. Small numerical and synthetic module checks assess particular behaviours only: donor splitting, count normalisation, gene/array keys, affine mapping, graph isolation, model gradients and limited smoke configurations, conditional prediction boundary, calibration and provenance. Sparse H5AD, Scanpy/UMAP and Parquet runtime checks depend on packages absent from the local development environment and remain pending. See the [focused tests](../tests/test_mmai06_spatial_omics.py). No claim of biological validation, independent reproduction, external performance or clinical utility is made.

## 4. Running and Reviewing the Study

1. Open [Notebook 01 in Google Colab](https://colab.research.google.com/github/RezaSaadatyar/Multimodal-Medical-AI/blob/main/spatial_intelligence_multimodal_omics/code/notebooks/01_molecular_biology_genomics_multiomics.ipynb), or use VS Code attached to a Colab runtime. Run 01–07 in order for the default teaching path. Stage 04 is independent of 01–03, stages 05 and 06 both depend on 04, and stage 07 reads 03–06. Independent model cells keep each experiment’s donor partitions and output contracts intact.
2. Each notebook uses the existing repository checkout and Shared Core setup. Use [common dependencies](../requirements.txt) plus [study-specific requirements](requirements-omics.txt). Notebook setup installs only missing stage packages; an incompatible already imported package may require an isolated fresh runtime or restart. Do not routinely upgrade NumPy, PyTorch, torchvision or CUDA. Record the actual revision and installed package versions for a final run. `setup_colab` retains non-destructive updates; for a fixed final experiment, use its supported `sync_mode="off", module_refresh="off"` after selecting the intended revision.
3. Default teaching workloads use small CPU-compatible models (stage 03 also supports CUDA). Measured data branches are explicitly disabled by default. Enable them only after confirming access, licence, data-release metadata and permitted environment. Full Colab execution has not been verified.
4. For independent sessions, save the stage ZIP using the unchanged shared output helper. Upload the relevant previous archive(s) to `/content` before running the consumer. The expected pattern is `spatial_intelligence_multimodal_omics_Notebook_XX_Outputs.zip`. The restore helper will not mix incomplete current files with uploaded archives. If an incomplete stage exists, inspect its files or rerun the producer; do not combine incompatible results. The default stage archives contain controlled teaching data only. Large or restricted measured data and model artefacts remain in permitted runtime/durable caches outside the shared ZIP path.

For focused offline tests, run from the repository root:

```bash
python -m pytest -q tests/test_mmai06_spatial_omics.py
```

This does not execute notebooks or download data.

## 5. Files and Saved Outputs

[Notebooks](code/notebooks/) · [Scientific modules](code/src/) · [Editable SVGs](images/) · [Current outputs](output/) · [Focused tests](../tests/test_mmai06_spatial_omics.py)

| Stage | Named current outputs (generated by execution, not distributed) |
|---|---|
| 01 | `01_assay_schema.json`, `01_molecular_qc.csv` |
| 02 | `02_expression.h5ad`, `02_donor_manifest.parquet`, `02_donor_split.parquet` |
| 03 | `03_molecular_embeddings.npz`, `03_molecular_keys.parquet`, `03_molecular_metrics.csv`, `03_encoder_config.json` |
| 04 | `04_aligned_spots.parquet`, `04_spatial_split.parquet`, `04_alignment_metrics.csv` |
| 05 | `05_tissue_graph.pt`, `05_graph_predictions.parquet`, `05_graph_ablation.csv` |
| 06 | `06_estimated_molecular_maps.parquet`, `06_molecular_prediction_metrics.csv`, `06_estimation_provenance.json` |
| 07 | `07_omics_benchmark.csv`, `07_donor_metrics.csv`, `07_molecular_feature_export.parquet`, `07_export_schema.json` |

Additional stage-prefixed plots and useful tables are created only by execution. Each stage owns its current files; reruns replace them. Downstream notebooks use explicit compatible files. No historical fallback, hidden retraining or fixed-count gate is used. Only trusted local tensor bundles are loaded with `weights_only=True`. NPZ is loaded without pickle. The [data guide](../data/README.md) governs storage and publication. Do not commit raw data, restricted expression, identifiable information, weights or temporary archives. The project ceiling is 50,000,000 bytes per committed file; permission and privacy are separate from size.

## 6. Interpretation and Scope

An expression count, normalised representation, learned embedding, spatial spot and conditional estimate are distinct. A spot may contain many cells. A graph edge is proximity or similarity, not a proven molecular interaction. Associations, model perturbations and fixed synthetic gene modules are not biological mechanism evidence. Default synthetic estimates cannot substitute for measured RNA/protein or clinical assays. The current MIP10 export is an independent synthetic image-side representation; the optional inventory adapter verifies keys and schema but never fabricates a paired specimen. Imaging-only processing belongs to MIP; evidence graphs and language agents remain the responsibility of later MMAI studies. Full pretrained biological model integration, genuine multi-donor image–omics, measured blood–tissue/spectral pairs and real external validation require verified source-specific data and appropriate licences.
