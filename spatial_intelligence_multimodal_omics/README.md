# Spatial Intelligence & Multimodal Omics

MMAI06 | Presented by Reza Saadatyar (2026).

**Status:** Planned; the study scaffold and initial documentation are present. No scientific implementation or experiment has been executed.

[Research Methods and Evidence](RESEARCH_METHODS_AND_EVIDENCE.md) · [Programme overview](../README.md)

## 1. Dataset and Experimental Protocol

Candidate data: HEST-1k/Visium, suitable TCGA/GDC, single-cell/paired assay data in V8; validate donor and spatial pairing.

Planned evaluation: Donor-held-out gene prediction, correlation/RMSE, spatial accuracy, cell type, pathway stability and calibration. Source releases, access, eligibility, analytical units and split design will be confirmed before the relevant experiments.

## 2. Experimental Programme

The approved learning sequence comprises 7 planned notebooks. These are planned filenames, not existing notebook links.

| ID | Scientific title | Planned filename (under `code/notebooks/`) |
| --- | --- | --- |
| MMAI06.01 | Molecular Biology, Genomics and Multi-omics Foundations | `01_molecular_biology_genomics_multiomics.ipynb` |
| MMAI06.02 | Single-cell and Transcriptomic Data Processing | `02_single_cell_transcriptomic_processing.ipynb` |
| MMAI06.03 | Molecular Embeddings and Biological Foundation Models | `03_molecular_embeddings_foundation_models.ipynb` |
| MMAI06.04 | Spatial Transcriptomics and Image–Omics Alignment | `04_spatial_transcriptomics_image_omics_alignment.ipynb` |
| MMAI06.05 | Cellular Graphs, Tissue Ecosystems and Multimodal Omics Fusion | `05_cellular_graphs_tissue_ecosystems_omics_fusion.ipynb` |
| MMAI06.06 | Virtual Omics and Cross-modal Molecular Prediction | `06_virtual_omics_cross_modal_prediction.ipynb` |
| MMAI06.07 | Donor-level Evaluation, Molecular Reliability and Biological Interpretation | `07_donor_level_molecular_reliability_interpretation.ipynb` |

## 3. Main Results

No results have been generated. No performance or clinical claims are supported by the scaffold.

## 4. Running and Reviewing the Study

Begin with the [companion scientific document](RESEARCH_METHODS_AND_EVIDENCE.md) and [data guidance](../data/README.md). Learning prerequisites: MMAI01–03; MIP10 image/region export.

Development will use Google Colab or VS Code connected to Colab, the shared setup and PyTorch for trainable deep learning. The sequence is a learning roadmap; only compatible required artefacts become computational dependencies. There are no runnable notebooks yet.

## 5. Files and Saved Outputs

| Location | Purpose and current availability |
| --- | --- |
| [code/notebooks/](code/notebooks/) | Reserved for planned notebooks |
| [code/src/](code/src/) | Reserved for reusable study code |
| [images/](images/) | Reserved for explanatory figures |
| [output/](output/) | Reserved for current stage outputs |
| [RESEARCH_METHODS_AND_EVIDENCE.md](RESEARCH_METHODS_AND_EVIDENCE.md) | Planned scientific scope and future evidence |

No scientific outputs or datasets are distributed.

## 6. Interpretation and Scope

Donor-level split, batch shift, measured-versus-predicted provenance and conditional uncertainty. The study is intended for education and research; feasibility and claims depend on actual data, methods and evaluation.
