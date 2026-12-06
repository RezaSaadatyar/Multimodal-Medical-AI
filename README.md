# Multimodal Medical AI

Presented by Reza Saadatyar (2026).

An educational and reproducible research programme in multimodal medical AI, from mathematical, biomedical and computational foundations to clinical prediction, medical language and vision-language models, evidence-grounded AI, agents and trustworthy evaluation.

**Status:** Approved programme of 12 subprojects and 79 planned notebooks. MMAI01 has an initial scientific implementation comprising six notebooks; full execution and scientific validation are pending. MMAI02 also has an initial scientific implementation comprising six notebooks; full execution and scientific validation are pending. MMAI03 also has an initial scientific implementation comprising six notebooks; full execution and scientific validation are pending. MMAI04 also has an initial scientific implementation comprising seven notebooks; full execution and scientific validation are pending. MMAI05 also has an initial scientific implementation comprising seven notebooks; full execution and scientific validation are pending. MMAI06 also has an initial scientific implementation comprising seven notebooks; full execution and scientific validation are pending. MMAI07 has a revised initial scientific implementation comprising six notebooks; full execution and scientific validation are pending. MMAI08 has an initial scientific implementation comprising six notebooks; full execution, optional pretrained integration and scientific validation are pending. MMAI09 has an initial scientific implementation comprising seven notebooks; full execution, optional biomedical-source and pretrained-model integration, and scientific validation are pending. MMAI10 has an initial implementation comprising six notebooks for bounded offline agent orchestration; full execution, optional real-tool/model integration and scientific validation are pending. MMAI11 has an initial scientific implementation comprising seven notebooks for scoped memory, bounded adaptive agents, scientific planning and compact action policies; full execution, optional pretrained integration and scientific validation are pending. MMAI12 has an initial scientific implementation comprising eight notebooks for statistical evaluation, uncertainty, explanation, causal estimation, finite verification and controlled fault testing; full execution, optional real-data/model integration and scientific validation are pending. No clinical results are claimed.

## Research programme

| ID | Subproject | Planned notebooks | Status |
| --- | --- | ---: | --- |
| MMAI01 | [Multimodal Medical Data Foundations](multimodal_medical_data_foundations/README.md) | 6 | Initial implementation; execution pending |
| MMAI02 | [Biomedical Representation Learning](biomedical_representation_learning/README.md) | 6 | Initial implementation; execution pending |
| MMAI03 | [Cross-modal Learning, Alignment & Fusion](cross_modal_learning_alignment_fusion/README.md) | 6 | Initial implementation; execution pending |
| MMAI04 | [Multimodal Clinical Prediction & Decision Modelling](multimodal_clinical_prediction_decision_modelling/README.md) | 7 | Initial implementation; execution pending |
| MMAI05 | [Longitudinal AI, World Models & Virtual Patients](longitudinal_ai_world_models_virtual_patients/README.md) | 7 | Initial implementation; execution pending |
| MMAI06 | [Spatial Intelligence & Multimodal Omics](spatial_intelligence_multimodal_omics/README.md) | 7 | Initial implementation; execution pending |
| MMAI07 | [Medical Natural Language Processing & Large Language Models](medical_nlp_large_language_models/README.md) | 6 | Revised implementation; execution pending |
| MMAI08 | [Medical Vision-Language Models & Multimodal Generative AI](medical_vision_language_models_multimodal_generative_ai/README.md) | 6 | Initial implementation; execution pending |
| MMAI09 | [Medical RAG, Knowledge Graphs & Evidence-grounded AI](medical_rag_knowledge_graphs_evidence_grounded_ai/README.md) | 7 | Initial implementation; execution pending |
| MMAI10 | [Agentic & Multiagent Medical AI](agentic_multiagent_medical_ai/README.md) | 6 | Initial implementation; execution pending |
| MMAI11 | [Advanced Agent Intelligence, Memory & Adaptation](advanced_agent_intelligence_memory_adaptation/README.md) | 7 | Initial implementation; execution pending |
| MMAI12 | [Trustworthy, Explainable & Causal Medical AI](trustworthy_explainable_causal_medical_ai/README.md) | 8 | Initial implementation; execution pending |
| | **Total** | **79** | |

## Learning roadmap

Initial MMAI01 development is independent of completion of the Medical Image Processing scientific review. Compatible visual methods and artefacts may be reused only through verified interfaces; independent educational tasks have no mandatory MIP dependency.

Begin with MMAI01 (data foundations), MMAI02 (representations) and MMAI03 (alignment and fusion). Clinical prediction (MMAI04), longitudinal modelling (MMAI05) and spatial omics (MMAI06) form distinct research branches. MMAI07 develops language foundations; MMAI08 combines visual and language information; MMAI09 focuses on retrieval, graphs and evidence; MMAI10 and MMAI11 develop bounded agents and adaptation. MMAI12 develops assurance methods that apply across the programme from the beginning.

The numbered sequence is pedagogical, not a mandatory linear execution chain. Each independent task uses its own valid data, targets and evaluation protocol; compatible upstream artefacts are reused only where needed.

## Development and navigation

- [Data access and storage](data/README.md): candidate sources, permissions and local cache organisation.
- [Shared Python utilities](python_modules/core/): Colab setup, non-destructive synchronisation, device inspection, plotting and stage output packaging/restoration.
- [Tests](tests/): reserved for focused infrastructure and scientific tests as implemented.
- Each study has a README, a companion scientific methods and evidence document, and reserved notebook, source, image and output directories.

Google Colab is the primary runtime, including VS Code connected to Colab. Select CPU or GPU according to the actual computational requirements. [Common dependencies](requirements.txt) are shared with MIP; specialised packages and exact compatible versions are selected during study development. Preserve compatible Colab PyTorch/CUDA and torchvision installations; install only missing compatible packages needed by the current stage, without routine upgrades. All new trainable deep learning components use PyTorch. Classical, statistical and data-engineering methods use appropriate native libraries.

## Related research and boundaries

[Medical Image Processing](https://github.com/RezaSaadatyar/Medical-Image-Processing) owns image formation, image-only encoders and processing, reconstruction, geometry and quantitative imaging. This programme owns genuinely paired non-image fusion, clinical outcomes and patient-state modelling, language, evidence and agents. A proposed versioned MIP-to-MMAI exchange covers visual features, geometry, biomarkers, sample keys, timing, provenance, quality and uncertainty. MMAI02 includes an initial consumer-side validator; a verified producer-to-consumer exchange remains pending, and the exchange is not a compulsory dependency for independent educational tasks.

The shared infrastructure is reused from [Eye-Tracking-Neurocognitive-Intelligence](https://github.com/RezaSaadatyar/Eye-Tracking-Neurocognitive-Intelligence/tree/a65444782cf109d041eebadd7a364aa703f34ab2/python_modules/core) and is intended to remain identical to the [Medical Image Processing scaffold](https://github.com/RezaSaadatyar/Medical-Image-Processing/tree/2693cdc46c7741739522c1186767ba1f3d6d5a2f/python_modules/core). No scientific data or results are transferred.

The programme is for education and research, not clinical deployment. The [MIT licence](LICENSE) applies to repository code, not third-party datasets, model weights or restricted artefacts. Verify provider permissions and publication eligibility before acquiring or sharing data. Acquire original datasets in an authorised Colab runtime from verified and permitted sources. Keep lowercase `data/` for data documentation and ignored runtime caches; see the [data guide](data/README.md). Review eligible figures, tables, metrics and derived features for permission, privacy, relevance and actual size before committing; every newly committed or updated file must be at most **50,000,000 bytes** (inclusive). Original datasets, restricted data, credentials, temporary ZIPs and caches remain outside Git. The study output directories are not blanket-ignored.
