# Data access and storage

No datasets are distributed with this scaffold. Candidate sources are research options, not verified individual access or selected releases.

| Source family | Candidate provider |
| --- | --- |
| Clinical EHR, ED, CXR, ECG and PTB-XL | [PhysioNet](https://physionet.org/) |
| Medical image teaching data | [MedMNIST](https://medmnist.com/) |
| Spatial transcriptomics and omics | [HEST](https://huggingface.co/datasets/MahmoodLab/hest), [GDC](https://portal.gdc.cancer.gov/) |
| Longitudinal imaging | [OASIS](https://www.oasis-brains.org/), [ADNI](https://adni.loni.usc.edu/), [OAI](https://nda.nih.gov/oai/) |
| Biomedical literature and terminology | [PubMed](https://pubmed.ncbi.nlm.nih.gov/), [PMC](https://pmc.ncbi.nlm.nih.gov/), [UMLS](https://www.nlm.nih.gov/research/umls/) |

Consult the relevant study's documentation for its particular candidate data and target. Confirm the official source, release, licence, individual credentials, consent, cloud-processing and storage permissions before acquisition. In particular, review [PhysioNet access guidance](https://physionet.org/about/faqs/) and [responsible use of MIMIC data with online services](https://www.physionet.org/news/post/llm-responsible-use/). Access to restricted data does not itself authorise processing in hosted Colab or transfer to external models, APIs or storage. Use an authorised secure environment if required; keep Colab teaching examples limited to permitted sources or explicitly labelled synthetic data.

## Runtime layout

Create directories only when needed in an authorised runtime:

- `data/raw/<source>/<release>/`: original source files, read-only by convention.
- `data/processed/<source>/<release>/<task_id>/`: task-specific preparation, model and reconstruction caches; reuse compatible source data rather than copying it to studies.
- `data/processed/mip_interfaces/<dataset>/<release>/v1/<task_id>/`: proposed permitted exchange location, not an implemented interface.

Record source namespace, release, keys, units, timing, split and transformations. Verify actual patient, encounter, specimen or spatial correspondence before pairing; never create fictitious patient matches across datasets. Keep natural missingness distinct from simulated dropout. Preserve prediction-time eligibility and independent evaluation units. Use train-only fitting for learned preprocessing.

## Publication and persistence

Raw and processed data, checkpoints, credentials and study outputs are excluded by default. Never publish restricted or identifiable records, even when small or de-identified. Add narrowly scoped ignore exceptions only for explicitly reviewed eligible aggregate outputs; review actual content, licence and size (ordinary Git output ceiling: 50,000,000 bytes per file). Do not force-add ignored data. Inspect notebooks for sensitive content before publishing.

Use flat stage-prefixed output names for compatible ZIP packaging/restoration; multi-file or large artefacts belong in permitted caches. Only transfer ZIPs or caches to approved destinations. Ignored files in ephemeral Colab are not backed up; arrange permitted durable storage or documented reconstruction. No dataset has been downloaded or access tested during scaffolding.
