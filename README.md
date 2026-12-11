# AI4TB-Mobile: Cough-Based Tuberculosis Screening on the CODA TB DREAM Dataset

Code for the manuscript **"Cough-Based Tuberculosis Screening on the Full CODA TB DREAM Dataset: Participant-Level Evaluation of Deep-Learning Configurations, Multiple-Instance Learning and Cough–Clinical Fusion"** (Kanimozhiselvi et al., 2026, under review).

The work is part of **AI4TB-Mobile**, an ICMR-funded project at Kongu Engineering College, Perundurai, Erode, India, that is building an explainable multimodal AI mobile platform for early tuberculosis (TB) screening.

## What the code does

| Analysis in the paper | Notebook | What it does |
|---|---|---|
| A – Solicited coughs | `TB_Cough_HPC.ipynb` (`RUN_NAME = "solicited"`) | Six CNN / CNN-BiLSTM-Attention / ResNet models and an ensemble on log-Mel spectrograms of the 9,772 solicited coughs; participant-level 70/15/15 split |
| B – Full dataset | `TB_Cough_HPC.ipynb` (`RUN_NAME = "full"`) | The same models on all 724,694 solicited and longitudinal coughs; recording-level and participant-level evaluation |
| C – Cough + clinical fusion | `TB_Cough_Clinical_Fusion.ipynb` | Random-forest clinical model and logistic-regression fusion with the Analysis B cough scores |
| D – Participant-level MIL | `TB_Cough_v2_HPC.ipynb`, Steps 1–8 | Gated-attention multiple-instance learning over each participant's coughs (CNN and ResNet-18 encoders), 5-fold cross-validation × 3 seeds on all 1,105 participants, clinical model and stacked fusion inside the folds |
| Screening-app model | `TB_Cough_v2_HPC.ipynb`, Steps 9–12 | Final models trained on all participants, referral threshold at 80% sensitivity, ONNX export with parity checks |

## Main results (Analysis D, all 1,105 participants, out-of-fold)

| Model | AUC (95% CI) | Specificity at 80% sensitivity |
|---|---|---|
| Cough – CNN + MIL | 0.677 (0.642–0.713) | 0.436 |
| Cough – ResNet-18 + MIL | 0.712 (0.677–0.748) | 0.439 |
| Cough – ensemble | 0.709 (0.674–0.744) | 0.425 |
| Clinical only | 0.795 (0.766–0.824) | 0.653 |
| Cough + clinical | 0.812 (0.782–0.840) | 0.675 |

Cough + clinical vs clinical only: +0.017 AUC (95% CI +0.003 to +0.030).

## Data

The CODA TB DREAM dataset is **not** included in this repository. It is distributed by the CODA TB DREAM Challenge organisers on Synapse under their data-use terms. See:

Huddart, S., et al. (2024). A dataset of solicited cough sound for tuberculosis triage testing. *Scientific Data*, 11, 1149. https://doi.org/10.1038/s41597-024-03972-z

After download, keep the dataset as one folder (for example `~/coda`). The notebooks find these metadata files inside it automatically:

- `CODA_TB_Clinical_Meta_Info.csv`
- `CODA_TB_Solicited_Meta_Info.csv`
- `CODA_TB_Longitudnal_Meta_Info.csv` (spelling as in the original release)

## Requirements

- Python 3.12, Jupyter (JupyterLab or Notebook)
- An NVIDIA GPU (developed on an H200; Analysis D loads about 12 GB of waveforms onto the GPU per branch), 4 CPU cores, 32 GB RAM
- About 40 GB of free disk space for features and models

```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
```

Choose the PyTorch build that matches your CUDA version at https://pytorch.org.

## How to run

Every notebook has one settings cell (Step 1). All outputs go to `OUT_DIR` (default `~/tb_outputs`). Every step saves checkpoints: if the kernel or server stops, run the cells from the top again and the notebook continues where it stopped. Set `SMOKE_TEST = True` first for a quick check on a small subset.

1. **Analyses A and B** – open `TB_Cough_HPC.ipynb` and set `CODA_DIR`.
   - Run all steps with `RUN_NAME = "solicited"` (Analysis A).
   - Run them again with `RUN_NAME = "full"`, with the longitudinal CSV added to `RECORDINGS_CSVS` (Analysis B). This run also writes `OUT_DIR/full/manifest.csv`, which Analysis D needs.
2. **Analysis C** – run `TB_Cough_Clinical_Fusion.ipynb` after Analysis B.
3. **Analysis D** – open `TB_Cough_v2_HPC.ipynb` and set `CODA_DIR` and `OUT_DIR`. Run Steps 1–8. Results are written to `OUT_DIR/v2/summary_v2.csv` and `OUT_DIR/v2/result_v2.json`.
4. **App model (optional)** – install `onnx`, `onnxruntime` and `skl2onnx`, restart the kernel, then run Steps 1, 2 and 9–12. The output is `OUT_DIR/v2/ai4tb_app_model_cough-v2.0.zip`.

### Optional HeAR branch

`BRANCHES` can include `"hear"` (Google HeAR, a health-acoustics foundation model). HeAR is a gated model:

1. Accept its terms at https://huggingface.co/google/hear-pytorch.
2. Create a read token.
3. Set the token as an environment variable before starting Jupyter:

```bash
export HF_TOKEN=your_token_here
```

Never write the token into the notebook or commit it to this repository. The results in the paper were obtained without the HeAR branch.

## Reproducibility

- Participant-level splits only: no participant appears in more than one split or fold.
- Fixed seeds (`SEED = 42`; three seeds per fold in Analysis D).
- 95% confidence intervals from participant-level bootstrap resampling (1,000 resamples in Analyses A–C, 2,000 in Analysis D).

## Citation

If you use this code, please cite:

```
Kanimozhiselvi, C. S., Mothi Balaaji, V., Padmapriyaa, M. A., & Niveha Sree, S. (2026). Cough-based tuberculosis screening on the full CODA TB DREAM dataset: Participant-level evaluation of deep-learning configurations, multiple-instance learning and cough–clinical fusion. Manuscript under review.
```

Please also cite the CODA TB DREAM dataset (Huddart et al., 2024, above).

## Acknowledgements

This work was supported by the Indian Council of Medical Research (ICMR) under the AI4TB-Mobile project. We thank the CODA TB DREAM Challenge organisers and contributors for the dataset, and Kongu Engineering College for access to its high-performance computing facility.

## License

Released under the MIT License. See `LICENSE`.

## Contact

Dr. C. S. Kanimozhiselvi, Department of Computer Science and Engineering, Kongu Engineering College, Perundurai, Erode, Tamil Nadu, India – kanimozhi.cse@kongu.edu
