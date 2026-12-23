# The Diagnostic Performance of Deep Learning Models for Bone Fracture Identification

A reproducible, leakage-aware research pipeline for binary classification of musculoskeletal radiographs. The V4.5 pipeline compares six architectures, evaluates held-out and external cohorts, and generates statistical, calibration, explainability and computational-cost reports.

**Research use only.** This is a retrospective evaluation. External results were previously viewed, and similarity groups cannot establish patient independence when patient identifiers are missing. MURA labels describe abnormality rather than fracture. The models have not been validated for clinical use.

## Contents

- [Repository and experiment](#repository-and-experiment)
- [Datasets and credits](#datasets-and-credits)
- [Run on Kaggle](#run-on-kaggle)
- [Resume and reproduce](#resume-and-reproduce)
- [Mathematical methods](#mathematical-methods)
- [Outputs and interpretation](#outputs-and-interpretation)
- [Troubleshooting](#troubleshooting)
- [Citation and license](#citation-and-license)

## Repository and experiment

| File | Purpose |
| --- | --- |
| medical_pipeline_v45.py | Executable V4.5 pipeline |
| the-diagnostic-performance-of-deep-learning-models.ipynb | Original Kaggle notebook |
| README.md | Operating and methods guide |

The [Kaggle notebook](https://www.kaggle.com/code/ukrsah/the-diagnostic-performance-of-deep-learning-models) is the source of the code. The Python file is provided for running it as a script.

The full comparison includes a shallow CNN, an AlexNet-inspired shallow network, ResNet50, InceptionV3, EfficientNetB0 and a pretrained ViT. Five folds per architecture give 30 full-preprocessing runs. A further 10 runs compare minimal preprocessing for ResNet50 and EfficientNetB0. The approved protocol uses 4,101 retained internal images, with 647 calibration and 811 internal-test images. External audits retain 3,847 FracAtlas images and 3,196 MURA images. Counts describe this fixed audited cohort and can differ from the original dataset totals.

The pipeline separates training, checkpoint selection, outer validation, calibration and internal testing by screening group. Five fold predictions are averaged for held-out evaluation. The script records both the fixed 0.5 operating point and thresholds derived from the calibration cohort. Checkpoint selection uses selection-set AUROC. The outer folds are not used to select checkpoints.

## Datasets and credits

| Dataset | Credit and access | Use |
| --- | --- | --- |
| X-Ray Imaging Dataset for Detecting Fractured vs. Non-Fractured Bones | Farhan Masud Nayem, Abdullah Al Shiam and Hridoy Sutradhar, [Mendeley Data](https://data.mendeley.com/datasets/cd6jjsxz44), [Kaggle copy](https://www.kaggle.com/datasets/ukrsah/x-ray-imaging-dataset). The dataset record credits clinical verification to Dr. Mohammad Saiful Malek. | Internal development and testing |
| Bone Fracture Multi-Region X-ray Data | [Madushani Rodrigo, Kaggle](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data) | Internal development and testing |
| FracAtlas | I. Abedeen et al., *Scientific Data* 10, 521 (2023), [paper](https://doi.org/10.1038/s41597-023-02432-4), [original data on Figshare](https://doi.org/10.6084/m9.figshare.22363012), [Kaggle copy](https://www.kaggle.com/datasets/ukrsah/fracatlas) | External fracture evaluation |
| MURA | Pranav Rajpurkar et al., [MURA paper](https://arxiv.org/abs/1712.06957), [Stanford AIMI](https://aimi.stanford.edu/datasets/mura-msk-xrays), [Kaggle copy](https://www.kaggle.com/datasets/cjinny/mura-v11) | External abnormality evaluation, image and study levels |

The first dataset's title matches the Mendeley record. Confirm the provenance and version of the mounted Kaggle copy before redistribution. The multi-region link credits the Kaggle host. Consult its source documentation for upstream attribution and terms. The Mendeley record lists CC BY 4.0. Check each original dataset's current terms before reuse. The code license does not grant rights to radiographs or third-party weights. Obtain appropriate permission before sharing images or identifiable metadata.

MURA's positive label means **abnormal**, which may include conditions other than fractures. Its results are an exploratory transfer analysis. A fracture-specific MURA analysis requires independently adjudicated study labels and is not produced by default.

## Run on Kaggle

### 1. Prepare inputs

Create a Kaggle notebook with a GPU. Enable Internet for packages and pretrained weights, or provide the necessary cached weights. Use **Add Input** to attach the four datasets above and the Python script. The default locations under /kaggle/input are

~~~text
datasets/ukrsah/x-ray-imaging-dataset/.../Original Dataset
datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data/.../train
datasets/cjinny/mura-v11/MURA-v1.1/valid
datasets/ukrsah/fracatlas/FracAtlas/images
~~~

The script attempts discovery for some inputs. If discovery fails or finds multiple matches, set ORIGINAL, MULTIREGION, MURA and FRACATLAS near the top of the script to the exact mounted paths. Binary roots must contain the recognized fracture and non-fracture class folders. MURA expects its study directory structure.

### 2. Check the environment

The code targets Python 3.10+, TensorFlow with Keras 3 and a compatible Keras Hub release. It also uses NumPy, pandas, SciPy, scikit-learn, OpenCV, Pillow, Matplotlib, scikit-image and h5py. Kaggle often supplies most packages. Install missing packages in a notebook cell if needed

~~~python
%pip install keras-hub numpy pandas scipy scikit-learn opencv-python-headless Pillow matplotlib scikit-image h5py
~~~

Use a TensorFlow-compatible Keras Hub version. Restart the kernel after changing imported packages. For an exact rerun, restore the versions recorded in logs/environment.json rather than installing the latest releases.

### 3. Execute

Find the actual script path in the notebook input browser and replace the example path below.

~~~python
import os
import subprocess
from pathlib import Path

script = Path("/kaggle/working/medical_pipeline_v45.py")
assert script.is_file(), f"Script not found: {script}"
env = os.environ.copy()
env["FRACTURE_EXECUTION_MODE"] = "AUTO"
subprocess.run(["python", "-u", str(script)], env=env, check=True)
~~~

The default output is /kaggle/working/final_medical_pipeline_v45. Training can require substantial GPU time and disk space. Save a notebook version with outputs before the Kaggle session ends.

The script first restores or rebuilds the V4.2 source audit, verifies source bytes and checks fixed cohort and split fingerprints. A changed cohort stops the approved training path. Restore the reviewed inputs and audit rather than replacing hashes to bypass checks. New datasets require a separately reviewed protocol.

### 4. Resume or rebuild

Save the **complete** output directory as a Kaggle notebook output or private dataset. Attach it to the next session. AUTO reuses verified completed folds and trains missing ones. If multiple previous outputs are mounted, specify the one to restore.

~~~python
env["FRACTURE_RESUME_FROM"] = "/kaggle/input/your-saved-output/final_medical_pipeline_v45"
env["FRACTURE_EXECUTION_MODE"] = "AUTO"
subprocess.run(["python", "-u", str(script)], env=env, check=True)
~~~

For reporting without training, restore all 40 completed runs and use

~~~python
env["FRACTURE_EXECUTION_MODE"] = "REPORTS_ONLY"
subprocess.run(["python", "-u", str(script)], env=env, check=True)
~~~

REPORTS_ONLY requires the matching artifacts and completion markers. To force regeneration of core reports, set FORCE_REBUILD_REPORTS=True in the script. Optional report stages have their own status files. To start a separate training run, set FRESH_TRAINING=True in the script, remove the resume and custom output overrides, and use AUTO. The fresh default output is final_medical_pipeline_v45_fresh_accuracy.

## Resume and reproduce

- The default seed is 42. TensorFlow deterministic operations are requested and the seed is applied to model initialization, shuffling and sampling. Results can still vary by hardware and library version.
- Source files are SHA-256 checked. Audit manifests, image grouping, split policy and split fingerprints are saved. Exact-copy handling and similarity screening are documented in audit files. Suspected links are grouped or quarantined; a similarity match alone does not prove a duplicate.
- Group-disjoint partitions prevent known screening groups from crossing partitions. Unknown patient identities remain a limitation. The code checks group overlap and unresolved screened links.
- Each completed fold stores weights, predictions, training history, a model specification and checksums in a completion marker. Resume verifies artifact hashes and configuration fingerprints. An incompatible completed fold is preserved and rejected.
- The saved environment records Python, TensorFlow, Keras, Keras Hub, GPU, seed and key settings. Retain the script, input versions, audit bundle, environment record and complete output directory. The V4.2 audit may be restored using FRACTURE_AUDIT_RESTORE_ROOT. FRACTURE_SOURCE_AUDIT selects its working location.
- The approved manifests contain absolute paths. Reproduction may require the original Kaggle mount paths. If those paths or source bytes change, the fixed audit may fail.
- Full Keras model exports are optional via FRACTURE_EXPORT_FULL_MODELS=1. Changing this setting changes the run configuration. The normal checkpoints are weights-only and can be reconstructed with the model factory.

## Mathematical methods

The formulas below describe the implemented calculations. Unless stated otherwise, metrics are image-level, the positive class is fracture, and the raw decision threshold is 0.5. For MURA the positive reference class is abnormal. The script reports study-level MURA separately.

### Predictions and training

For an image x, the network outputs a sigmoid score p = 1 / (1 + exp(-z)). The predicted label is 1 if p ≥ t and 0 otherwise. The binary cross-entropy for label y ∈ {0,1} is

$$\ell(y,p)=-y\log p-(1-y)\log(1-p).$$

Training uses class weights $w_c=N/(2N_c)$, where $N_c$ is the number of training examples in class c. The weighted data loss is based on $w_y\ell(y,p)$. Model regularization and optimizer settings also apply. The pretrained models use a head-training phase followed by selective fine-tuning. The shallow models train from scratch. Early stopping monitors exact selection-set AUROC.

The held-out ensemble score is the arithmetic mean of the five fold scores

$$\bar p_i=\frac{1}{K}\sum_{k=1}^{K}p_{ik},\qquad K=5.$$

### Preprocessing and grouping

Full preprocessing crops suitable dark borders, selectively inpaints isolated bright components, applies CLAHE to the LAB luminance channel, and pads to a 320 × 320 cache while preserving aspect ratio. Inputs are resized to 224 × 224, or 299 × 299 for InceptionV3. Minimal preprocessing omits the cleaning and foreground standardization steps.

For foreground values x with mean μ and standard deviation σ, the full-input transform is

$$x'=\operatorname{clip}((x-\mu)\min(50/\max(\sigma,10^{-3}),3)+127.5,0,255).$$

Foreground is defined by mean RGB intensity greater than 20. Background is preserved. When too few foreground values are available, image-wide statistics are used. Architecture-specific normalization follows.

Perceptual and difference hashes are screened using Hamming distance

$$d_H(a,b)=\operatorname{popcount}(a\oplus b).$$

Candidate links are assessed with visual corroboration and grouping rules. The screening thresholds are not proof of common patient identity. The group assignment minimizes weighted squared deviations from target partition counts, subject to class and group-support checks. The actual policy and exclusions are saved in the audit.

### Diagnostic metrics

Let TP and TN denote true positives and true negatives, and FP and FN false positives and false negatives. The script computes these from the chosen threshold.

| Metric | Formula |
| --- | --- |
| Accuracy | $(TP+TN)/(TP+TN+FP+FN)$ |
| Sensitivity / recall | $TP/(TP+FN)$ |
| Specificity | $TN/(TN+FP)$ |
| Precision | $TP/(TP+FP)$ |
| Negative predictive value | $TN/(TN+FN)$ |
| False-negative rate | $FN/(TP+FN)$ |
| Balanced accuracy | $(\mathrm{Sensitivity}+\mathrm{Specificity})/2$ |
| F1-score | $2TP/(2TP+FP+FN)$ |
| MCC | $(TP\,TN-FP\,FN)/\sqrt{(TP+FP)(TP+FN)(TN+FP)(TN+FN)}$ |
| Positive-class IoU | $TP/(TP+FP+FN)$ |
| Negative-class IoU | $TN/(TN+FP+FN)$ |
| Classification mIoU | $(IoU_0+IoU_1)/2$ |

Classification mIoU is computed from class-level decisions. It does not measure pixel-wise segmentation overlap. Undefined ratios are generally recorded as missing; the implementation returns zero for a zero MCC denominator.

AUROC is the area under the sensitivity versus false-positive-rate curve, with FPR = FP/(FP+TN). Equivalently,

$$\mathrm{AUROC}=P(p_+>p_-)+\tfrac12 P(p_+=p_-).$$

The implementation uses rank-based weighted AUROC for bootstrap calculations and sklearn AUROC for ordinary tables. Average precision summarizes the precision–recall curve using recall increments, $\mathrm{AP}=\sum_n(R_n-R_{n-1})P_n$, with thresholds ordered by increasing recall.

### Calibration and operating points

The Brier score measures squared probability error

$$\mathrm{Brier}=\frac1N\sum_i(p_i-y_i)^2.$$

Expected calibration error uses 10 equal-width probability bins

$$\mathrm{ECE}_{10}=\sum_{b=1}^{10}\frac{|B_b|}{N}|\operatorname{mean}_{i\in B_b}p_i-\operatorname{mean}_{i\in B_b}y_i|.$$

Logistic calibration is fitted on the reserved calibration cohort using clipped logits

$$q_i=\sigma(a\,\operatorname{logit}(\operatorname{clip}(p_i,10^{-6},1-10^{-6}))+b).$$

The fit uses L2-regularized logistic regression. A nonpositive fitted slope falls back to a = 1, b = 0. Thresholds include 0.5, the Youden threshold maximizing sensitivity + specificity − 1, and the largest observed threshold meeting 90% or 95% sensitivity on calibration data. These targets are not guaranteed on external data. MURA abnormality scores are not fracture-calibrated by default.

For MURA, study-level scores average the scores of the retained images in each study. Study labels are checked for consistency.

### Uncertainty and paired comparisons

The main held-out comparisons use paired cluster bootstrap resampling. A cluster is a screening group, incorporating available identity and duplicate-link information. Draw the same number of clusters with replacement and use the resulting multiplicities as image weights. The same draw is used for both models.

For each metric, the 95% percentile interval is

$$[\operatorname{quantile}_{0.025}(T^*),\operatorname{quantile}_{0.975}(T^*)].$$

The default is 2,000 draws for individual metric intervals and 5,000 for paired AUROC differences. Resamples without both classes are excluded. For models A and B, the observed difference is $\Delta=\mathrm{AUC}_A-\mathrm{AUC}_B$. The approximate centered two-sided bootstrap p-value is

$$p=\frac{1+\sum_{r=1}^{R}\mathbf{1}(|\Delta_r^*-\Delta|\ge|\Delta|)}{R+1}.$$

This is an approximate test conditional on the trained ensembles. It does not include retraining uncertainty. Unknown patient relationships can make intervals too narrow. Percentile intervals are unadjusted for multiple comparisons.

Holm adjustment sorts p-values $p_{(1)}\le\cdots\le p_{(m)}$ and computes

$$\tilde p_{(i)}=\min(1,\max_{j\le i}(m-j+1)p_{(j)}).$$

Benjamini–Hochberg adjustment is also reported as supplementary FDR analysis

$$\tilde p_{(i)}=\min(1,\min_{j\ge i}mp_{(j)}/j)).$$

The code reports within-cohort and global families, including 15 architecture pairs per cohort and 60 comparisons across four cohort views. The four preprocessing comparisons form a separate family. MURA image- and study-level analyses are dependent. Prefer Holm-adjusted results for the prespecified comparisons. A nonsignificant result does not demonstrate equivalence.

Supplementary outer-fold summaries use sample SD $s$, standard error $s/\sqrt{K}$ and a nominal Student interval $\bar x\pm t_{0.975,K-1}s/\sqrt K$. Paired fold differences $d_k$ use $t=\bar d/(s_d/\sqrt K)$ and Cohen's $d_z=\bar d/s_d$. These are descriptive because CV training sets overlap. Zero-variance comparisons remain undefined. The script reports Holm and BH corrections for the 15 fold-pair tests.

The brightness check samples up to 40 development groups per class from the multi-region source, one image per group. It compares mean intensity before and after standardization with independent Student and Welch t-tests. Welch uses

$$t=\frac{\bar x_1-\bar x_0}{\sqrt{s_1^2/n_1+s_0^2/n_0}}.$$

The Student version uses pooled variance $s_p^2=((n_1-1)s_1^2+(n_0-1)s_0^2)/(n_1+n_0-2)$ in the denominator $\sqrt{s_p^2(1/n_1+1/n_0)}$. These exploratory tests do not establish absence of confounding.

### Explainability and computational cost

The explanation reports are qualitative and do not establish causal or clinical localization.

- **Occlusion** masks each cell of an 8 × 8 grid with the image mean and records the score drop $p(x)-p(x_{\setminus j})$.
- **Score-CAM** masks inputs using selected activation maps and combines maps with softmax weights $w_j=\exp(\Delta p_j)/\sum_l\exp(\Delta p_l)$. The implementation uses up to 32 channels; ViT uses a patch-token adaptation.
- **Permutation SHAP** estimates superpixel contributions from average marginal score changes across 24 random orderings, with a black reference. The code checks that contributions sum to the full-minus-baseline score.
- **LIME-style** explanations fit a weighted ridge surrogate to 512 binary superpixel masks. The objective is weighted squared error plus an L2 coefficient penalty. Weights are $\exp(-d^2/(2\times0.25^2))$, where d is cosine distance from the full mask.

Parameter counts are obtained from model weights. The graph profiler counts supported convolution, matrix multiplication and contraction operations. One multiply-accumulate is counted as two floating-point operations, so $\mathrm{GFLOPs}=2\mathrm{MACs}/10^9$. Unsupported operations are reported and may make the count partial. Timing uses synchronized inference after warm-up, with mean, median, 95th percentile and per-image latency. Throughput is $1000B/\mathrm{mean\ batch\ milliseconds}$. Hardware and batch size affect timing.

## Outputs and interpretation

| Location under the output directory | Contents |
| --- | --- |
| audit/ | Source checks, duplicate candidates, exclusions and grouping evidence |
| splits/ | Saved train, selection, validation, calibration and test partitions |
| checkpoints/ | Fold weights and optional full models |
| predictions/ | Per-fold and ensemble probabilities |
| results/ensemble_diagnostic_metrics_CI.csv | Held-out diagnostic metrics and intervals |
| results/statistical_tests_cluster_bootstrap_all_cohorts.csv | Paired tests and corrected p-values |
| results/statistical_tests_preprocessing_ablation.csv | Full versus minimal comparisons |
| results/statistical_cv_AUROC_t_CI.csv | Descriptive fold intervals |
| results/calibration_quality.csv | Brier score and ECE |
| results/computational_complexity_summary.csv | Computational profiling summary |
| figures/ | ROC and other plots, statistical figures and explanation overlays |
| logs/ | Environment, histories, checksums and stage status |

The sibling final_medical_pipeline_v45_reports.zip contains reports, predictions and logs but excludes large weights and the cache. Keep the full output directory for resume and inference. Inspect logs/run_status.json, logs/manuscript_statistics_status.json, logs/complexity_status.json and explanation status files before treating all stages as complete.

For model reconstruction in a compatible Python environment, the script provides inference_init() and load_trained_model(name, fold, variant="full"). Set the output root to the saved directory before importing the script. Use the matching preprocessing, normalization and input size. Do not feed an arbitrary raw image directly to a reconstructed model.

## Troubleshooting

- **Missing inputs** — Check the mounted directory structure and configured paths.
- **Audit mismatch** — Restore the reviewed source files, audit bundle and original mount paths. Do not silently approve changed hashes.
- **Resume mismatch** — Restore the matching environment and complete artifact directory. Use a separate output root for a changed experiment.
- **Out of memory** — Check GPU availability. A changed batch size changes the protocol and fingerprint.
- **Missing pretrained weights** — Enable Internet or restore the required compatible cache.
- **Incomplete reports** — Inspect status and error files in logs/. Preserve the saved output and rerun with the matching environment.

## Citation and license

When using this code, cite the repository and the relevant original dataset papers or records listed above. The repository code is distributed under GPL-3.0 as described in LICENSE. Dataset and pretrained-weight terms remain separate. Please report the exact dataset versions, exclusions, preprocessing, environment and evaluation protocol when publishing results.
