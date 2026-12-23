# The Diagnostic Performance of Deep Learning Models for Bone Fracture Identification

Bone fractures are among the most common musculoskeletal injuries. Accurate radiographic diagnosis supports timely treatment, while manual interpretation can be time-consuming and subject to interobserver variability.

This repository contains the V4.5 fracture classification pipeline and the source notebook from [Kaggle](https://www.kaggle.com/code/ukrsah/the-diagnostic-performance-of-deep-learning-models).

## Files

- medical_pipeline_v45.py — training, evaluation and reporting pipeline.
- the-diagnostic-performance-of-deep-learning-models.ipynb — original Kaggle notebook.

## Run on Kaggle

1. Create a Kaggle notebook, enable GPU and Internet, and attach the [original X-ray dataset](https://www.kaggle.com/datasets/ukrsah/x-ray-imaging-dataset), [multi-region dataset](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data), [MURA](https://www.kaggle.com/datasets/cjinny/mura-v11) and [FracAtlas](https://www.kaggle.com/datasets/ukrsah/fracatlas).
2. Upload the Python script as a private Kaggle input or copy it into the working directory. Check the dataset paths at the top of the script.
3. Install missing dependencies with %pip install tensorflow keras keras-hub numpy pandas scipy scikit-learn opencv-python-headless Pillow matplotlib scikit-image h5py. Restart the kernel if needed.
4. Run the script from a notebook cell, using its actual path.

    import subprocess
    subprocess.run(['python', '-u', '/kaggle/working/medical_pipeline_v45.py'], check=True)

## Resume and results

AUTO mode verifies the fixed audit and split hashes and resumes compatible completed runs. Save the complete output directory before the Kaggle session ends. Set FRACTURE_RESUME_FROM to the restored output root when needed. REPORTS_ONLY requires all 40 completed runs.

Outputs are stored in /kaggle/working/final_medical_pipeline_v45. Check results/, figures/, checkpoints/ and logs/run_status.json. The reports ZIP excludes model weights. Keep the complete directory for resuming.

The fixed protocol requires the reviewed data and matching audit fingerprints. A changed cohort may stop the run. MURA labels represent abnormality and are not fracture-specific. Previously viewed external results make this a retrospective evaluation.
