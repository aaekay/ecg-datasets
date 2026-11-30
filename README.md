# 🫀 Comprehensive ECG Datasets Collection

*A curated collection of public ECG datasets for machine learning, research, and clinical applications*

[![Stars](https://img.shields.io/github/stars/aaekay/ecg-datasets?style=social)](https://github.com/aaekay/ecg-datasets)
[![Last Updated](https://img.shields.io/badge/last%20updated-Nov--2026-blue)](https://github.com/aaekay/ecg-datasets)
[![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)](#contributing)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) *(local license file unavailable; see [change log](change_logs.md))*

## 📋 Table of Contents

- [🏥 Clinical ECG Datasets](#-clinical-ecg-datasets)
- [🔬 Research ECG Datasets](#-research-ecg-datasets)
- [🏆 Competition ECG Datasets](#-competition-ecg-datasets)
- [📊 Dataset Comparison](#-dataset-comparison)
- [🛠️ Tools & Libraries](#-tools--libraries)
- [📚 Benchmarks & Papers](#-benchmarks--papers)
- [🚀 Quick Start Guide](#-quick-start-guide)
- [📖 Dataset Usage Guidelines](#-dataset-usage-guidelines)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## 🏥 Clinical ECG Datasets

### Large-Scale Clinical Datasets

| Dataset | Year | Records | Patients | Duration | Leads | Sample Rate | Access | License | Link |
|---------|------|---------|----------|----------|-------|-------------|--------|---------|------|
| **pECG-Norm** | 2026 | 58,672 | - | 10s | 12-lead | 500 Hz | Registered | Data Use Agreement | [Nature Data](https://doi.org/10.1038/s41597-026-08301-0) |
| **ZZU-ZUA ECG Critical Value** | 2026 | 20,126 | - | 7-198s | 12-lead | 500 Hz | Public | CC BY 4.0 | [Figshare](https://doi.org/10.6084/m9.figshare.31229326) |
| **ACS-ECG** | 2026 | 19,955 | 18,909 | 10s | 12-lead | 500 Hz | Public | CC BY 4.0 | [Figshare](https://doi.org/10.6084/m9.figshare.29925314) |
| **HEEDB** | 2025 | 11,670,015 | 2,167,795 | 10s | 12-lead | 250-500 Hz | Credentialed | BDSP License | [BDSP](https://bdsp.io/content/heedb/5.0/) |
| **CODE-II** | 2025 | 2,735,196 | 2,093,748 | 7-12s | 12-lead | 300-1000 Hz | Restricted | Academic use on request | [SciLifeLab](https://doi.org/10.17044/scilifelab.32859377) |
| **MIMIC-IV-ECG** | 2023 | ~800,000 | ~160,000 | 10s | 12-lead | 500 Hz | Public | ODbL v1.0 | [PhysioNet](https://physionet.org/content/mimic-iv-ecg/) |
| **SPH 12-lead** | 2022 | 25,770 | 24,666 | 10-60s | 12-lead | 500 Hz | Academic | CC BY 4.0 | [Nature Data](https://doi.org/10.1038/s41597-022-01403-5) |
| **CODE-15%** | 2021 | 345,779 | 233,770 | 7.3-10.2s | 12-lead | 400 Hz | Public | CC BY 4.0 | [Zenodo](https://doi.org/10.5281/zenodo.4916206) |
| **KURIAS-ECG** | 2021 | 20,000 | 13,862 | 10s | 12-lead | 500 Hz | Restricted | PhysioNet Restricted 1.5.0 | [PhysioNet](https://physionet.org/content/kurias-ecg/1.0/) |
| **Chapman-Shaoxing** | 2020 | 45,152 | 45,152 | 10s | 12-lead | 500 Hz | Public | CC BY 4.0 | [PhysioNet](https://physionet.org/content/ecg-arrhythmia/1.0.0/) |
| **PTB-XL** | 2020 | 21,837 | 18,885 | 10s | 12-lead | 500 Hz | Public | CC BY 4.0 | [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) |
| **Georgia 12-lead** | 2020 | 10,344 | 10,344 | Variable | 12-lead | 500 Hz | Academic | PhysioNet License | [PhysioNet](https://physionet.org/content/challenge-2020/1.0.2/) |
| **UK Biobank 12-lead ECG** | 2014 | 109,480 | 95,069 | - | 12-lead | - | Restricted | UK Biobank Access Terms | [UK Biobank](https://biobank.ndph.ox.ac.uk/showcase/field.cgi?id=20205) |
| **PTB Diagnostic** | 2004 | 549 | 294 | Variable | 15-lead | 1000 Hz | Public | ODC-BY | [PhysioNet](https://physionet.org/content/ptbdb/1.0.0/) |

### Specialized Clinical Datasets

| Dataset | Year | Records | Focus | Duration | Leads | Sample Rate | Access | Link |
|---------|------|---------|--------|----------|-------|-------------|--------|------|
| **ZZU-VADB** | 2026 | 11,467 | Ventricular arrhythmia | Variable | 12-lead | 500 Hz | Public | [Figshare](https://doi.org/10.6084/m9.figshare.33942946) |
| **CM-CAD** | 2026 | 138 | Coronary bypass surgery, ECG + SCG + PCG | - | 1-lead + SCG + PCG | 500 Hz | Public | [Zenodo](https://doi.org/10.5281/zenodo.22144463) |
| **Kingston ICU AF** | 2026 | 596 | ICU atrial fibrillation/flutter | 10s | 4-lead | 240 Hz | Restricted | [PhysioNet](https://physionet.org/content/kingston-icu-af/1.0.0/) |
| **ARGO** | 2026 | 1,962 | Post-ischemic ventricular tachycardia | 2.5s | 12-lead + EGM | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/argo/1.0.0/) |
| **VitalDB Arrhythmia** | 2026 | 482 | Intraoperative arrhythmia | ~203 hours total | 1-lead | 500 Hz | Public | [PhysioNet](https://physionet.org/content/vitaldb-arrhythmia/1.0.0/) |
| **Brugada-HUCA** | 2026 | 363 | Brugada syndrome | 12s | 12-lead | 100 Hz | Public | [PhysioNet](https://physionet.org/content/brugada-huca/2.0.0/) |
| **SHDB-AF** | 2025 | 128 | Atrial Fibrillation | ~24 hours | 2-lead | 200 Hz | Public | [PhysioNet](https://physionet.org/content/shdb-af/1.0.1/) |
| **ZZU pECG** | 2025 | 14,190 | Pediatric 12-lead ECG | 5-120s | 9-12 lead | 500 Hz | Public | [Figshare](https://doi.org/10.6084/m9.figshare.27078763) |
| **Leipzig Heart Center ECG** | 2025 | 39 | Pediatric SVT and congenital heart disease | 77s-2.5 hours | 12-lead + intracardiac | 977 Hz | Public | [PhysioNet](https://physionet.org/content/leipzig-heart-center-ecg/1.0.0/) |
| **VTaC** | 2024 | 5,037 | Ventricular tachycardia false alarms | 6 min | 2+ ECG + PPG/ABP | 250 Hz | Public | [PhysioNet](https://physionet.org/content/vtac/1.1/) |
| **SaMi-Trop** | 2021 | 1,631 | Chagas cardiomyopathy | 7-10s | 12-lead | 400 Hz | Public | [Zenodo](https://zenodo.org/records/4905618) |
| **CODE-test** | 2020 | 827 | Cardiologist-annotated test set | 7-10s | 12-lead | 400 Hz | Public | [Zenodo](https://zenodo.org/records/3765780) |
| **STAFF III** | 2017 | 520 | PTCA balloon-induced ischemia | 5 min baseline + 1.5-10 min inflation | 12-lead | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/staffiii/1.0.0/) |
| **CU Ventricular Tachyarrhythmia** | 2007 | 35 | Ventricular tachyarrhythmia | ~8.5 min | 1-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/cudb/1.0.0/) |
| **INCART** | 2003 | 75 | Arrhythmia | 30 min | 12-lead | 257 Hz | Public | [PhysioNet](https://physionet.org/content/incartdb/1.0.0/) |
| **MIT-BIH AF** | 2000 | 25 | Atrial Fibrillation | Long-term | 2-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/afdb/1.0.0/) |
| **MIT-BIH Malignant Ventricular Ectopy** | 1999 | 22 | Ventricular arrhythmias | 30 min | 2-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/vfdb/1.0.0/) |
| **European ST-T** | 1991 | 90 | ST-T Changes | 2 hours | 2-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/edb/1.0.0/) |
| **AHA Database** | 1985 | 154 | Arrhythmia | 24 hours | 2-lead | 250 Hz | Restricted | Contact AHA |
| **MIT-BIH Arrhythmia** | 1980 | 48 | Arrhythmia | 30 min | 2-lead | 360 Hz | Public | [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) |

### Continuous Monitoring Datasets

| Dataset | Year | Records | Patients | Duration | Leads | Sample Rate | Access | Link |
|---------|------|---------|----------|----------|-------|-------------|--------|------|
| **Barcelona SICU Signals** | 2026 | 4,349 | ~200-300 (estimated) | Median 92.5 min | 1 ECG track + vitals | Up to 500 Hz | Public | [PhysioNet](https://physionet.org/content/barcelona-sicu-signals/1.0.0/) |
| **BUT CGM** | 2026 | 65 | 60 | ~10 days | 1-lead + CGM | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/but-cgm/1.0.0/) |
| **PVDOMICS** | 2026 | 536 | 536 | Overnight | ECG + home sleep test | 200 Hz | Registered | [NSRR](https://sleepdata.org/datasets/pvdomics) |
| **Icentia11k** | 2024 | 2B beats | 11,000 | Up to 2 weeks | 1-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) |
| **Long-term ECG + Wrist PPG AF** | 2022 | 39 | 39 | 5-8 days | ECG patch + wrist PPG | 500 Hz | Public | [Zenodo](https://doi.org/10.5281/zenodo.23921320) |
| **VitalDB** | 2022 | 6,388 cases | - | Intraoperative | 2-lead + vitals | 500 Hz | Public | [PhysioNet](https://physionet.org/content/vitaldb/1.0.0/) |
| **MIMIC-IV Waveform** | 2022 | 200 | 198 | Multi-hour ICU | Multi-lead + PPG/resp | ~250 Hz | Public | [PhysioNet](https://physionet.org/content/mimic4wdb/0.1.0/) |
| **MIMIC-III Waveform** | 2020 | 67,830 | ~30,000 | Up to weeks | Up to 8 signals | 125 Hz | Public | [PhysioNet](https://physionet.org/content/mimic3wdb/1.0/) |
| **MIMIC-III Waveform Matched** | 2020 | 22,317 | 10,282 | Up to weeks | Up to 8 signals | 125 Hz | Public | [PhysioNet](https://physionet.org/content/mimic3wdb-matched/1.0/) |
| **SHAREE** | 2015 | 139 | 139 | ~24 hours | 3-lead | 128 Hz | Public | [PhysioNet](https://physionet.org/content/shareedb/1.0.0/) |
| **Long-Term AF** | 2008 | 84 | - | 24-25 hours | 2-lead | 128 Hz | Public | [PhysioNet](https://physionet.org/content/ltafdb/1.0.0/) |
| **Sudden Cardiac Death Holter** | 2004 | 23 | 23 | 4-25 hours | 2-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/sddb/1.0.0/) |
| **Long-Term ST** | 2003 | 86 | 80 | 21-24 hours | 2-3 lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/ltstdb/1.0.0/) |
| **Sleep Heart Health Study** | 2003 | 5,804 | 5,804 | Overnight | 1-lead ECG + PSG | 250 Hz | Registered | [NSRR](https://sleepdata.org/datasets/shhs) |
| **Apnea-ECG** | 2000 | 70 | 70 | 7-10 hours | 1-lead | 100 Hz | Public | [PhysioNet](https://physionet.org/content/apnea-ecg/1.0.0/) |
| **BIDMC Congestive Heart Failure** | 2000 | 15 | 15 | ~20 hours | 2-lead | 250 Hz | Public | [PhysioNet](https://physionet.org/content/chfdb/1.0.0/) |
| **MIT-BIH Long-term** | 1999 | 7 | 7 | 14-22 hours | 2-lead | 128 Hz | Public | [PhysioNet](https://physionet.org/content/ltdb/1.0.0/) |
| **MIT-BIH Normal Sinus Rhythm** | 1999 | 18 | 18 | 20-24 hours | 2-lead | 128 Hz | Public | [PhysioNet](https://physionet.org/content/nsrdb/1.0.0/) |

---

## 🔬 Research ECG Datasets

### PhysioNet Research Collections

| Dataset | Year | Records | Subjects | Condition Focus | Duration | Sample Rate | Access | Link |
|---------|------|---------|----------|-----------------|----------|-------------|--------|------|
| **Noise Holter Database** | 2026 | 6,255 segments | 258 | ECG noise and signal quality | ~35 hours total | 200-256 Hz | Public | [PhysioNet](https://physionet.org/content/noise-holter-database/1.0.0/) |
| **Finger-PIP** | 2026 | 92 | 24 | Finger ECG + PPG with R-peak annotations | ~5 min | 10 kHz | Public | [PhysioNet](https://physionet.org/content/finger-pip-database/1.0.0/) |
| **ECG-Capable Smartwatches** | 2025 | 900 | Synthetic | Simulator signals on 4 smartwatches vs 12-lead | 11-30s | 250-512 Hz | Public | [PhysioNet](https://physionet.org/content/ecg-capable-smartwatches/1.0.1/) |
| **Norwegian Endurance Athlete** | 2022 | 28 | 28 | Athlete 12-lead ECG | 10s | 500 Hz | Public | [PhysioNet](https://physionet.org/content/norwegian-athlete-ecg/1.0.0/) |
| **Autonomic Aging** | 2021 | 1,104 | 1,104 | Cardiovascular autonomic aging | 8-45 min | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/autonomic-aging-cardiovascular/1.0.0/) |
| **EPHNOGRAM** | 2021 | 69 | 24 | Simultaneous ECG and PCG | Variable | 8000 Hz | Public | [PhysioNet](https://physionet.org/content/ephnogram/1.0.0/) |
| **BUT QDB** | 2020 | 18 | 15 | ECG signal quality | 24+ hours | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/butqdb/1.0.0/) |
| **Wilson Central Terminal** | 2019 | 540 | 92 | WCT and unipolar limb leads | 10s | 800 Hz | Public | [PhysioNet](https://physionet.org/content/wctecgdb/1.0.1/) |
| **Non-Invasive Fetal ECG Arrhythmia** | 2019 | 26 | - | Fetal arrhythmia | - | 500-1000 Hz | Public | [PhysioNet](https://physionet.org/content/nifeadb/1.0.0/) |
| **ECGRDVQ** | 2016 | 5,232 | 22 | Drug effects (ranolazine, dofetilide, verapamil, quinidine) | 10s | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/ecgrdvq/1.0.0/) |
| **ECGDMMLD** | 2016 | 4,211 | 22 | Drug effects (dofetilide and moxifloxacin combinations) | 10s | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/ecgdmmld/1.0.0/) |
| **Fetal ECG Synthetic** | 2016 | 1,750 | Synthetic | Simulated abdominal fetal ECG | 5 min | 250 Hz | Public | [PhysioNet](https://physionet.org/content/fecgsyndb/1.0.0/) |
| **CEBSDB** | 2014 | 60 | 20 | ECG, breathing and SCG | 5-50 min | 5000 Hz | Public | [PhysioNet](https://physionet.org/content/cebsdb/1.0.0/) |
| **ECG-ID** | 2014 | 310 | 90 | ECG biometrics | 20s | 500 Hz | Public | [PhysioNet](https://physionet.org/content/ecgiddb/1.0.0/) |
| **Abdominal and Direct Fetal ECG** | 2012 | 5 | 5 | Fetal ECG extraction | 5 min | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/adfecgdb/1.0.0/) |
| **Non-Invasive Fetal ECG** | 2007 | 55 | 1 | Abdominal fetal ECG | Variable | 1000 Hz | Public | [PhysioNet](https://physionet.org/content/nifecgdb/1.0.0/) |
| **QT Database** | 2003 | 105 | 105 | QT interval analysis | 15 min | 250 Hz | Public | [PhysioNet](https://physionet.org/content/qtdb/1.0.0/) |
| **Fantasia Database** | 2000 | 40 | 40 | Heart rate variability | 120 min | 250 Hz | Public | [PhysioNet](https://physionet.org/content/fantasia/1.0.0/) |
| **MIT-BIH Supraventricular** | 1999 | 78 | 78 | Supraventricular arrhythmias | 30 min | 128 Hz | Public | [PhysioNet](https://physionet.org/content/svdb/1.0.0/) |
| **MIT-BIH ST Change** | 1999 | 28 | 28 | Exercise stress | Variable | 360 Hz | Public | [PhysioNet](https://physionet.org/content/stdb/1.0.0/) |
| **MIT-BIH Noise Stress Test** | 1999 | 15 | Derived from MIT-BIH | ECG noise robustness | 30 min | 360 Hz | Public | [PhysioNet](https://physionet.org/content/nstdb/1.0.0/) |
| **MIT-BIH Polysomnographic** | 1999 | 18 | 16 | Sleep apnea, PSG with ECG | 2-7 hours | 250 Hz | Public | [PhysioNet](https://physionet.org/content/slpdb/1.0.0/) |

### Extended Research Datasets

| Dataset | Year | Records | Patients | Special Features | Access | Link |
|---------|------|---------|----------|-----------------|--------|------|
| **PeriWaveSync-ABG** | 2026 | 2,841 segments | 1,033 | Perioperative ECG + PPG paired with arterial blood gas | Public | [Hugging Face](https://doi.org/10.57967/hf/10620) |
| **ISP-MED** | 2026 | 2,731 | - | 12-lead ECG with 7-cardiologist labels and P/QRS/T delineation | Public | [Zenodo](https://doi.org/10.5281/zenodo.24021589) |
| **Face-Video ECG Cognitive Load** | 2026 | 5,870 segments | 147 | 7-lead ECG + face video during cognitive load | Public | [ScienceDB](https://doi.org/10.57760/sciencedb.01bgt) |
| **DOSE-I** | 2026 | 171 | - | Procedural sedation, ECG + EEG + blood pressure | Public | [Zenodo](https://doi.org/10.5281/zenodo.22145442) |
| **Chapman-Shaoxing QRS Annotations** | 2026 | 10,646 | - | Beat-level QRS annotations for Chapman-Shaoxing | Public | [Mendeley Data](https://doi.org/10.17632/2zt377nv6t.1) |
| **Cognitive Overload and Rest** | 2026 | - | 124 | EEG + ECG + PPG + eye tracking, BIDS format | Public | [OpenNeuro](https://doi.org/10.18112/openneuro.ds008302.v1.0.3) |
| **MISSION1BP-GMU-KIME** | 2026 | - | 1,000 | Cuffless blood pressure, single-lead ECG + 16-channel PPG | Restricted | [Zenodo](https://doi.org/10.5281/zenodo.21974809) |
| **CardioWave-Portable** | 2026 | 3,849 | 977 | Portable single-lead ECG + PPG | Credentialed | [PhysioNet](https://physionet.org/content/cardiowave-portable/1.0.0/) |
| **Auricle** | 2026 | 107 | 70 | ECG + PPG + SCG + in-ear audio, heart failure | Public | [PhysioNet](https://physionet.org/content/auricle/1.0.0/) |
| **QoL_Stress** | 2026 | 132 | 66 | Fitbit single-lead ECG + EDA + questionnaires | Public | [PhysioNet](https://physionet.org/content/qol-stress/1.0.0/) |
| **MIMIC-IV-Ext-ECG-Glucose** | 2026 | 437,671 pairs | 131,771 | Glucose labels linked to MIMIC-IV-ECG (waveforms not redistributed) | Credentialed | [PhysioNet](https://physionet.org/content/mimic-iv-ext-ecg-glucose/1.0.0/) |
| **Neurotech EEG** | 2026 | 23,607 | 4,914 | Ambulatory EEG with ECG channel, 212,186 hours | Credentialed | [BDSP](https://bdsp.io/content/nf89816gtxbon11kbr9a/1.0/) |
| **EchoNext** | 2026 | 100,000 | Variable | ECG + echocardiogram, structural heart disease | Restricted | [PhysioNet](https://physionet.org/content/echonext/) |
| **BBBD** | 2026 | 5 experiments | 178 | EEG + ECG + eye tracking during educational videos | Public | [Project](https://bbbd.pythonanywhere.com/), [Zenodo](https://doi.org/10.5281/zenodo.24024314) |
| **Yoga EEG-ECG-Video** | 2026 | 49 | 49 | Concentration and mind-wandering, BIDS format | Public | [Nature Data](https://doi.org/10.1038/s41597-026-07209-z) |
| **MIMIC-III-Ext-PPG** | 2026 | 4,920,487 | 6,131 | PPG with simultaneous ECG, ABP and respiration | Credentialed | [PhysioNet](https://physionet.org/content/mimic-iii-ext-ppg/1.1.0/) |
| **MEETI** | 2026 | 784,680 | 160,597 | ECG signals, images, features and interpretations | Public | [GitHub](https://github.com/PKUDigitalHealth/MEETI), [Hugging Face](https://huggingface.co/datasets/PKUDigitalHealth/MEETI) |
| **PSG-IPA** | 2026 | 20 | 20 | PSG with ECG and multi-scorer annotations | Public | [PhysioNet](https://physionet.org/content/psg-ipa/1.0.0/) |
| **Symile-MIMIC** | 2025 | 11,622 | 9,573 | ECG + chest X-ray + labs | Credentialed | [PhysioNet](https://physionet.org/content/symile-mimic/1.0.0/) |
| **ECG-Grounding** | 2025 | 30,000 | - | ECG images + grounded instruction pairs (GEM) | Public | [Hugging Face](https://huggingface.co/datasets/LANSG/ECG-Grounding) |
| **HOME** | 2025 | Variable | Variable | Evaluation-only consumer single-lead ECG benchmark | Public | [Zenodo](https://doi.org/10.5281/zenodo.18014346) |
| **HK1K** | 2025 | 1,032 | 1,032 | Pediatric EEG + ECG around NREM sleep onset | Public | [Zenodo](https://doi.org/10.5281/zenodo.17138539) |
| **tOLIet** | 2025 | 149 | 86 | Thigh ECG from toilet-seat dry electrodes | Public | [PhysioNet](https://physionet.org/content/tollet/1.0.1/) |
| **OpenECG** | 2025 | 1,200,000 | Multiple | Foundation model benchmark, 9 centers (aggregates existing public datasets) | Not released | [arXiv](https://arxiv.org/abs/2503.00711) |
| **Heartcare-400K** | 2025 | 21,799 signals + 12,170 images | - | ECG instruction dataset (PTB-XL + hospital ECG images), formerly Heartcare-220K | Not released | [GitHub](https://github.com/ZJU4HealthCare/HeartcareGPT) |
| **ECGInstruct** | 2024 | 1,000,000+ | - | ECG image instruction tuning (PULSE) | Public | [Hugging Face](https://huggingface.co/datasets/PULSE-ECG/ECGInstruct) |
| **ECG-Image-Database** | 2024 | 37,191 images | - | Paper ECG images paired with WFDB signals | Public | [Kaggle](https://www.kaggle.com/datasets/physionet/ecg-image-database) |
| **MIMIC-IV-ECG-Ext-ICD** | 2024 | - | - | ICD-10 labels for MIMIC-IV-ECG | Credentialed | [PhysioNet](https://physionet.org/content/mimic-iv-ecg-ext-icd-labels/1.0.1/) |
| **Icentia11k** | 2024 | 2B beats | 11,000 | Continuous ECG, up to 2 weeks | Public | [PhysioNet](https://physionet.org/content/icentia11k-continuous-ecg/1.0/) |
| **PTB-XL+** | 2023 | 21,837 | 18,885 | Enhanced with extracted features | Public | [PhysioNet](https://physionet.org/content/ptb-xl-plus/1.0.1/) |
| **ECG-QA** | 2023 | - | - | Question answering over PTB-XL and MIMIC-IV-ECG | Public | [GitHub](https://github.com/Jwoo5/ecg-qa) |
| **NCH Sleep DataBank** | 2021 | 3,984 | 3,673 | Pediatric PSG with ECG | Credentialed | [PhysioNet](https://physionet.org/content/nch-sleep/3.1.0/) |
| **CACHET-CADB** | 2021 | 1,602 | 24 | Wearable AF annotations, 1024 Hz | Public | [DTU Data](https://doi.org/10.11583/DTU.14547264) |
| **DeepFake ECG** | 2021 | 121,977 | Synthetic | GAN-generated 10s 8-lead ECGs | Public | [OSF](https://osf.io/6hved/) |
| **MAUS** | 2021 | - | 22 | Mental workload, ECG + PPG + GSR | Registered | [IEEE DataPort](https://doi.org/10.21227/q4td-yd35) |
| **LUDB** | 2020 | 200 | 200 | Lobachevsky University, annotated | Public | [PhysioNet](https://physionet.org/content/ludb/1.0.1/) |
| **CLAS** | 2020 | - | 62 | Cognitive load and stress, ECG + PPG + EDA | Registered | [IEEE DataPort](https://ieee-dataport.org/open-access/database-cognitive-load-affect-and-stress-recognition) |
| **UVA ECG** | 2019 | 1,000+ | 1,000+ | University of Virginia collection | Academic | Request Access |
| **PPG-DaLiA** | 2019 | - | 15 | Chest ECG + wrist PPG during daily activities | Public | [UCI](https://archive.ics.uci.edu/dataset/495/ppg+dalia) |
| **WESAD** | 2018 | 15 | 15 | Wearable chest ECG and multimodal stress signals | Public | [UCI](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection) |
| **DREAMER** | 2017 | - | 23 | Emotion recognition, EEG + ECG | Restricted | [Zenodo](https://zenodo.org/records/546113) |

---

## 🏆 Competition ECG Datasets

### PhysioNet/CinC Challenges

| Challenge | Year | Records | Task | Best Performance | Access | Link |
|-----------|------|---------|------|-----------------|--------|------|
| **Challenge 2026** | 2026 | 6,600 training PSGs | Cognitive impairment prediction from sleep studies | Results released | Public | [Moody Challenge](https://moody-challenge.physionet.org/2026/) |
| **Challenge 2025** | 2025 | Multiple sources | Chagas disease detection from ECG | Results released | Public | [Moody Challenge](https://moody-challenge.physionet.org/2025) |
| **Challenge 2024** | 2024 | 21,799 images | ECG Image Digitization | Results released | Public | [Moody Challenge](https://moody-challenge.physionet.org/2024/) |
| **Challenge 2021** | 2021 | 88,253 | Multi-lead ECG Classification | F1: 0.71 | Public | [PhysioNet](https://physionet.org/content/challenge-2021/1.0.3/) |
| **Challenge 2020** | 2020 | 43,101 | 12-lead ECG Classification | F1: 0.533 | Public | [PhysioNet](https://physionet.org/content/challenge-2020/1.0.2/) |
| **Challenge 2018** | 2018 | 1,983 PSGs | Sleep arousal detection (PSG with ECG) | - | Public | [PhysioNet](https://physionet.org/content/challenge-2018/1.0.0/) |
| **Challenge 2017** | 2017 | 12,186 | AF Detection | F1: 0.83 | Public | [PhysioNet](https://physionet.org/content/challenge-2017/1.0.0/) |
| **Challenge 2015** | 2015 | 1,000 | Reducing False Alarms | Score: 81.39 | Public | [PhysioNet](https://physionet.org/content/challenge-2015/1.0.0/) |
| **Challenge 2014** | 2014 | 200 | Multimodal beat detection | - | Public | [PhysioNet](https://physionet.org/content/challenge-2014/1.0.0/) |
| **Challenge 2013** | 2013 | 175 | Non-invasive fetal ECG | - | Public | [PhysioNet](https://physionet.org/content/challenge-2013/1.0.0/) |
| **Challenge 2011** | 2011 | 1,500 | Mobile ECG quality | - | Public | [PhysioNet](https://physionet.org/content/challenge-2011/1.0.0/) |
| **Challenge 2008** | 2008 | 100 | T-wave alternans | - | Public | [PhysioNet](https://physionet.org/content/twadb/1.0.0/) |
| **Challenge 2004** | 2004 | 80 | AF termination prediction | - | Public | [PhysioNet](https://physionet.org/content/aftdb/1.0.0/) |
| **Challenge 2001** | 2001 | 300 | Paroxysmal AF prediction | - | Public | [PhysioNet](https://physionet.org/content/afpdb/1.0.0/) |

### CPSC (China Physiological Signal Challenge)

| Challenge | Year | Records | Task | Leads | Sample Rate | Access | Link |
|-----------|------|---------|------|-------|-------------|--------|------|
| **CPSC 2021** | 2021 | 1,436 | Paroxysmal AF Detection | 2-lead | 200 Hz | Public | [PhysioNet](https://physionet.org/content/cpsc2021/1.0.0/) |
| **CPSC 2019** | 2019 | 2,000 | QRS Detection and Heart Rate Estimation | 1-lead | 500 Hz | Public | [CPSC Archive](https://www.pastconf.com/icbeb/2019/Challenge.html) |
| **CPSC 2018** | 2018 | 6,877 | 9-class Rhythm and Morphology Classification | 12-lead | 500 Hz | Public | [CPSC Archive](https://www.pastconf.com/icbeb/2018/Challenge.html) |

### Other Competition Datasets

| Dataset | Platform | Year | Records | Task | Access | Link |
|---------|----------|------|---------|------|--------|------|
| **ECG-5000** | Various | 2024 | 5,000 | Anomaly Detection | Public | [UCR Archive](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/) |
| **PTB-XL ECG Images** | Kaggle | 2024 | 21,837 | Synthetic ECG Images | Public | [Kaggle](https://www.kaggle.com/datasets/bjoernjostein/ptb-xl-ecg-image-gmc2024) |
| **ECG Arrhythmia Classification** | Kaggle | 2020 | 4 sources | Multi-class Classification | Public | [Kaggle](https://www.kaggle.com/datasets/sadmansakib7/ecg-arrhythmia-classification-dataset) |
| **ECG Heartbeat Categorization** | Kaggle | 2019 | 109,446 | Beat Classification | Public | [Kaggle](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |

---

## 📊 Dataset Comparison

### By Size and Scale

| Dataset | Records | Patients | Total Hours | Data Size | Year |
|---------|---------|----------|-------------|-----------|------|
| HEEDB | 11,670,015 | 2,167,795 | 32,417 | Variable | 2025 |
| CODE-II | 2,735,196 | 2,093,748 | 7,598 | ~500 GB | 2025 |
| MIMIC-IV-ECG | ~800,000 | ~160,000 | ~2,222 | ~150 GB | 2023 |
| CODE-15% | 345,779 | 233,770 | ~960 | Variable | 2021 |
| PhysioNet 2021 | 88,253 | 88,253 | 245.1 | ~15 GB | 2021 |
| Chapman-Shaoxing | 45,152 | 45,152 | 125.4 | ~8.2 GB | 2020 |
| SPH 12-lead | 25,770 | 24,666 | Variable | ~5.1 GB | 2022 |
| PTB-XL | 21,837 | 18,885 | 60.7 | ~2.5 GB | 2020 |
| MIT-BIH Arrhythmia | 48 | 47 | 24 | ~23 MB | 1980 |

### By Clinical Condition

| Condition | Primary Datasets | Total Records | Best Performance |
|-----------|------------------|---------------|-----------------|
| **Arrhythmia** | MIT-BIH, PTB-XL, Chapman, CODE-II, HEEDB | 14,000,000+ | 99.3% Acc |
| **Atrial Fibrillation** | MIT-BIH AF, CPSC 2018/2021, Icentia11k, MIMIC-IV-ECG | 800,000+ | AUROC: 0.996 (ECG-FM) |
| **Myocardial Infarction** | PTB-XL, PTB Diagnostic, CODE-II, HEEDB | 14,000,000+ | AUC: 0.95+ |
| **Structural Heart Disease** | EchoNext | Variable | 77% Acc (EchoNext) |
| **Normal vs Abnormal** | All major datasets | 20,000,000+ | 98.7% Acc |
| **Multi-label (150+ classes)** | HEEDB, PTB-XL, Chapman, SPH, CODE-II | 14,000,000+ | AUROC >0.95 (ECGFounder) |

### By Data Type and Format

| Data Type | Datasets | Advantages | Use Cases |
|-----------|----------|------------|-----------|
| **Raw Waveform** | HEEDB, PTB-XL, Chapman, MIT-BIH, CODE-II, Icentia11k, MIMIC-IV-ECG | High fidelity, full information | Deep learning, signal processing |
| **Continuous Monitoring** | Icentia11k, Long-Term ST, Sudden Cardiac Death Holter, Apnea-ECG | Long-term recordings, hours to weeks | Arrhythmia detection, HRV analysis |
| **Processed Features** | PTB-XL+ | Pre-extracted features | Traditional ML, quick prototyping |
| **Images** | PTB-XL Images, Challenge 2024 | Visual interpretation | Computer vision, image-based ML |
| **Multimodal** | EchoNext, MEETI, BBBD, HK1K, Heartcare-400K | ECG + other clinical data | Comprehensive diagnosis |
| **Foundation Model Training** | HEEDB, OpenECG, MIMIC-IV-ECG | Large-scale pre-training | Self-supervised learning, transfer learning |
| **Annotations** | Most PhysioNet datasets, HEEDB, ARGO, VitalDB Arrhythmia, BUT QDB | Expert labels, ICD codes | Supervised learning, validation |

---

## 🛠️ Tools & Libraries

### Data Access and Processing

| Tool | Language | Purpose | Installation |
|------|----------|---------|-------------|
| **WFDB** | Python/MATLAB | PhysioNet data access | `pip install wfdb` |
| **NeuroKit2** | Python | Neurophysiological signals | `pip install neurokit2` |
| **BioSPPy** | Python | Biosignal processing | `pip install biosppy` |
| **HeartPy** | Python | Heart rate analysis | `pip install heartpy` |
| **PyECG** | Python | ECG analysis toolkit | `pip install pyecg` |
| **ECGtizer** | Python | Paper ECG digitization | [GitHub](https://github.com/UMMISCO/ecgtizer) |
| **CardioMark** | MATLAB | ECG annotation tool | [GitHub](https://github.com/CardioMark) |

### Visualization and Analysis

| Tool | Purpose | Key Features |
|------|---------|--------------|
| **ECG-Plot** | ECG visualization | Multi-lead plotting, annotations |
| **PlotlyECG** | Interactive plots | Web-based, interactive ECG plots |
| **Matplotlib** | Static plots | Publication-quality figures |
| **Bokeh** | Interactive visualization | Real-time ECG monitoring |

### AI-Powered ECG Analysis Tools

| Tool | Purpose | Key Features | Access |
|------|---------|--------------|--------|
| **DeepECG** | Real-time ECG analysis | Comprehensive measurements, AI-powered | [DeepECG.ai](https://deepecg.ai) |
| **Qaly** | Expert ECG review | Certified experts, 30+ rhythm detection | [Qaly.co](https://www.qaly.co) |
| **HeartKey Rhythm** | FDA-cleared ECG evaluation | Suite of algorithms, wearable device support | [B-Secur](https://www.b-secur.com) |
| **EchoNext** | Structural heart disease detection | ECG + Echocardiogram, 77% accuracy | [PhysioNet](https://physionet.org/content/echonext/) |
| **VARS** | Versatile ECG analysis | Graph-based representation, risk-sensitive | [arXiv](https://arxiv.org/abs/2511.07973) |

### ECG Foundation Models

| Model | Year | Training Data | Parameters | Key Capability | Open Source | Link |
|-------|------|---------------|------------|----------------|-------------|------|
| **ECGFounder** | 2024 | 10.7M ECGs (HEEDB) | - | 150 diagnostic categories, AUROC >0.95 for 80 diagnoses | Yes | [arXiv](https://arxiv.org/abs/2410.04133), [GitHub](https://github.com/PKUDigitalHealth/ECGFounder) |
| **AnyECG** | 2026 | 13.3M ECGs | - | 1,172 conditions, holistic health profiling, future risk prediction | - | [arXiv](https://arxiv.org/abs/2601.10748) |
| **ECG-FM** | 2024 | 1.5M ECGs (MIMIC-IV + PhysioNet) | 90.9M | AF detection AUROC 0.996, open weights | Yes | [arXiv](https://arxiv.org/abs/2408.05178), [GitHub](https://github.com/bowang-lab/ecg-fm) |
| **CardX** | 2025 | 1M+ ECGs | Efficient | ExChanGeAI platform, local fine-tuning | Yes (MIT) | [arXiv](https://arxiv.org/abs/2503.13570) |
| **ECGFM** | 2025 | 1M+ multi-center ECGs | - | Contrastive + generative + diagnostic text generation | - | [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1566253525004361) |

### ECG Language Models

| Model | Year | Task | Key Innovation | Link |
|-------|------|------|----------------|------|
| **ECG-GPT** | 2024 | ECG image interpretation | Vision encoder-decoder, format-independent, validated on 3.8M ECGs | [medRxiv](https://www.medrxiv.org/content/10.1101/2024.02.17.24302976v2) |
| **CAMEL** | 2026 | Cardiac event forecasting | First ELM for forecasting, +7% on ECGBench, +12.4% on ECGForecastBench | [arXiv](https://arxiv.org/abs/2602.15677) |
| **GEM** | 2025 | Grounded ECG understanding | Unifies time series + images + text, NeurIPS 2025, +22.7% explainability | [arXiv](https://arxiv.org/abs/2503.06073), [GitHub](https://github.com/lanxiang1017/gem) |
| **ELF** | 2026 | ECG interpretation | Encoder-free, single projection layer, matches SOTA | [arXiv](https://arxiv.org/abs/2601.18798) |
| **RhythmBERT** | 2026 | Heart disease detection | Self-supervised on latent ECG representations | [arXiv](https://arxiv.org/abs/2602.23060) |

### Machine Learning Frameworks

| Framework | ECG-Specific Features | Popular Models |
|-----------|----------------------|----------------|
| **TensorFlow** | tf.signal for ECG processing | CNN, LSTM, Transformers |
| **PyTorch** | torchaudio for signals | ResNet1D, WaveNet, TCN |
| **scikit-learn** | Classical ML algorithms | SVM, Random Forest, XGBoost |

---

## 📚 Benchmarks & Papers

### Key Survey Papers

| Paper | Year | Citations | Focus |
|-------|------|-----------|--------|
| "A Systematic Review on Foundation Models for Electrocardiogram Analysis" | 2025 | New | Foundation model architectures, pre-training, adaptation |
| "Deep learning and electrocardiography: systematic review" | 2025 | New | 198 publications, comprehensive DL survey |
| "Generalizability of electrocardiographic artificial intelligence" | 2025 | New | ECG-AI generalizability across populations |
| "Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL" | 2021 | 400+ | PTB-XL benchmarking |
| "Automatic diagnosis of the 12-lead ECG using a deep neural network" | 2020 | 800+ | Deep learning methods |
| "ECG arrhythmia classification using a 2-D convolutional neural network" | 2018 | 1000+ | CNN for arrhythmia |

### Recent High-Impact Papers (2024-2026)

| Paper | Year | Focus | Link |
|-------|------|-------|------|
| "CAMEL: An ECG Language Model for Forecasting Cardiac Events" | 2026 | First ELM for cardiac event forecasting | [arXiv](https://arxiv.org/abs/2602.15677) |
| "RhythmBERT: Self-Supervised Language Model for Heart Disease Detection" | 2026 | Self-supervised latent ECG representations | [arXiv](https://arxiv.org/abs/2602.23060) |
| "AnyECG: Evolved ECG Foundation Model for Holistic Health Profiling" | 2026 | 1,172 conditions, future risk prediction | [arXiv](https://arxiv.org/abs/2601.10748) |
| "ELF: Encoder-Free ECG Language Model" | 2026 | Simplified ELM architecture | [arXiv](https://arxiv.org/abs/2601.18798) |
| "Harvard-Emory ECG Database" | 2026 | Largest credentialed ECG database (11.7M ECGs) | [Nature Data](https://www.nature.com/articles/s41597-026-06861-9) |
| "GEM: Empowering MLLM for Grounded ECG Understanding" | 2025 | Multimodal ECG + images + text, NeurIPS 2025 | [arXiv](https://arxiv.org/abs/2503.06073) |
| "OpenECG: Benchmarking ECG Foundation Models with 1.2M Records" | 2025 | Foundation model benchmark, 9 centers | [arXiv](https://arxiv.org/abs/2503.00711) |
| "ExChanGeAI: End-to-End Platform for ECG Analysis and Fine-tuning" | 2025 | Open-source ECG platform + CardX model | [arXiv](https://arxiv.org/abs/2503.13570) |
| "CODE-II: A Large-Scale ECG Dataset with 66 Diagnostic Classes" | 2025 | Large-scale clinical dataset | [arXiv](https://arxiv.org/abs/2511.15632) |
| "VARS: VersAtile and Risk-Sensitive Cardiac Diagnosis" | 2025 | Graph-based ECG representation | [arXiv](https://arxiv.org/abs/2511.07973) |
| "Heartcare Suite: Multimodal Framework for ECG Analysis" | 2025 | Multimodal ECG analysis, HeartcareGPT | [arXiv](https://arxiv.org/abs/2506.05831) |
| "ECGFM: A Foundation Model Trained on Multi-Center Million-ECG Dataset" | 2025 | Contrastive + generative pre-training | [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S1566253525004361) |
| "ECGFounder: An ECG Foundation Model Built on 10M+ Recordings" | 2024 | 150 diagnostic categories, expert-level | [arXiv](https://arxiv.org/abs/2410.04133) |
| "ECG-GPT: AI-Based Automated Interpretation of ECG Images" | 2024 | Vision-based, format-independent | [medRxiv](https://www.medrxiv.org/content/10.1101/2024.02.17.24302976v2) |
| "ECG-FM: An Open Electrocardiogram Foundation Model" | 2024 | Open-weight transformer, 90.9M params | [arXiv](https://arxiv.org/abs/2408.05178) |
| "ECGtizer: Digitizing Paper ECGs with Deep Learning" | 2024 | Paper ECG digitization | [arXiv](https://arxiv.org/abs/2412.12139) |
| "EchoNext: AI-Enhanced ECG for Structural Heart Disease" | 2025 | Structural heart disease detection | [PhysioNet](https://physionet.org/content/echonext/) |

### State-of-the-Art Results

#### PTB-XL Benchmark (Multi-label Classification)
| Method | Year | Macro F1 | AUC |
|--------|------|----------|-----|
| **Transformer** | 2022 | 0.389 | 0.941 |
| **ResNet1D-GN** | 2021 | 0.351 | 0.928 |
| **WaveNet** | 2021 | 0.341 | 0.925 |
| **LSTM** | 2021 | 0.325 | 0.919 |

#### CODE-II Benchmark (66-class Classification)
| Method | Year | Macro F1 | Accuracy |
|--------|------|----------|----------|
| **HeartcareGPT** | 2025 | - | SOTA |
| **VARS** | 2025 | - | Superior performance |
| **Transformer-based** | 2025 | - | High accuracy |

#### MIT-BIH Arrhythmia (5-class)
| Method | Year | Accuracy | Sensitivity |
|--------|------|----------|-------------|
| **CNN-LSTM** | 2023 | 99.3% | 98.7% |
| **ResNet** | 2022 | 99.1% | 98.5% |
| **SVM+Wavelet** | 2019 | 97.8% | 96.2% |

#### Foundation Model Benchmarks
| Method | Year | Key Metric | Scope |
|--------|------|------------|-------|
| **AnyECG** | 2026 | AUROC >0.7 for 306 diseases | 1,172 conditions, 13.3M ECGs |
| **ECGFounder** | 2024 | AUROC >0.95 for 80 diagnoses | 150 categories, 10.7M ECGs |
| **ECG-FM** | 2024 | AUROC 0.996 (AF), 0.929 (low LVEF) | Open-weight, 1.5M ECGs |
| **CAMEL** | 2026 | +12.4% on ECGForecastBench | Cardiac event forecasting |
| **GEM** | 2025 | +22.7% explainability | Grounded multimodal interpretation |

#### Structural Heart Disease Detection
| Method | Year | Accuracy | Dataset |
|--------|------|----------|---------|
| **EchoNext** | 2024 | 77% | EchoNext (vs. 64% cardiologists) |
| **AI-ECG for HCM** | 2024 | High | Cleveland Clinic study |

### Recent Research Trends (2024-2026)

- **Foundation Models**: Large pre-trained models achieving expert-level performance (ECGFounder, AnyECG, ECG-FM, CardX, ECGFM)
- **ECG Language Models**: LLM-based ECG interpretation and report generation (CAMEL, GEM, ELF, RhythmBERT, ECG-GPT)
- **Cardiac Event Forecasting**: Predicting future adverse cardiac outcomes from ECG signals (CAMEL's ECGForecastBench)
- **Grounded/Explainable Interpretation**: Linking diagnoses to measurable ECG parameters (GEM, VARS)
- **Holistic Health Profiling**: ECG-based prediction across 1,000+ conditions including non-cardiac diseases (AnyECG)
- **Self-supervised Learning**: Learning from unlabeled ECG data; BYOL and MAE outperform contrastive approaches (OpenECG)
- **Multi-modal Analysis**: Combining ECG time series, images, and text (GEM, EchoNext, Heartcare Suite)
- **Large-Scale Datasets**: HEEDB (10.6M ECGs), CODE-II (2.7M), MIMIC-IV-ECG (800K), Icentia11k
- **Open-Source Platforms**: Democratizing ECG deep learning for non-experts (ExChanGeAI, ECG-FM)
- **Federated Learning**: Privacy-preserving ECG analysis across institutions
- **Paper ECG Digitization**: Automated recovery of signals from paper records (ECGtizer)
- **Graph-Based Representations**: Novel approaches for heterogeneous ECG signals (VARS)
- **Real-Time Analysis**: AI-powered platforms for clinical decision support (DeepECG, Qaly)
- **FDA-Cleared Tools**: Regulatory-approved AI algorithms for clinical use (HeartKey Rhythm)

---

## 🚀 Quick Start Guide

### 1. Environment Setup
```bash
pip install wfdb pandas numpy matplotlib scipy
pip install torch torchvision  # For deep learning
pip install scikit-learn xgboost  # For traditional ML
```

### 2. Loading PTB-XL Dataset
```python
import wfdb
import pandas as pd
import numpy as np

# Load PTB-XL metadata
Y = pd.read_csv('ptbxl_database.csv', index_col='ecg_id')
X = np.array([wfdb.rdsamp(f'records500/{row.filename_lr}')[0] 
              for _, row in Y.iterrows()])
```

### 3. Loading MIT-BIH Dataset
```python
import wfdb

# Load a single record
record = wfdb.rdrecord('mitdb/100')
annotation = wfdb.rdann('mitdb/100', 'atr')

signals = record.p_signal
labels = annotation.symbol
```

### 4. Loading CODE-II Dataset (2025)
```python
# CODE-II dataset access instructions
# See: https://arxiv.org/abs/2511.15632
# Dataset contains 2.7M ECGs with 66 diagnostic classes
# Access through official CODE-II repository
```

### 5. Basic Preprocessing
```python
from scipy import signal

def preprocess_ecg(ecg_signal, fs=500):
    # Bandpass filter (0.5-40 Hz)
    b, a = signal.butter(2, [0.5, 40], btype='band', fs=fs)
    filtered = signal.filtfilt(b, a, ecg_signal)
    
    # Normalize
    normalized = (filtered - np.mean(filtered)) / np.std(filtered)
    return normalized
```

---

## 📖 Dataset Usage Guidelines

### Citation Requirements

When using these datasets, please cite appropriately:

**PTB-XL:**
```
Wagner, P., Strodthoff, N., Bousseljot, R. D., Kreiseler, D., Lunze, F. I., Samek, W., & Schaeffter, T. (2020). 
PTB-XL, a large publicly available electrocardiography dataset. Scientific Data, 7(1), 1-15.
```

**MIT-BIH:**
```
Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. 
IEEE Eng in Med and Biol 20(3):45-50 (May-June 2001).
```

**CODE-II:**
```
[Citation information to be added - see arXiv:2511.15632]
```

**Icentia11k:**
```
[Citation information to be added - see PhysioNet]
```

**HEEDB:**
```
Reyna, M.A., Deepanshi, Weigle, J., et al. (2026).
The Harvard-Emory ECG Database. Scientific Data.
```

**MIMIC-IV-ECG:**
```
Gow, B., Pollard, T., Nathanson, L.A., Johnson, A., Moody, B., Fernandes, C., et al. (2023).
MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset. PhysioNet.
```

**EchoNext:**
```
Elias, P., & Finer, J. (2026). EchoNext: A Dataset for Detecting Echocardiogram-Confirmed
Structural Heart Disease from ECGs (version 1.1.1). PhysioNet. https://doi.org/10.13026/7cfw-d091
```

### Ethical Considerations

- **Privacy**: All datasets are anonymized, but follow institutional guidelines
- **Clinical Use**: These datasets are for research only, not clinical diagnosis
- **Bias**: Be aware of demographic and geographic biases in datasets
- **Validation**: Always validate models on independent test sets

### Data Preprocessing Best Practices

1. **Filtering**: Apply appropriate bandpass filters (typically 0.5-40 Hz)
2. **Normalization**: Standardize signals for consistent model training
3. **Segmentation**: Use appropriate window sizes (typically 2.5-10 seconds)
4. **Augmentation**: Consider data augmentation for small datasets
5. **Quality Control**: Remove noisy or corrupted recordings

---

## 🤝 Contributing

We welcome contributions to this repository! Here's how you can help:

### Adding New Datasets
1. Fork this repository
2. Add dataset information to the appropriate table
3. Include proper citations and links
4. Verify all information is accurate
5. Submit a pull request

### Required Information for New Datasets
- Dataset name and year
- Number of records and patients
- Data format and specifications
- Access requirements and licensing
- Official links and citations
- Any special features or limitations

### Updating Existing Information
- Correction of errors
- Addition of new papers or benchmarks
- Updates to access links
- Performance improvements

### Guidelines
- Verify all links are working
- Include proper citations
- Use consistent formatting
- Provide accurate technical specifications

---

## 🏷️ Tags and Keywords

`ecg-datasets` `electrocardiogram` `cardiology` `machine-learning` `deep-learning` `foundation-models` `ecg-language-models` `arrhythmia` `heart-rhythm` `physionet` `clinical-data` `medical-ai` `signal-processing` `healthcare` `biomedical-engineering` `cardiac-monitoring` `ecg-classification` `heart-disease` `medical-datasets` `public-health` `cardiovascular` `wearable-devices`

---

## 📄 License

This repository is licensed under the MIT License. However, individual datasets may have their own licenses - please check each dataset's specific licensing terms before use.

---

## 📞 Contact & Support

- **Issues**: [GitHub Issues](https://github.com/aaekay/ecg-datasets/issues)
- **Discussions**: [GitHub Discussions — not enabled](https://github.com/aaekay/ecg-datasets/discussions)

---

## ⭐ Star History

If you find this repository useful, please consider giving it a star! 

<a href="https://www.star-history.com/?type=date&repos=aaekay%2Fecg-datasets">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=aaekay/ecg-datasets&type=date&theme=dark&legend=top-left&sealed_token=rDsgtMpETaOoQ6vLEipjuuwujkuRqchB8KYPhjuXHCQyKmkoNRSFUYzyk1xZRje4snMiEXI-tkkjQRyneJe5qiU1yOGALq8j_eaZxFuXOUEJAtope23OkrUzkyXP7wGxH3P-R3WjnBwEn30Z4xr4XtoZnlbHFA8Az_UyjDYi7c3rGgjzydJVDWBgP03g" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=aaekay/ecg-datasets&type=date&legend=top-left&sealed_token=rDsgtMpETaOoQ6vLEipjuuwujkuRqchB8KYPhjuXHCQyKmkoNRSFUYzyk1xZRje4snMiEXI-tkkjQRyneJe5qiU1yOGALq8j_eaZxFuXOUEJAtope23OkrUzkyXP7wGxH3P-R3WjnBwEn30Z4xr4XtoZnlbHFA8Az_UyjDYi7c3rGgjzydJVDWBgP03g" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=aaekay/ecg-datasets&type=date&legend=top-left&sealed_token=rDsgtMpETaOoQ6vLEipjuuwujkuRqchB8KYPhjuXHCQyKmkoNRSFUYzyk1xZRje4snMiEXI-tkkjQRyneJe5qiU1yOGALq8j_eaZxFuXOUEJAtope23OkrUzkyXP7wGxH3P-R3WjnBwEn30Z4xr4XtoZnlbHFA8Az_UyjDYi7c3rGgjzydJVDWBgP03g" />
 </picture>
</a>

**Last Updated**: November 2026 | **Total Datasets**: 130+ | **Total Records**: 20,000,000+
