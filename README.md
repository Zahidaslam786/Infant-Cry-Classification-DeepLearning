# CryTrack: Core Audio Inference & Deep Learning Engine

This repository contains the standalone primary research and production-grade modeling notebook (`.ipynb`) for **CryTrack**—an intelligent infant vocalization distress classification system. 

This specific configuration represents **Phase 4 (Acoustic Processing & Model Optimization)**, transitioning raw acoustic data streams into noise-invariant, deterministic target confidence intervals.

---

## 🧠 Phase 4 Engineering: Core Technique & Advanced Approach

The entire architecture is contained within the structural notebook pipeline, moving systematically from raw audio signal processing to mathematical inference constraints:

<img width="410" height="436" alt="image" src="https://github.com/user-attachments/assets/8119045a-5842-4535-8741-2d68d278755b" />

### 1. Advanced Digital Signal Processing (DSP) Pipeline
To reliably process unstructured audio waveforms, the notebook implements an explicit audio ingestion pipeline that avoids unstable raw amplitude arrays:
* **Framing and Windowing:** Audio streams are chunked into $25\,\text{ms}$ frames with a $10\,\text{ms}$ hop length to capture sudden acoustic transitions. A Hanning window function is applied to eliminate spectral leakage at frame boundaries:

$$w(n) = 0.5 \left(1 - \cos\left(\frac{2\pi n}{N-1}\right)\right)$$

* **Log-Mel Scale Transformation:** Short-Time Fourier Transform (STFT) matrix outputs are passed through a non-linear Mel-filterbank layer. This maps physical linear frequencies (Hz) into the subjective human auditory **Mel Scale**, concentrating feature extraction on vocal tract inflections:

$$M(f) = 1127 \ln\left(1 + \frac{f}{700}\right)$$

The resulting matrices are transformed into log-mel spectrograms, exposing high-dimensional spatial patterns directly to the network.

### 2. Frequency Isolation & Spatial Noise Suppression
Real-world deployments include heavy environmental noise (e.g., household ceiling fans, white noise, ambient cross-talk). To ensure robustness, we designed a custom **1D-Convolutional Neural Network (1D-CNN)** architecture in PyTorch optimized for specific boundary tracking:
* **Targeted Vocal Feature Extraction:** Convolutional kernels are parameterized to isolate frequencies inside the strict fundamental vocal bands ($F_0$) of an infant cry ($350\,\text{Hz}$ to $600\,\text{Hz}$).
* **Active Noise Attenuation:** Strides and max-pooling configurations systematically filter out irrelevant lower-frequency noises (such as background domestic hums below $200\,\text{Hz}$) within the early network layers, enforcing structural noise invariance.

### 3. Inference Optimization & Mathematical Density Mapping
To convert continuous raw network outputs ($z$) into predictable, deployable classifications, the notebook's final layer executes a **Softmax Distribution Function**:

$$P(y = c \mid \mathbf{x}) = \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}}$$

This generates a strict probability distribution map (where $\sum P = 1.0$) across categorical boundaries (Hunger, Pain, Tiredness), optimizing the execution path for real-time inference requests.

---

## 🛠️ Tech Stack & Dependencies
The notebook runs entirely on the following machine learning primitives:
* **Core Framework:** PyTorch
* **Audio Engineering:** Librosa
* **Data Manipulation:** NumPy, Pandas
* **Visualization:** Matplotlib

---

## 🤝 Project Context & Supervision
This core engine was developed as part of the Final Year Project curriculum at **FAST-NUCES**.

* **Lead AI Engineer:** Muhammad Zahid Aslam
* **Project Supervisor:** Mr. Saqib Ameer
