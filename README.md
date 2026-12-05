<div align="center">

# 👁️ Eye Detector

### Real-time eye-state detection & drowsiness alert system

Detects whether your eyes are **open or closed** from a webcam stream and raises a **visual + audible alarm** when they stay closed for too long.

![Python](https://img.shields.io/badge/Python-3.9--3.12-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-00A6A6)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

</div>

---

## 📌 Overview

Driver drowsiness is a major cause of road accidents. One simple, measurable symptom is **eyes remaining closed for longer than a normal blink**.

**Eye Detector** is an end-to-end machine-learning project that:

1. captures frames from a **webcam**,
2. locates the face and eyes with **MediaPipe Face Mesh**,
3. classifies each eye as **open / closed** using a hybrid of a geometric measure (**EAR**) and a trained **CNN**,
4. triggers a **red warning banner and a beep** if the eyes stay closed for a configurable time (default: **1 second**).

The learning task is **supervised binary classification** (`Closed = 0`, `Open = 1`). Five classical and deep-learning models were trained and compared, and the best one is saved and reused in the live detector.

---

## ✨ Features

- 🎥 **Real-time webcam detection** with live overlay (green box = open, red box = closed)
- 🧠 **Five models compared** – Logistic Regression, Random Forest, SVM (RBF), MLP, CNN
- 📐 **Hybrid decision rule** – fast EAR for clear cases, CNN only for the ambiguous zone
- 🚨 **Drowsiness alarm** – red banner + non-blocking beep (separate thread, no frame drops)
- ⏱️ **Blink-safe logic** – a consecutive-closed-frames counter ignores normal blinks
- 📊 **Full evaluation** – confusion matrix, classification report, error analysis, drowsiness timeline
- 📓 **Fully documented notebook** with the math behind every model and metric

---

## 🏗️ System Architecture

```
Eye Detector System
├── A. Training Phase (offline)
│   ├── Dataset: open-closed-eyes-dataset (train / val / test)
│   ├── Preprocessing: Grayscale → Resize 90×90 → Normalize [0, 1]
│   ├── Candidate models: LogReg · Random Forest · SVM (RBF) · MLP · CNN
│   ├── Model selection (on val): Closed Recall → Closed F1 → Balanced Accuracy
│   └── Saved artifacts: eye_cnn_model.keras · eye_model.joblib
│
└── B. Detection Phase (real time)
    ├── 1. Input ............ Webcam, frame by frame
    ├── 2. Eye localization . MediaPipe Face Mesh (6 landmarks per eye)
    ├── 3. Eye state ........ EAR ≤ 0.20 → Closed
    │                         EAR ≥ 0.25 → Open
    │                         0.20 < EAR < 0.25 → ask the CNN (p ≥ 0.5 → Open)
    ├── 4. Drowsiness logic . Frame is "closed" if at least one eye is closed;
    │                         consecutive closed frames ≥ threshold → drowsy
    └── 5. Output ........... Red warning banner + beep
```

### Eye Aspect Ratio (EAR)

For the six landmarks `P1…P6` of each eye (Soukupová & Čech, 2016):

```
        ‖P2 − P6‖ + ‖P3 − P5‖
EAR = ─────────────────────────
              2 · ‖P1 − P4‖
```

EAR is large when the eye is open and approaches zero when it closes.

### Drowsiness rule

```
alert_frames = max(1, round(alert_seconds × FPS))

counter_t = counter_{t-1} + 1   if frame is "closed"
            0                   otherwise

drowsy_t  = counter_t ≥ alert_frames
```

---

## 📂 Dataset

**[Open/Closed Eyes Dataset](https://www.kaggle.com/datasets/sehriyarmemmedli/open-closed-eyes-dataset)** by `sehriyarmemmedli` on Kaggle.

| Split | Per-class cap | Total images | Closed | Open |
|-------|---------------|-------------:|-------:|-----:|
| Train | 2000 | 4000 | 2000 | 2000 |
| Val   | 800  | 1600 | 800  | 800  |
| Test  | none | 6991 | 1666 | 5325 |

> Train and validation sets are **balanced**; the test set is **imbalanced** (~24% closed / ~76% open), which matters when interpreting precision.

The dataset is **not included** in this repository. Download it and place it as shown in [Project Structure](#-project-structure).

---

## 📈 Results

### Model comparison (validation set, 1600 images)

| Model | Accuracy | Closed Recall | Closed F1 | Training time |
|-------|---------:|--------------:|----------:|--------------:|
| Logistic Regression | 0.8881 | 0.9150 | 0.8911 | 5.1 s |
| Random Forest | 0.9144 | 0.9000 | 0.9131 | 3.3 s |
| SVM (RBF) | 0.9231 | 0.9350 | 0.9240 | 19.4 s |
| Neural Network (MLP) | 0.9025 | 0.9000 | 0.9023 | 54.3 s |
| **CNN** 🏆 | **0.9294** | **0.9475** | **0.9306** | 31.7 s |

**Closed Recall** is the primary selection metric: in a drowsiness system the most dangerous error is classifying a closed eye as open (no alarm raised).

### Final evaluation of the CNN (test set, 6991 images)

| Metric | Value |
|--------|------:|
| Accuracy | **0.9296** |
| Closed Recall | **0.9532** |
| Closed Precision | 0.79 |
| Closed F1 | 0.8659 |
| Open Precision / Recall | 0.98 / 0.92 |

The CNN catches about **95% of closed eyes**. The lower closed-class precision is mostly due to the imbalanced test set; the consecutive-frame counter in the live detector filters out many single-frame false alarms.

> Numbers come from a single saved run. TensorFlow training is stochastic (no fixed seed), so small differences after re-running are expected.

### CNN architecture

```
Input (90×90×1)
→ Conv2D(16) + MaxPool → Conv2D(32) + MaxPool → Conv2D(64) + MaxPool
→ Flatten → Dense(64, ReLU) → Dropout(0.3) → Dense(1, Sigmoid)
```

Optimizer: Adam · Loss: binary cross-entropy · Class weights: inverse frequency.

---

## 📁 Project Structure

```
eye-detector/
├── Eye_Detector.ipynb              # Main documented notebook (training → live detection)
├── README.md
├── data/
│   └── open-closed-eyes-dataset/   # Download from Kaggle (not tracked)
│       ├── train/
│       ├── val/
│       └── test/
├── eye_cnn_model.keras             # Generated – trained CNN
├── eye_model.joblib                # Generated – model bundle used by the detector
└── webcam_out.mp4                  # Generated – recorded output (optional)
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.9 – 3.12**
- A working **webcam**
- Windows is recommended (the beep uses `winsound`; on other systems the detector runs without sound)

### 1. Clone the repository

```bash
git clone https://github.com/Arshia-Rezazadeh/eye-detector.git
cd eye-detector
```

### 2. Install dependencies

```bash
pip install "numpy<2" "mediapipe==0.10.21" tensorflow==2.18.1 keras==3.8.0 protobuf==4.25.9
pip install opencv-python scikit-learn matplotlib joblib jupyter
```

> ⚠️ **Version note:** `mediapipe` must be **exactly `0.10.21`** and `numpy` must be **below 2**. Newer MediaPipe releases removed `mp.solutions`, which Face Mesh depends on. Restart the kernel after installing.

### 3. Download the dataset

Download [open-closed-eyes-dataset](https://www.kaggle.com/datasets/sehriyarmemmedli/open-closed-eyes-dataset) and extract it to:

```
data/open-closed-eyes-dataset/
```

### 4. Run the notebook

```bash
jupyter notebook Eye_Detector.ipynb
```

Run the cells from top to bottom. The notebook will train the models, save `eye_cnn_model.keras` and `eye_model.joblib`, and then let you start the live detector.

---

## 🎮 Usage

The live detector is configured by a few constants in the webcam section of the notebook:

| Constant | Default | Description |
|----------|--------:|-------------|
| `SOURCE` | `0` | Webcam index (`0` = system default camera) |
| `ALERT_SECONDS` | `1.0` | Seconds of continuously closed eyes before the alarm |
| `SAVE_OUTPUT` | `True` | Save the annotated stream to `webcam_out.mp4` |
| `MAX_WIDTH` | `640` | Frames wider than this are downscaled for speed |
| `SHOW_WINDOW` | `True` | Show the live preview window |
| `BEEP_ALERT` | `True` | Play the beep alarm (Windows only) |

- Press **`q`** in the preview window to stop.
- **Green** boxes = eyes open · **Red** boxes = eyes closed.
- When the eyes stay closed for `ALERT_SECONDS`, a red banner **"WARNING: EYES CLOSED! WAKE UP!"** appears and a beep plays every 0.5 s.

At the end of a session the program prints the number of processed frames, the count of each state, and the number of alerts. A timeline plot of the session is available in the following notebook cell.

---

## ⚠️ Limitations

- Only the **selected model (CNN)** was evaluated on the test set; the other models were compared on validation only.
- The CNN–SVM gap on validation is small and was measured in **one run**; repeating with multiple seeds or cross-validation would give firmer conclusions.
- The validation set is used both for model selection and as `validation_data` while training the CNN, so the test set is the only fully unbiased estimate.
- EAR thresholds (`0.20` / `0.25`) are **fixed** and may need tuning for different people, head poses and cameras.
- Dataset images look different from MediaPipe's webcam crops, so **real-world accuracy may differ** from test accuracy.
- Drowsiness is inferred **only from eye closure** – yawning and head nodding are not considered.
- A frame counts as "closed" if **at least one** eye is closed, so a one-eyed wink may be treated as closed.

---

## 🔮 Future Work

- Per-user EAR **calibration**
- Add **yawning** and **head-pose** cues
- Repeat experiments with multiple seeds / **cross-validation**
- Train on crops produced by MediaPipe to reduce the dataset-vs-webcam gap
- Export the model to **TFLite / ONNX** for embedded devices

---

## 🛠️ Tech Stack

| Area | Tools |
|------|-------|
| Language | Python |
| Computer vision | OpenCV, MediaPipe Face Mesh |
| Machine learning | scikit-learn, TensorFlow / Keras |
| Data & plots | NumPy, Matplotlib |
| Persistence | joblib, `.keras` |
| Environment | Jupyter Notebook, PyCharm |

---

## 📚 References

- T. Soukupová and J. Čech, *"Real-Time Eye Blink Detection using Facial Landmarks"*, 21st Computer Vision Winter Workshop, 2016.
- [MediaPipe Face Mesh](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) – Google.
- [Open/Closed Eyes Dataset](https://www.kaggle.com/datasets/sehriyarmemmedli/open-closed-eyes-dataset) – Kaggle.

---

## 👥 Authors

- **Arshia Rezazadeh** – [@Arshia-Rezazadeh](https://github.com/Arshia-Rezazadeh)
- **Kasra Abdi** – [@Kasraabdi](https://github.com/Kasraabdi)

Designed and built together as equal co-authors for a Machine Learning course project.

---

<div align="center">

⭐ If you find this project useful, consider giving it a star!

</div>
