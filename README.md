# Ice Skating Analysis

![Banner](assets/banner.png)

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Latest-green.svg)](https://opencv.org/)
[![Mediapipe](https://img.shields.io/badge/Mediapipe-Latest-orange.svg)](https://mediapipe.dev/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Latest-blueviolet.svg)](https://matplotlib.org/)
![Made with Love](https://img.shields.io/badge/Made%20with-%E2%9D%A4-lightpink)
[![By HeleenaRobert](https://img.shields.io/badge/By-HeleenaRobert-purple?logo=github)](https://github.com/HeleenaRobert)

---

## 🏒 Overview

Ice Skating Analysis is a computer vision toolkit that uses **MediaPipe Pose** and **OpenCV** to analyze skating posture, balance, and movement.  
It offers **four analysis levels**: from simple single-leg tracking to advanced full-body analysis with live HUD overlays and angle history plots.  
Ideal for coaches, athletes, or enthusiasts wanting to evaluate **leg extension, torso lean, and upper body form** during practice or performance videos.  
Simply add your skating video and choose your analysis mode to generate annotated videos and performance metrics.

---

## ✨ Features

- **Single Leg Mode**: Basic glide/posture tracking with hip-knee-ankle angles.
- **Dual Leg Mode**: Tracks symmetry and balance by analyzing both legs.
- **Full Body Mode**: Adds arms (shoulder-elbow-wrist) for jump/spin posture.
- **Pro Mode**: Advanced HUD with live angle graph overlay and full angle history plots.

---

## 📂 Folder Structure

```Structure
ice-skating-analysis/
│
├── skate_single_leg.py
├── skate_dual_leg.py
├── skate_full_body.py
├── skate_pro.py
│
├── utils/
│   ├── utils_single_leg.py
│   ├── utils_dual_leg.py
│   ├── utils_full_body.py
│   ├── utils_pro.py
│   └── video_utils.py
│
├── input/
│   └── sample_skating_video.mp4
│
├── output/
│   ├── sample_skating_video_single_leg.mp4
│   ├── sample_skating_video_dual_leg.mp4
│   ├── sample_skating_video_full_body.mp4
│   ├── sample_skating_video_pro.mp4
│   └── angle_history_pro.png
│
├── assets/
│   ├── banner.png
│   ├── sample_single_leg.png
│   ├── sample_dual_leg.png
│   ├── sample_full_body.png
│   ├── sample_pro.png
│   └── angle_history_pro.png
│
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🖼 Visual Outputs

### 📌 Screenshots

| Single Leg | Dual Leg |
|------------|-----------|
| ![Single Leg](assets/sample_single_leg.png) | ![Dual Leg](assets/sample_dual_leg.png) |

| Full Body | Pro HUD |
|-----------|---------|
| ![Full Body](assets/sample_full_body.png) | ![Pro HUD](assets/sample_pro.png) |

---

### 📊 Pro Angle History

![Angle History](assets/angle_history_pro.png)

---

## 🚀 How It Works

1. Load a skating video in `input/`.
2. Choose analysis level: Single, Dual, Full Body, or Pro.
3. Outputs annotated video and (for Pro) angle history plot in `output/`.

---

## 🎥 Demo Videos

Full-length skating analysis demo videos are available in the [Releases](https://github.com/HeleenaRobert/ice-skating-analysis/releases) section.

---

## 🔧 Installation

```bash
git clone https://github.com/HeleenaRobert/ice-skating-analysis.git
cd ice-skating-analysis
pip install -r requirements.txt
```

---

## ▶️ Usage

- **Single Leg:**

  ```bash
  python skate_single_leg.py
  ```

- **Dual Leg:**

  ```bash
  python skate_dual_leg.py
  ```

- **Full Body:**

  ```bash
  python skate_full_body.py
  ```

- **Pro (HUD + History):**

  ```bash
  python skate_pro.py
  ```

---

## 📌 Notes

- Replace the input video in `input/` for your own skating footage.
- Pro mode will generate a separate angle history plot in `output/`.
- Videos auto-save with descriptive suffixes (`_single_leg`, `_dual_leg`, etc.).

---

## 🛠 Technologies Used

- [Python 3.8+](https://www.python.org/)
- [OpenCV](https://opencv.org/)
- [MediaPipe Pose](https://mediapipe.dev/solutions/pose.html)
- [NumPy](https://numpy.org/)
- [Matplotlib](https://matplotlib.org/)

---

## 📝 License

This project is licensed under the [MIT License](LICENSE).

---

## 👩‍💻 Author

**Heleena Robert**  
[GitHub](https://github.com/HeleenaRobert)
