# Fault-Evidence-Preserving Thermal Anomaly Detection in Photovoltaic (PV) Solar Panels

**Student:** Moustafa Mahmoud  
**Student ID:** `240102542`  
**Course:** CET351 – Machine Learning (Individual Project)  
**Supervisor:** Dr. Ashraf Adel Mohamed  
**Institution:** ElSewedy University of Technology (SUT)  

---

## 1. Project Overview
Low-resolution infrared (IR) thermal imagery ($40 \times 24$ pixels) used in photovoltaic (PV) inspection can obscure localized cell hotspots and defect boundaries. This project implements an end-to-end Machine Learning pipeline to detect PV thermal faults while preserving diagnostic thermal evidence across three image preprocessing pipelines:
1. **Native Resolution (`40x24`)**: Raw grayscale normalized thermal intensity array.
2. **Bicubic Upscaled (`48x80`)**: Spatial upscaling via Bicubic interpolation.
3. **Sharpened Upscaled (`48x80` + Unsharp Mask)**: Bicubic upscaling followed by `UnsharpMask(radius=1, percent=120)` to sharpen cell-level hotspot edges before extracting 6 domain-engineered thermal contrast and gradient features (`mean_val`, `std_val`, `peak_contrast`, `p95_contrast`, `hotspot_area`, `edge_sharpness`).

Three model families—**Logistic Regression**, **Random Forest**, and a **Deep Learning Multi-Layer Perceptron (MLP)**—are benchmarked across all three image versions.

---

## 2. Dataset Information
* **Dataset:** RaptorMaps Infrared Solar Modules (`InfraredSolarModules`)
* **Official Repository Link:** [https://github.com/RaptorMaps/InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules)
* **Size & Balance:** 20,000 infrared module images ($40 \times 24$ resolution), balanced into **10,000 Healthy (`No-Anomaly`, label `0`)** and **10,000 Faulty (11 anomaly classes, label `1`)**.
* **Split Strategy:** Stratified 80/20 train-test split (`16,000` training images / `4,000` testing images, `random_state=42`).

---

## 3. Repository & Folder Structure
```text
240102542_MoustafaMahmoud_ML_Project/
├── app/
│   ├── main.py                         # FastAPI REST API (/health, /predict, /docs)
│   └── app.py                          # Gradio Web UI (auto-starts FastAPI + Web Interface)
├── codes/
│   └── solar_fault_detection.ipynb     # End-to-end EDA, feature extraction, training & evaluation
├── models/
│   └── solar_fault_rf_model.joblib     # Saved Random Forest model artifact (n_estimators=200)
├── evidence_screenshots/               # Screenshots of /docs, Gradio UI, and comparison plots
├── report.pdf                          # Complete Project Technical Report (Max 10 pages)
├── slides.pdf                          # Presentation Slide Deck (Max 8 slides)
├── requirements.txt                    # Python package dependencies
└── README.md                           # Project overview, setup, and run instructions