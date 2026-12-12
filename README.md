[200~# Fault-Evidence-Preserving Learning for Low-Resolution Photovoltaic Thermal Inspection

**Student:** Moustafa Mahmoud  
**Student ID:** 240102542  
**Course:** CET351 – Machine Learning (Individual Project – Phase I)  
**Supervisor:** Dr. Ashraf Adel Mohamed  
**Institution:** ElSewedy University of Technology (SUT)

---

## 1. Project Overview
Low-cost thermal cameras used in drone and edge photovoltaic (PV) inspections (such as the Melexis MLX90640 sensor at $32 \times 24$ resolution) suffer from severe spatial blurring that obscures small cell-level faults. Inspired by neural upscaling technologies such as NVIDIA DLSS and generative super-resolution (ESRGAN), this project investigates **fault-evidence-preserving enhancement and detection**—ensuring that spatial upscaling sharpens thermal anomalies without hallucinating false hotspots or erasing genuine localized defects.

---

## 2. Datasets & Access Links
1. **Primary High-Resolution Reference Dataset (Access Pending):**  
   * **Name:** UNIVPM VRAI *Photovoltaic Thermal Images Dataset*  
   * **Portal Link:** [https://vrai.dii.univpm.it/content/photovoltaic-thermal-images-dataset](https://vrai.dii.univpm.it/content/photovoltaic-thermal-images-dataset)  
   * **Status:** Official access request sent from SUT university email to `vrai@dii.univpm.it` (CC: Dr. Ashraf Adel Mohamed) due to portal connection timeout (`ERR_CONNECTION_REFUSED`).
2. **Primary Open-Access Low-Resolution Sensor Dataset (Used in Phase I):**  
   * **Name:** 2026 Mendeley *MLX90640BAB* Thermal PV Hotspot Dataset (Version 3)  
   * **Dataset Link:** [https://data.mendeley.com/datasets/zn4gr8vyx3/3](https://data.mendeley.com/datasets/zn4gr8vyx3/3) (DOI: `10.17632/zn4gr8vyx3.3`)  
   * **Status:** Downloaded and audited (5,000 YOLO-formatted images derived from a $32 \times 24$ thermal sensor with single-class hotspot annotations).
3. **Supervisor-Approved Low-Resolution Classification Backup:**  
   * **Name:** RaptorMaps *InfraredSolarModules* Repository  
   * **GitHub Link:** [https://github.com/RaptorMaps/InfraredSolarModules](https://github.com/RaptorMaps/InfraredSolarModules)  
   * **Status:** Verified open-access repository (20,000 infrared module images at $24 \times 40$ pixels across 12 classes including `No-Anomaly`, planned for Phase II class-balance validation).

---

## 3. Phase I Repository Contents
* **`README.md`** — Project overview, dataset links, submission structure, and reproduction guide.
* **`Data Access Summary.pdf`** — Documentation of the UNIVPM VRAI server timeout (`ERR_CONNECTION_REFUSED`), formal academic access request to `vrai@dii.univpm.it`, full audit of the open-access 2026 Mendeley MLX90640BAB dataset (`doi:10.17632/zn4gr8vyx3.3`), and review of the approved `RaptorMaps/InfraredSolarModules` backup.
* **`Proposal and Methodology.pdf`** — Updated problem definition, literature comparison against conventional and task-driven super-resolution, dataset role separation, and Phase I vs. Phase II experimental roadmap.
* **`Phase 1 Progress Report.pdf`** — Summary of completed Phase I milestones, executed baseline findings (severe class imbalance and whole-image PCA false-alarm diagnosis), and planned Phase II experiments.
* **`Phase1_PCA_Baseline.ipynb`** — Executed Jupyter Notebook containing dataset inspection, $32 \times 24$ downsampling, PCA dimensionality reduction ($768 \rightarrow 20$ components), and Random Forest, Decision Tree, and KNN baseline evaluations with saved outputs and plots.
* **`Phase1_Sequential_Check.ipynb`** — Supporting notebook verifying sequential data loading and preprocessing checks.
* **`evidence_screenshots/`** — Timestamped screenshots documenting the `vrai.dii.univpm.it` connection error and the sent university access request email (`vrai@dii.univpm.it`, CC: Dr. Ashraf Adel Mohamed).

---

## 4. Dataset Note & Reproduction
To keep this repository lightweight, the raw external dataset archive (`hotspot_dataset_yolo`, ~3.9 GB) is excluded from GitHub upload via `.gitignore`. All notebook outputs, metrics, and visualizations are saved directly inside `Phase1_PCA_Baseline.ipynb`.

To re-run the notebook locally:
1. Download Version 3 of the open-access Mendeley dataset from [https://data.mendeley.com/datasets/zn4gr8vyx3/3](https://data.mendeley.com/datasets/zn4gr8vyx3/3).
2. Place `hotspot_dataset_yolo/` and `hotspot_raw_samples/` in the same directory as `Phase1_PCA_Baseline.ipynb`.
3. Install dependencies (`numpy`, `pandas`, `pillow`, `matplotlib`, `scikit-learn`) and run all cells sequentially.
