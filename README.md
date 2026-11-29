# PhytoScan

Botanical leaf health and early blight detection web application built with PyTorch, OpenCV, and Streamlit. PhytoScan segments uploaded or camera-captured leaf images, verifies whether the specimen belongs to Potato or Tomato using learned feature prototypes, classifies leaf health status, and highlights key regions with Grad-CAM attention heatmaps.

---

## Key Features

- **Automated Leaf Segmentation:** Isolates the leaf foreground from complex backgrounds using an OpenCV pipeline combining RGB green dominance, HSV saturation thresholding (Otsu), Canny edge detection, and morphological cleanup.
- **Out-of-Distribution Plant Rejection:** Compares 256-dimensional `PhytoCNN` feature embeddings against saved class prototypes (`class_prototypes.pt`) alongside prediction margin checks to reject non-potato/non-tomato leaves (such as rose or ornamental leaves).
- **4-Class Disease Classification:** Identifies:
  - `Potato - Early Blight`
  - `Potato - Healthy`
  - `Tomato - Early Blight`
  - `Tomato - Healthy`
- **Visual Explainability (Grad-CAM):** Generates a real-time focus heatmap overlaid on the segmented 224x224 leaf input to show which spots and leaf structures drove the prediction.
- **Single-Screen Botanical Dashboard:** Displays the original photo, binary mask, model input, attention heatmap, diagnosis banner, actionable plant care steps, class probability bars, test evaluation metrics, and downloadable JSON diagnostic reports without vertical scrolling.

---

## Model Architecture & Performance

PhytoScan uses **PhytoCNN**, a custom 10-layer convolutional neural network (`2,354,916` parameters) trained on segmented 224x224 leaf images from the PlantVillage dataset.

| Metric | Overall Score |
| :--- | :---: |
| **Accuracy** | 99.20% |
| **Precision** | 99.30% |
| **Recall** | 99.25% |
| **F1 Score** | 99.27% |

### Per-Class Test Performance

| Class | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: |
| **Potato - Early Blight** | 99.49% | 98.00% | 98.74% |
| **Potato - Healthy** | 100.00% | 100.00% | 100.00% |
| **Tomato - Early Blight** | 98.02% | 99.00% | 98.51% |
| **Tomato - Healthy** | 99.69% | 100.00% | 99.84% |

---

## Project Structure

```text
PhytoScan/
├── app.py                      # Main Streamlit application and UI
├── best_model_segmented.pth    # Trained PhytoCNN model weights
├── class_prototypes.pt         # Normalized 256-dim class feature prototypes
├── model_metrics.json          # Saved test-set evaluation metrics
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## Installation & Local Setup

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Joyanto2039/PhytoScan.git](https://github.com/Joyanto2039/PhytoScan.git)
   cd PhytoScan
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install streamlit torch torchvision opencv-python-headless numpy pillow
   ```

4. **Run the application:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## Usage Guide

1. Select **Upload Photo** or **Use Camera** in the left sidebar and provide a clear single-leaf image on a plain background.
2. Adjust **Confidence Limit** or **Leaf Match Limit (Potato/Tomato)** in the sidebar settings if testing under unusual lighting conditions.
3. Inspect the segmented leaf cutout, Grad-CAM heatmap, diagnosis card, recommended care steps, and class probability breakdown, or download the full scan result as a JSON file under **Details & JSON**.

---

## Author

**Joyanto Debnath**  
Department of Computer Science and Engineering  
North Western University, Khulna, Bangladesh
