# Smart City Planning Using GIS and Machine Learning

## GIS Lab Project — MTAIPC27L Laboratory-III Elective Courses

---

## Project Overview

This project implements a **Smart City Planning** analysis using Geographic Information Systems (GIS) and Machine Learning (ML). It evaluates **urban service accessibility** across a city by computing an **Urban Accessibility Index (UAI)** based on proximity to essential services like hospitals, schools, parks, police stations, and public transport.

### Key Features
- **Automated data collection** from OpenStreetMap
- **Spatial grid analysis** with distance and density features
- **Multi-Criteria Decision Analysis (MCDA)** with weighted scoring
- **ML-based classification** (Random Forest, XGBoost, Gradient Boosting)
- **ML-based regression** for UAI prediction
- **Interactive web maps** using Folium
- **What-if simulation** for new facility placement
- **Google Earth Engine** integration for satellite LULC analysis

---

## Project Structure

```
Smart-City-GIS-Project/
├── data/
│   ├── raw/                    # Downloaded OSM data
│   ├── processed/              # Processed feature grids
│   └── shapefiles/             # Additional vector data
├── notebooks/
│   └── gee_landuse.py          # Google Earth Engine LULC script
├── src/
│   ├── __init__.py             # Package initializer
│   ├── data_loader.py          # Data collection from OSM
│   ├── preprocessing.py        # Grid creation & feature engineering
│   ├── spatial_analysis.py     # MCDA & UAI computation
│   ├── ml_pipeline.py          # ML classification & regression
│   └── visualization.py        # Maps, dashboards, charts
├── outputs/
│   ├── maps/                   # Generated maps (PNG + HTML)
│   ├── charts/                 # ML charts & plots
│   └── models/                 # Saved ML models (.pkl)
├── main.py                     # Master pipeline script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

---

## Installation

### Prerequisites
- Python 3.8 or higher
- Internet connection (for data download)

### Setup

```bash
# Clone or download this project
cd Smart-City-GIS-Project

# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option 1: Run Complete Pipeline (Recommended)

```bash
python main.py
```

This runs all 6 steps automatically:
1. Data Collection → Downloads OSM data
2. Preprocessing → Creates grid & computes features
3. Spatial Analysis → Computes UAI using MCDA
4. Machine Learning → Trains classifiers & regressors
5. Visualization → Generates all maps & dashboards
6. Simulation → What-if analysis for new facilities

### Option 2: Run Individual Steps

```bash
# Step 1: Download data
python -m src.data_loader

# Step 2: Preprocess data
python -m src.preprocessing

# Step 3: Spatial analysis
python -m src.spatial_analysis

# Step 4: ML training
python -m src.ml_pipeline

# Step 5: Visualization
python -m src.visualization
```

### Option 3: Google Earth Engine (Optional)

```bash
# Requires GEE authentication
pip install earthengine-api geemap
python notebooks/gee_landuse.py
```

---

## Changing the City

Edit the `CITY_NAME` variable in `main.py`:

```python
# Examples:
CITY_NAME = "Coimbatore, Tamil Nadu, India"
CITY_NAME = "Chennai, Tamil Nadu, India"
CITY_NAME = "Bengaluru, Karnataka, India"
CITY_NAME = "Hyderabad, Telangana, India"
CITY_NAME = "Pune, Maharashtra, India"
CITY_NAME = "Jaipur, Rajasthan, India"
```

The entire pipeline adapts automatically since it pulls data dynamically from OpenStreetMap.

---

## Methodology

### 1. Data Collection
- **Source:** OpenStreetMap (via OSMnx library)
- **Layers:** Hospitals, schools, parks, police, fire stations, bus stops, waste disposal, pharmacies, banks, roads, buildings

### 2. Spatial Grid Analysis
- City boundary divided into ~500m grid cells
- For each cell, computed:
  - **Distance** to nearest facility of each type (meters)
  - **Density** of buildings (population proxy)
  - **Density** of road intersections (connectivity proxy)

### 3. Multi-Criteria Decision Analysis (MCDA)
- Weighted scoring based on WHO/urban planning standards
- Urban Accessibility Index (UAI): 0-100 scale
- Classification: Very Low / Low / Moderate / High / Very High

### 4. Machine Learning

| Model | Task | Metric |
|-------|------|--------|
| Random Forest | Classification | Accuracy, F1-Score |
| XGBoost | Classification | Accuracy, F1-Score |
| Gradient Boosting | Classification | Accuracy, F1-Score |
| Gradient Boosting Regressor | Regression | MAE, R² |

### 5. Visualization
- Static choropleth maps (matplotlib)
- Interactive web maps (Folium)
- Multi-panel dashboard
- Feature importance charts
- Confusion matrices
- Simulation comparison maps

### 6. What-If Simulation
- Simulates adding a new hospital at the optimal underserved location
- Predicts UAI improvement using trained regression model
- Before/After comparison visualization

---

## MCDA Weights

| Criterion | Weight | Standard |
|-----------|--------|----------|
| Distance to Hospitals | 0.18 | < 5 km |
| Distance to Schools | 0.15 | < 2 km |
| Distance to Bus Stops | 0.12 | < 500 m |
| Building Density | 0.10 | Population proxy |
| Road Connectivity | 0.10 | Intersection density |
| Distance to Parks | 0.08 | < 1.5 km |
| Distance to Pharmacies | 0.07 | < 2 km |
| Distance to Police | 0.05 | < 5 km |
| Distance to Fire Stations | 0.05 | < 8 km |
| Distance to Waste Disposal | 0.05 | < 3 km |
| Distance to Banks | 0.05 | < 3 km |

---

## Output Files

### Maps
| File | Description |
|------|-------------|
| `accessibility_map.png` | UAI choropleth map |
| `classification_map.png` | Classified accessibility zones |
| `distance_hospitals.png` | Hospital distance heatmap |
| `interactive_map.html` | Interactive web map with layers |
| `dashboard.png` | Multi-panel analysis dashboard |
| `simulation_comparison.png` | Before/after facility placement |

### Charts
| File | Description |
|------|-------------|
| `feature_importance.png` | ML feature importance ranking |
| `regression_scatter.png` | Actual vs predicted UAI |
| `residual_plot.png` | Regression residuals |
| `cm_random_forest.png` | Confusion matrix (RF) |
| `cm_xgboost.png` | Confusion matrix (XGB) |
| `cm_gradient_boosting.png` | Confusion matrix (GB) |

---

## Tools & Technologies Used

| Category | Tools |
|----------|-------|
| **GIS Software** | Python (GeoPandas, Shapely), QGIS (optional viewing) |
| **Remote Sensing** | Google Earth Engine (Sentinel-2) |
| **ML/AI** | Scikit-learn, XGBoost |
| **Visualization** | Matplotlib, Seaborn, Folium, Contextily |
| **Data Sources** | OpenStreetMap, Copernicus (Sentinel-2) |

---

## Dataset Sources

| Source | Data Type | URL |
|--------|-----------|-----|
| OpenStreetMap | Vector (facilities, roads, buildings) | https://www.openstreetmap.org |
| Copernicus Hub | Sentinel-2 satellite imagery | https://scihub.copernicus.eu |
| Google Earth Engine | Satellite data catalog | https://earthengine.google.com |
| USGS Earth Explorer | Landsat data | https://earthexplorer.usgs.gov |
| Bhuvan ISRO | Indian satellite data | https://bhuvan.nrsc.gov.in |

---

## References

1. WHO Guidelines on Urban Health Services Accessibility
2. OSMnx: Boeing, G. (2017). "OSMnx: New Methods for Acquiring, Constructing, Analyzing, and Visualizing Complex Street Networks."
3. Multi-Criteria Decision Analysis for Urban Planning - Malczewski, J. (2006)
4. Random Forest Classification - Breiman, L. (2001)
5. XGBoost - Chen, T. & Guestrin, C. (2016)
6. Google Earth Engine - Gorelick, N. et al. (2017)

---

## Author

- **Name:** [Your Name]
- **Roll No:** [Your Roll Number]
- **Course:** MTAIPC27L - Laboratory-III Elective Courses (GIS Lab)
- **Institution:** [Your Institution]
- **Date:** [Submission Date]

---

## License

This project is submitted as part of academic coursework.
