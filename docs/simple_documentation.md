# Smart City Planning Using GIS and Machine Learning

Simple project documentation

Generated on: June 24, 2026

Project folder:
`C:\Users\soham.dahivalkar\sohampersonal2\Smart-City-GIS-Project`

## 1. What This Project Does

This project studies Coimbatore city using maps, data, and machine learning.

The main question is simple:

Can people easily reach important services like hospitals, schools, parks, and roads?

To answer this, the project divides the city into many small grid cells. For each cell, it checks how close that place is to useful services. Then it gives each cell a score called the Urban Accessibility Index, or UAI.

Higher UAI means better access. Lower UAI means the area may need more planning support.

## 2. Simple Example

Think of the city like a chessboard.

Each square on the board is one small part of the city. For every square, the project asks:

- How far is the nearest hospital?
- How far is the nearest school?
- How far is the nearest park?
- How many road junctions are nearby?
- Is this area underserved?

After checking these points, the project creates maps and charts so the result is easy to understand.

## 3. Current Project Results

The current run analyzes Coimbatore, Tamil Nadu, India.

Important numbers:

| Result | Value |
|---|---:|
| Grid cells analyzed | 16,152 |
| Hospitals found | 380 |
| Schools found | 460 |
| Parks found | 98 |
| Road segments found | 374,299 |
| Road nodes / intersections found | 149,502 |
| Average UAI score | 30.53 |
| Median UAI score | 31.33 |
| Lowest UAI score | 0.85 |
| Highest UAI score | 47.25 |
| Underserved cells, UAI below 30 | 6,715 |
| Underserved share | 41.6% |
| Best classifier | XGBoost |
| Classifier accuracy | 99.32% |
| Regression MAE | 0.15 |
| Regression R2 | 0.9992 |

In this run, most cells are in the Low or Very Low accessibility range. There are no High or Very High cells in the current output.

## 4. Main Workflow

The project has six main steps.

| Step | File | Simple Meaning |
|---|---|---|
| 1. Data collection | `src/data_loader.py` | Downloads city map data from OpenStreetMap. |
| 2. Preprocessing | `src/preprocessing.py` | Creates grid cells and calculates distance/count features. |
| 3. Spatial analysis | `src/spatial_analysis.py` | Calculates the UAI score using weighted criteria. |
| 4. Machine learning | `src/ml_pipeline.py` | Trains models to classify areas and predict UAI. |
| 5. Visualization | `src/visualization.py` | Creates maps, charts, dashboard, and interactive map. |
| 6. Simulation | `main.py` and `src/ml_pipeline.py` | Tests what may happen if a new facility is added. |

## 5. Data Collection

The project uses OpenStreetMap data through the OSMnx Python library.

Current downloaded data includes:

- City boundary
- Hospitals
- Schools
- Parks
- Roads
- Road intersections

Some optional layers in the code, such as buildings, bus stops, police, fire stations, pharmacies, and banks, are not present as raw files in the current data folder. Because of this, the current result mainly depends on hospitals, schools, parks, and road connectivity.

## 6. Grid and Features

The city is divided into small grid cells. Each cell is about 500 meters wide.

For every grid cell, the project creates features. A feature is just a useful number.

Examples:

- Distance to nearest hospital
- Distance to nearest school
- Distance to nearest park
- Count of road intersections
- Count of buildings, if building data is available

These numbers are saved in:

`data/processed/feature_grid.geojson`

## 7. Urban Accessibility Index

The Urban Accessibility Index, or UAI, is a score from 0 to 100.

Simple meaning:

- 0 means very poor access
- 100 means excellent access

The project calculates UAI using MCDA, which means Multi-Criteria Decision Analysis.

In simple language, MCDA means:

Do not decide using only one factor. Look at many important factors together.

The code gives more weight to important services. For example, hospitals and schools matter more than some other services.

Main weights used in the code:

| Factor | Weight |
|---|---:|
| Distance to hospitals | 18% |
| Distance to schools | 15% |
| Distance to bus stops | 12% |
| Building count | 10% |
| Road node count | 10% |
| Distance to parks | 8% |
| Distance to pharmacies | 7% |
| Distance to police | 5% |
| Distance to fire stations | 5% |
| Distance to waste disposal | 5% |
| Distance to banks | 5% |

## 8. Accessibility Classes

After calculating UAI, the project places each cell into a class.

| UAI Range | Class | Meaning |
|---:|---|---|
| 0 to 20 | Very Low | Poor access; needs attention. |
| 20 to 40 | Low | Access is weak. |
| 40 to 60 | Moderate | Some services are available, but improvement is needed. |
| 60 to 80 | High | Good access. |
| 80 to 100 | Very High | Excellent access. |

Current class distribution:

| Class | Grid Cells |
|---|---:|
| Low | 13,694 |
| Very Low | 1,268 |
| Moderate | 1,190 |
| High | 0 |
| Very High | 0 |

## 9. Machine Learning

The machine learning part uses the grid features to learn patterns.

It does two jobs:

1. Classification: predicts whether an area is Very Low, Low, Moderate, High, or Very High.
2. Regression: predicts the exact UAI score.

Models used:

- Random Forest
- XGBoost
- Gradient Boosting
- Gradient Boosting Regressor

In the current run, XGBoost is the best classifier with 99.32% test accuracy.

The regression model predicts the exact UAI score with MAE 0.15 and R2 0.9992.

Simple meaning:

- MAE 0.15 means the predicted UAI is usually only about 0.15 points away from the actual UAI.
- R2 0.9992 means the model explains almost all variation in the UAI scores.

## 10. Most Important Factors

The trained classifier found these as the strongest factors:

| Rank | Factor | Importance |
|---:|---|---:|
| 1 | Road node count | 0.4089 |
| 2 | Distance to hospitals | 0.3921 |
| 3 | Distance to schools | 0.1017 |
| 4 | Distance to parks | 0.0973 |

Simple meaning:

In this run, road connectivity and hospital distance have the biggest impact on accessibility class.

## 11. Suggested New Facility Locations

The project suggests new facility locations by looking at underserved places. Priority is higher when a cell has low UAI and is far from existing facilities.

Top suggested hospital locations:

| Rank | Latitude | Longitude | Current UAI |
|---:|---:|---:|---:|
| 1 | 10.8229 | 77.2934 | 0.8 |
| 2 | 10.8429 | 77.2834 | 1.8 |
| 3 | 10.8179 | 77.2934 | 1.0 |
| 4 | 10.8379 | 77.2834 | 2.1 |
| 5 | 10.8279 | 77.2884 | 1.5 |

Top suggested school locations:

| Rank | Latitude | Longitude | Current UAI |
|---:|---:|---:|---:|
| 1 | 10.8179 | 77.2934 | 1.0 |
| 2 | 10.8229 | 77.2934 | 0.8 |
| 3 | 10.8129 | 77.2934 | 1.1 |
| 4 | 10.8079 | 77.2934 | 1.6 |
| 5 | 10.8129 | 77.2884 | 2.3 |

Top suggested park locations:

| Rank | Latitude | Longitude | Current UAI |
|---:|---:|---:|---:|
| 1 | 10.2229 | 76.9884 | 18.8 |
| 2 | 10.2229 | 76.9834 | 19.2 |
| 3 | 10.2229 | 76.9784 | 19.6 |
| 4 | 10.2229 | 76.9734 | 20.0 |
| 5 | 10.2279 | 76.9984 | 19.0 |

## 12. Output Files

Important map outputs:

- `outputs/maps/accessibility_map.png`
- `outputs/maps/classification_map.png`
- `outputs/maps/distance_hospitals.png`
- `outputs/maps/distance_schools.png`
- `outputs/maps/distance_parks.png`
- `outputs/maps/dashboard.png`
- `outputs/maps/interactive_map.html`
- `outputs/maps/simulation_comparison.png`

Important chart outputs:

- `outputs/charts/feature_importance.png`
- `outputs/charts/regression_scatter.png`
- `outputs/charts/residual_plot.png`
- `outputs/charts/cm_xgboost.png`
- `outputs/charts/cm_random_forest.png`
- `outputs/charts/cm_gradient_boosting.png`

Important model outputs:

- `outputs/models/best_classifier.pkl`
- `outputs/models/uai_regressor.pkl`
- `outputs/models/scaler.pkl`
- `outputs/models/label_encoder.pkl`

## 13. How To Run The Project

Open a terminal in the project folder.

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the full pipeline:

```powershell
python main.py
```

Open the interactive map:

```powershell
outputs/maps/interactive_map.html
```

## 14. Simple Viva Explanation

This project helps smart city planning by checking service accessibility across Coimbatore. First, it downloads real map data from OpenStreetMap. Then it divides the city into small grid cells. For each grid cell, it calculates distances to facilities like hospitals, schools, and parks. These values are combined into a UAI score from 0 to 100. Low score areas are treated as underserved. Machine learning models are then trained to classify areas and predict UAI scores. Finally, the project creates maps, charts, an interactive map, and suggested locations for new facilities.

## 15. Glossary

| Term | Simple Meaning |
|---|---|
| GIS | A system for working with map and location data. |
| OpenStreetMap | A free map database used as the data source. |
| GeoJSON | A file format that stores map shapes and locations. |
| Grid cell | One small square area used for analysis. |
| UAI | Urban Accessibility Index; a score from 0 to 100. |
| MCDA | A method that combines many decision factors. |
| Feature | A number used by the model, such as distance or count. |
| Classification | Predicting a category, such as Low or Moderate. |
| Regression | Predicting an exact number, such as UAI 30.5. |
| Random Forest | A model that combines many decision trees. |
| XGBoost | A strong tree-based model that improves step by step. |
| Folium | A Python library for creating interactive web maps. |
| Underserved area | A place with poor access to important services. |

## 16. Conclusion

The project shows how GIS and machine learning can support smart city planning. It does not only show where services are located. It also measures which parts of the city have weak access and suggests where new facilities may help.

