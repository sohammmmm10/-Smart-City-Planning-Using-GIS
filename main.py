"""
==========================================================
  Smart City Planning Using GIS and Machine Learning
  GIS Lab Project - MTAIPC27L Laboratory-III
  
  Master Pipeline Script
  Executes the entire project end-to-end:
    1. Data Collection (OpenStreetMap)
    2. Preprocessing (Grid + Feature Engineering)
    3. GIS Spatial Analysis (MCDA + UAI)
    4. Machine Learning (Classification + Regression)
    5. Visualization (Maps + Dashboard)
    6. What-If Simulation
==========================================================
"""

import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def print_banner(step_num, title):
    """Print a formatted step banner."""
    print(f"\n{'='*65}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'='*65}")


def print_separator():
    print(f"\n{'-'*65}")


def create_directories():
    """Create all required output directories."""
    dirs = [
        "data/raw",
        "data/processed",
        "data/shapefiles",
        "outputs/maps",
        "outputs/charts",
        "outputs/models",
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("[OK] All directories created")


def main():
    """Run the complete Smart City GIS analysis pipeline."""

    # ──────────────────────────────────────────
    #  CONFIGURATION - CHANGE THESE VALUES
    # ──────────────────────────────────────────
    CITY_NAME = "Coimbatore, Tamil Nadu, India"  # <-- CHANGE TO YOUR CITY
    SKIP_EXISTING_DATA = True  # Skip re-downloading if files exist
    GRID_CELL_SIZE = 0.005  # ~500m grid cells
    UNDERSERVED_THRESHOLD = 30.0  # UAI below this = underserved
    N_FACILITY_SUGGESTIONS = 5  # Number of facility suggestions
    # ──────────────────────────────────────────

    start_time = time.time()

    print("\n" + "=" * 65)
    print("  SMART CITY PLANNING USING GIS AND MACHINE LEARNING")
    print("  GIS Lab Project - MTAIPC27L Laboratory-III")
    print("=" * 65)
    print(f"\n  Target City:    {CITY_NAME}")
    print(f"  Grid Cell Size: ~{GRID_CELL_SIZE * 111:.0f}m")
    print(f"  UAI Threshold:  {UNDERSERVED_THRESHOLD}")
    print(f"  Suggestions:    {N_FACILITY_SUGGESTIONS} per facility type")

    # Create directories
    create_directories()

    # ══════════════════════════════════════════
    #  STEP 1: DATA COLLECTION
    # ══════════════════════════════════════════
    print_banner(1, "DATA COLLECTION (OpenStreetMap)")

    step1_start = time.time()
    try:
        # Check if data already exists
        boundary_exists = os.path.exists("data/raw/city_boundary.geojson")
        facilities_exist = os.path.exists("data/raw/hospitals.geojson")

        if SKIP_EXISTING_DATA and boundary_exists and facilities_exist:
            print("[SKIP] Data already downloaded. Using existing files.")
            existing = [f for f in os.listdir("data/raw") if f.endswith(".geojson")]
            for f in sorted(existing):
                size = os.path.getsize(os.path.join("data/raw", f))
                print(f"    - {f} ({size/1024:.1f} KB)")
        else:
            from src.data_loader import CityDataCollector
            collector = CityDataCollector(CITY_NAME, output_dir="data/raw")
            collector.download_all()

        step1_time = time.time() - step1_start
        print(f"\n[TIME] Step 1 completed in {step1_time:.1f} seconds")
    except Exception as e:
        print(f"\n[ERROR] Data collection failed: {e}")
        print("[HINT] Check your internet connection and city name spelling")
        sys.exit(1)

    # ══════════════════════════════════════════
    #  STEP 2: DATA PREPROCESSING
    # ══════════════════════════════════════════
    print_banner(2, "DATA PREPROCESSING (Grid + Features)")

    step2_start = time.time()
    try:
        from src.preprocessing import build_feature_matrix

        grid = build_feature_matrix(
            data_dir="data/raw",
            out_dir="data/processed",
        )
        step2_time = time.time() - step2_start
        print(f"\n[TIME] Step 2 completed in {step2_time:.1f} seconds")
    except Exception as e:
        print(f"\n[ERROR] Preprocessing failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ══════════════════════════════════════════
    #  STEP 3: GIS SPATIAL ANALYSIS (MCDA)
    # ══════════════════════════════════════════
    print_banner(3, "GIS SPATIAL ANALYSIS (MCDA + UAI)")

    step3_start = time.time()
    try:
        from src.spatial_analysis import AccessibilityAnalyzer

        analyzer = AccessibilityAnalyzer(
            "data/processed/feature_grid.geojson"
        )

        # Compute Urban Accessibility Index
        result = analyzer.compute_accessibility_index()
        result.to_file(
            "data/processed/accessibility_grid.geojson",
            driver="GeoJSON",
        )
        print("[OK] Accessibility grid saved")

        # Identify underserved areas
        print_separator()
        underserved = analyzer.identify_underserved_areas(
            threshold=UNDERSERVED_THRESHOLD
        )

        # Suggest new facility locations
        print_separator()
        facility_types = ["hospitals", "schools", "parks"]
        all_suggestions = {}

        for facility in facility_types:
            dist_col = f"dist_{facility}"
            if dist_col in result.columns:
                suggestions = analyzer.suggest_new_facility_locations(
                    facility, n_suggestions=N_FACILITY_SUGGESTIONS
                )
                if len(suggestions) > 0:
                    out_path = f"outputs/suggested_{facility}.geojson"
                    suggestions.to_file(out_path, driver="GeoJSON")
                    all_suggestions[facility] = suggestions
                    print(f"[OK] Saved: {out_path}")

        step3_time = time.time() - step3_start
        print(f"\n[TIME] Step 3 completed in {step3_time:.1f} seconds")

    except Exception as e:
        print(f"\n[ERROR] Spatial analysis failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # ══════════════════════════════════════════
    #  STEP 4: MACHINE LEARNING
    # ══════════════════════════════════════════
    print_banner(4, "MACHINE LEARNING (Classification + Regression)")

    step4_start = time.time()
    try:
        from src.ml_pipeline import SmartCityMLPipeline

        pipeline = SmartCityMLPipeline(
            "data/processed/accessibility_grid.geojson"
        )

        # Train classifiers (Random Forest, XGBoost, Gradient Boosting)
        print_separator()
        print("  TASK 4a: Accessibility Zone Classification")
        print_separator()
        classifier_results = pipeline.train_classifier()

        # Train regressor (Gradient Boosting Regressor)
        print_separator()
        print("  TASK 4b: UAI Score Prediction")
        print_separator()
        regressor = pipeline.train_regressor()

        # Feature importance analysis
        print_separator()
        print("  TASK 4c: Feature Importance Analysis")
        print_separator()
        pipeline.plot_feature_importance()

        step4_time = time.time() - step4_start
        print(f"\n[TIME] Step 4 completed in {step4_time:.1f} seconds")

    except Exception as e:
        print(f"\n[ERROR] ML pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        # Continue to visualization even if ML fails
        pipeline = None

    # ══════════════════════════════════════════
    #  STEP 5: VISUALIZATION
    # ══════════════════════════════════════════
    print_banner(5, "VISUALIZATION (Maps + Dashboard)")

    step5_start = time.time()
    try:
        from src.visualization import SmartCityVisualizer

        viz = SmartCityVisualizer(
            "data/processed/accessibility_grid.geojson"
        )

        # Static maps
        print("\n  Generating static maps...")
        viz.plot_accessibility_map()
        viz.plot_classification_map()
        viz.plot_distance_maps()

        # Interactive map
        print("\n  Generating interactive map...")
        viz.create_interactive_map()

        # Dashboard
        print("\n  Generating analysis dashboard...")
        viz.plot_dashboard()

        step5_time = time.time() - step5_start
        print(f"\n[TIME] Step 5 completed in {step5_time:.1f} seconds")

    except Exception as e:
        print(f"\n[ERROR] Visualization failed: {e}")
        import traceback
        traceback.print_exc()
        viz = None

    # ══════════════════════════════════════════
    #  STEP 6: WHAT-IF SIMULATION
    # ══════════════════════════════════════════
    print_banner(6, "WHAT-IF SIMULATION (New Facility Impact)")

    step6_start = time.time()
    try:
        if pipeline is not None and viz is not None:
            # Pick the best suggested hospital location
            suggested_path = "outputs/suggested_hospitals.geojson"
            if os.path.exists(suggested_path):
                import geopandas as gpd
                suggestions = gpd.read_file(suggested_path)

                if len(suggestions) > 0:
                    best_cell_idx = suggestions.index[0]

                    uai_before, uai_after = pipeline.simulate_new_facility(
                        "data/processed/accessibility_grid.geojson",
                        "hospitals",
                        best_cell_idx,
                    )

                    viz.plot_simulation_comparison(uai_before, uai_after)
                else:
                    print("[INFO] No suggestions available for simulation")
            else:
                print("[INFO] No suggested hospitals file found")
        else:
            print("[SKIP] ML pipeline or visualizer not available")

        step6_time = time.time() - step6_start
        print(f"\n[TIME] Step 6 completed in {step6_time:.1f} seconds")

    except Exception as e:
        print(f"\n[ERROR] Simulation failed: {e}")
        import traceback
        traceback.print_exc()

    # ══════════════════════════════════════════
    #  FINAL SUMMARY
    # ══════════════════════════════════════════
    total_time = time.time() - start_time

    print("\n" + "=" * 65)
    print("  PROJECT COMPLETE!")
    print("=" * 65)

    print(f"""
  City Analyzed: {CITY_NAME}
  Total Time:    {total_time:.1f} seconds ({total_time/60:.1f} minutes)

  OUTPUT FILES GENERATED:
  ---------------------------------------------------------------

  Data Files:
    - data/raw/city_boundary.geojson
    - data/raw/hospitals.geojson
    - data/raw/schools.geojson
    - data/raw/parks.geojson
    - data/raw/roads.geojson
    - data/raw/buildings.geojson
    - data/processed/feature_grid.geojson
    - data/processed/accessibility_grid.geojson

  Maps:
    - outputs/maps/accessibility_map.png
    - outputs/maps/classification_map.png
    - outputs/maps/distance_hospitals.png
    - outputs/maps/distance_schools.png
    - outputs/maps/interactive_map.html          (open in browser)
    - outputs/maps/dashboard.png
    - outputs/maps/simulation_comparison.png

  Charts:
    - outputs/charts/feature_importance.png
    - outputs/charts/regression_scatter.png
    - outputs/charts/residual_plot.png
    - outputs/charts/cm_random_forest.png
    - outputs/charts/cm_xgboost.png
    - outputs/charts/cm_gradient_boosting.png

  ML Models:
    - outputs/models/best_classifier.pkl
    - outputs/models/uai_regressor.pkl
    - outputs/models/scaler.pkl
    - outputs/models/label_encoder.pkl

  Suggestions:
    - outputs/suggested_hospitals.geojson
    - outputs/suggested_schools.geojson
    - outputs/suggested_parks.geojson
  ---------------------------------------------------------------

  NEXT STEPS:
    1. Open outputs/maps/interactive_map.html in your browser
    2. Review the dashboard at outputs/maps/dashboard.png
    3. Run notebooks/gee_landuse.py for satellite LULC analysis
    4. Write your report using the generated maps and charts
    """)


if __name__ == "__main__":
    main()
