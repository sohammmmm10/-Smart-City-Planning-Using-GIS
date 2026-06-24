"""
==========================================================
  GIS Spatial Analysis Module
  Multi-Criteria Decision Analysis (MCDA) for computing
  Urban Accessibility Index (UAI) using weighted criteria.
==========================================================
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import os
import warnings

warnings.filterwarnings("ignore")


class AccessibilityAnalyzer:
    """
    Computes a composite Urban Accessibility Index (UAI)
    using weighted spatial criteria based on WHO and
    urban planning standards.
    """

    # WHO / Urban planning standards - ideal max distances in meters
    THRESHOLDS = {
        "dist_hospitals": 5000,       # 5 km
        "dist_schools": 2000,         # 2 km
        "dist_parks": 1500,           # 1.5 km
        "dist_bus_stops": 500,        # 500 m
        "dist_fire_stations": 8000,   # 8 km
        "dist_police": 5000,          # 5 km
        "dist_waste_disposal": 3000,  # 3 km
        "dist_pharmacies": 2000,      # 2 km
        "dist_banks": 3000,           # 3 km
    }

    # Weights for each criterion (must sum to ~1.0)
    WEIGHTS = {
        "dist_hospitals": 0.18,
        "dist_schools": 0.15,
        "dist_parks": 0.08,
        "dist_bus_stops": 0.12,
        "dist_fire_stations": 0.05,
        "dist_police": 0.05,
        "dist_waste_disposal": 0.05,
        "dist_pharmacies": 0.07,
        "dist_banks": 0.05,
        "count_buildings": 0.10,      # population proxy
        "count_road_nodes": 0.10,     # connectivity proxy
    }

    def __init__(self, grid_path):
        """
        Args:
            grid_path: Path to the feature grid GeoJSON file
        """
        self.grid = gpd.read_file(grid_path)
        print(f"[INFO] Loaded grid: {len(self.grid)} cells, "
              f"{len(self.grid.columns)} columns")

    def normalize_features(self):
        """
        Min-Max normalize all features to 0-1 scale.
        - Distance features: INVERSE (lower distance = higher score)
        - Count features: DIRECT (higher count = higher score)
        """
        df = self.grid.drop(columns=["geometry", "cell_id"], errors="ignore")
        normalized = pd.DataFrame(index=df.index)

        for col in df.columns:
            values = df[col].fillna(df[col].median())

            if col.startswith("dist_"):
                # Inverse normalization: closer = better
                max_val = values.max()
                if max_val > 0:
                    normalized[col] = 1 - (values / max_val)
                else:
                    normalized[col] = 0.0

            elif col.startswith("count_"):
                # Direct normalization: more = better
                max_val = values.max()
                if max_val > 0:
                    normalized[col] = values / max_val
                else:
                    normalized[col] = 0.0

        return normalized

    def compute_accessibility_index(self):
        """
        Compute weighted Urban Accessibility Index (UAI) for each grid cell.
        UAI ranges from 0 (very poor) to 100 (excellent accessibility).
        """
        print("\n[STEP] Computing Urban Accessibility Index (UAI)...")
        normalized = self.normalize_features()

        uai = np.zeros(len(normalized))
        applied_weight_sum = 0.0

        print("\n  Criteria used:")
        for feature, weight in self.WEIGHTS.items():
            if feature in normalized.columns:
                feature_values = normalized[feature].fillna(0).values
                uai += weight * feature_values
                applied_weight_sum += weight
                avg_score = feature_values.mean()
                print(f"    [+] {feature:<30} weight={weight:.2f}  "
                      f"avg_score={avg_score:.3f}")
            else:
                print(f"    [-] {feature:<30} NOT AVAILABLE (skipped)")

        # Re-normalize if some features were missing
        if applied_weight_sum > 0:
            uai = (uai / applied_weight_sum) * 100
        else:
            print("[ERROR] No features available for UAI computation!")

        self.grid["UAI"] = np.round(uai, 2)

        # Classify into categories
        self.grid["accessibility_class"] = pd.cut(
            self.grid["UAI"],
            bins=[0, 20, 40, 60, 80, 100],
            labels=["Very Low", "Low", "Moderate", "High", "Very High"],
            include_lowest=True,
        )

        # Print statistics
        print(f"\n  UAI Statistics:")
        print(f"    Mean:   {self.grid['UAI'].mean():.2f}")
        print(f"    Median: {self.grid['UAI'].median():.2f}")
        print(f"    Std:    {self.grid['UAI'].std():.2f}")
        print(f"    Min:    {self.grid['UAI'].min():.2f}")
        print(f"    Max:    {self.grid['UAI'].max():.2f}")

        print(f"\n  Classification Distribution:")
        for cls in ["Very High", "High", "Moderate", "Low", "Very Low"]:
            count = (self.grid["accessibility_class"] == cls).sum()
            pct = count / len(self.grid) * 100
            bar = "#" * int(pct / 2)
            print(f"    {cls:<12} {count:>5} cells ({pct:>5.1f}%) {bar}")

        return self.grid

    def identify_underserved_areas(self, threshold=30.0):
        """
        Flag grid cells with UAI below threshold as underserved.

        Args:
            threshold: UAI score below which an area is considered underserved

        Returns:
            GeoDataFrame of underserved cells
        """
        underserved = self.grid[self.grid["UAI"] < threshold].copy()
        total = len(self.grid)
        count = len(underserved)

        print(f"\n[RESULT] Underserved Areas (UAI < {threshold}):")
        print(f"  Total cells:      {total}")
        print(f"  Underserved:      {count}")
        print(f"  Percentage:       {count / total * 100:.1f}%")

        if count > 0:
            print(f"  Avg UAI:          {underserved['UAI'].mean():.2f}")
            print(f"  Worst UAI:        {underserved['UAI'].min():.2f}")

        return underserved

    def suggest_new_facility_locations(self, facility_type, n_suggestions=5):
        """
        Suggest optimal locations for new facilities in underserved areas
        based on distance to existing facilities and population density.

        Args:
            facility_type: Type of facility (e.g., "hospitals", "schools")
            n_suggestions: Number of locations to suggest

        Returns:
            GeoDataFrame with suggested locations (point geometries)
        """
        underserved = self.identify_underserved_areas()
        dist_col = f"dist_{facility_type}"

        if dist_col not in underserved.columns:
            print(f"[ERROR] Column '{dist_col}' not found in data")
            return gpd.GeoDataFrame()

        if len(underserved) == 0:
            print("[INFO] No underserved areas found")
            return gpd.GeoDataFrame()

        # Priority score: high distance + high population = urgent need
        underserved = underserved.copy()
        dist_max = underserved[dist_col].max()
        if dist_max > 0:
            dist_norm = underserved[dist_col] / dist_max
        else:
            dist_norm = 0

        if ("count_buildings" in underserved.columns
                and underserved["count_buildings"].max() > 0):
            bld_norm = (
                underserved["count_buildings"]
                / underserved["count_buildings"].max()
            )
        else:
            bld_norm = 0

        underserved["priority_score"] = dist_norm * 0.6 + bld_norm * 0.4

        # Get top N suggestions
        n_suggestions = min(n_suggestions, len(underserved))
        suggestions = underserved.nlargest(n_suggestions, "priority_score").copy()
        suggestions["suggested_facility"] = facility_type
        suggestions["geometry"] = suggestions.geometry.centroid

        print(f"\n[SUGGEST] Top {n_suggestions} locations for new {facility_type}:")
        for i, (_, row) in enumerate(suggestions.iterrows(), 1):
            pt = row.geometry
            print(
                f"  {i}. Lat={pt.y:.4f}, Lon={pt.x:.4f}  "
                f"UAI={row['UAI']:.1f}  Priority={row['priority_score']:.3f}"
            )

        return suggestions


# ---- Run directly ----
if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    analyzer = AccessibilityAnalyzer("data/processed/feature_grid.geojson")
    result = analyzer.compute_accessibility_index()
    result.to_file(
        "data/processed/accessibility_grid.geojson", driver="GeoJSON"
    )

    # Identify underserved areas
    underserved = analyzer.identify_underserved_areas()

    # Suggest new facility locations
    for facility in ["hospitals", "schools", "parks"]:
        suggestions = analyzer.suggest_new_facility_locations(
            facility, n_suggestions=5
        )
        if len(suggestions) > 0:
            suggestions.to_file(
                f"outputs/suggested_{facility}.geojson", driver="GeoJSON"
            )
