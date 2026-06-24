"""
==========================================================
  Data Preprocessing Module
  Creates analysis grid over the city boundary and computes
  spatial features: distances to facilities and density counts.
==========================================================
"""

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box
import os
import warnings

warnings.filterwarnings("ignore")


class SpatialPreprocessor:
    """Creates a square grid and computes spatial features for each cell."""

    def __init__(self, boundary_path, cell_size=0.005):
        """
        Args:
            boundary_path: Path to city boundary GeoJSON file
            cell_size: Grid cell size in degrees (~500m at equator for 0.005)
        """
        self.boundary = gpd.read_file(boundary_path)
        self.cell_size = cell_size
        self.crs = self.boundary.crs
        print(f"[INFO] Loaded boundary. CRS: {self.crs}")

    def create_grid(self):
        """Generate a square grid covering the city boundary."""
        print("[INFO] Creating analysis grid...")
        minx, miny, maxx, maxy = self.boundary.total_bounds

        cells = []
        x = minx
        while x < maxx:
            y = miny
            while y < maxy:
                cell = box(x, y, x + self.cell_size, y + self.cell_size)
                cells.append(cell)
                y += self.cell_size
            x += self.cell_size

        grid = gpd.GeoDataFrame(geometry=cells, crs=self.crs)

        # Keep only cells that intersect the city boundary
        grid = gpd.sjoin(
            grid, self.boundary, predicate="intersects", how="inner"
        )
        grid = grid[["geometry"]].reset_index(drop=True)
        grid["cell_id"] = range(len(grid))

        print(
            f"[OK] Grid created: {len(grid)} cells "
            f"(cell size: ~{self.cell_size * 111:.0f}m)"
        )
        return grid

    @staticmethod
    def compute_distance_to_nearest(grid, facilities, feature_name):
        """
        Compute distance from each grid cell centroid to the nearest facility.

        Args:
            grid: GeoDataFrame with grid cells
            facilities: GeoDataFrame with facility locations
            feature_name: Name for the distance column

        Returns:
            Updated grid with new distance column (in meters)
        """
        col_name = f"dist_{feature_name}"

        if facilities is None or len(facilities) == 0:
            grid[col_name] = np.nan
            print(f"  [SKIP] {feature_name}: no data available")
            return grid

        # Project to Web Mercator for accurate distance in meters
        grid_proj = grid.to_crs(epsg=3857)
        fac_proj = facilities.to_crs(epsg=3857)

        # Get centroids
        centroids = grid_proj.geometry.centroid
        fac_points = fac_proj.geometry.centroid

        # Calculate minimum distance for each cell
        distances = []
        for centroid in centroids:
            min_dist = fac_points.distance(centroid).min()
            distances.append(round(min_dist, 2))

        grid[col_name] = distances
        avg_dist = np.nanmean(distances)
        print(
            f"  [OK] {feature_name}: avg distance = {avg_dist:.0f}m"
        )
        return grid

    @staticmethod
    def compute_density(grid, features, feature_name):
        """
        Count the number of features falling within each grid cell.

        Args:
            grid: GeoDataFrame with grid cells
            features: GeoDataFrame with point/polygon features
            feature_name: Name for the count column

        Returns:
            Updated grid with new count column
        """
        col_name = f"count_{feature_name}"

        if features is None or len(features) == 0:
            grid[col_name] = 0
            print(f"  [SKIP] {feature_name}: no data available")
            return grid

        # Convert to points (centroids) for spatial join
        points = features.copy()
        points["geometry"] = points.geometry.centroid

        joined = gpd.sjoin(
            points,
            grid[["geometry", "cell_id"]],
            predicate="within",
            how="inner",
        )
        counts = (
            joined.groupby("cell_id")
            .size()
            .reset_index(name=col_name)
        )

        grid = grid.merge(counts, on="cell_id", how="left")
        grid[col_name] = grid[col_name].fillna(0).astype(int)

        total = grid[col_name].sum()
        print(f"  [OK] {feature_name}: {int(total)} features counted")
        return grid


def build_feature_matrix(data_dir="data/raw", out_dir="data/processed"):
    """
    Full preprocessing pipeline:
    1. Create grid over city
    2. Compute distance to each facility type
    3. Compute density of buildings and roads
    4. Save feature grid
    """
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("  PREPROCESSING: Building Feature Matrix")
    print("=" * 60)

    # Initialize preprocessor
    boundary_path = os.path.join(data_dir, "city_boundary.geojson")
    preprocessor = SpatialPreprocessor(boundary_path, cell_size=0.005)

    # Create grid
    grid = preprocessor.create_grid()

    # ─── Distance features (accessibility indicators) ───
    print("\n[STEP] Computing distances to facilities...")
    facility_layers = [
        "hospitals",
        "schools",
        "parks",
        "fire_stations",
        "police",
        "bus_stops",
        "waste_disposal",
        "pharmacies",
        "banks",
    ]

    for layer in facility_layers:
        path = os.path.join(data_dir, f"{layer}.geojson")
        if os.path.exists(path):
            gdf = gpd.read_file(path)
            grid = preprocessor.compute_distance_to_nearest(
                grid, gdf, layer
            )
        else:
            grid[f"dist_{layer}"] = np.nan
            print(f"  [SKIP] {layer}: file not found")

    # ─── Density features ───
    print("\n[STEP] Computing density features...")

    buildings_path = os.path.join(data_dir, "buildings.geojson")
    if os.path.exists(buildings_path):
        buildings = gpd.read_file(buildings_path)
        grid = preprocessor.compute_density(grid, buildings, "buildings")
    else:
        grid["count_buildings"] = 0
        print("  [SKIP] buildings: file not found")

    road_nodes_path = os.path.join(data_dir, "road_nodes.geojson")
    if os.path.exists(road_nodes_path):
        road_nodes = gpd.read_file(road_nodes_path)
        grid = preprocessor.compute_density(grid, road_nodes, "road_nodes")
    else:
        grid["count_road_nodes"] = 0
        print("  [SKIP] road_nodes: file not found")

    # ─── Save ───
    output_path = os.path.join(out_dir, "feature_grid.geojson")
    grid.to_file(output_path, driver="GeoJSON")

    print(f"\n{'='*60}")
    print(f"  PREPROCESSING COMPLETE")
    print(f"  Output: {output_path}")
    print(f"  Grid cells: {len(grid)}")
    print(f"  Features: {len(grid.columns) - 2}")  # minus geometry & cell_id

    # Print feature summary
    print(f"\n  Feature Summary:")
    for col in grid.columns:
        if col in ["geometry", "cell_id"]:
            continue
        vals = grid[col].dropna()
        if len(vals) > 0:
            print(
                f"    {col:.<35} "
                f"min={vals.min():.1f}  max={vals.max():.1f}  "
                f"mean={vals.mean():.1f}"
            )
    print(f"{'='*60}")

    return grid


# ---- Run directly ----
if __name__ == "__main__":
    grid = build_feature_matrix()
    print("\nFirst 5 rows:")
    print(grid.drop(columns="geometry").head())
