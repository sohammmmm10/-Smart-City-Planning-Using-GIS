"""
==========================================================
  Data Collection Module
  Downloads OpenStreetMap data (roads, hospitals, schools,
  parks, etc.) for a chosen city using the OSMnx library.
==========================================================
"""

import osmnx as ox
import geopandas as gpd
import os
import warnings

warnings.filterwarnings("ignore")




class CityDataCollector:
    """Collects spatial data for a given city using OpenStreetMap."""

    # Tags for different urban infrastructure layers
    FACILITY_TAGS = {
        "hospitals": {"amenity": "hospital"},
        "schools": {"amenity": ["school", "university", "college"]},
        "parks": {"leisure": "park"},
        "fire_stations": {"amenity": "fire_station"},
        "police": {"amenity": "police"},
        "waste_disposal": {
            "amenity": ["waste_disposal", "recycling", "waste_basket"]
        },
        "bus_stops": {"highway": "bus_stop"},
        "water_supply": {
            "man_made": ["water_tower", "water_well", "reservoir_covered"]
        },
        "pharmacies": {"amenity": "pharmacy"},
        "banks": {"amenity": "bank"},
    }

    def __init__(self, city_name, output_dir="data/raw"):
        """
        Initialize data collector for a city.

        Args:
            city_name: Name of the city (e.g., "Coimbatore, Tamil Nadu, India")
            output_dir: Directory to save downloaded data
        """
        self.city_name = city_name
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n{'='*60}")
        print(f"  Initializing Data Collector for: {city_name}")
        print(f"{'='*60}")

        # Download city boundary
        print("[INFO] Fetching city boundary...")
        try:
            self.city_boundary = ox.geocode_to_gdf(city_name)
            self.city_boundary.to_file(
                os.path.join(output_dir, "city_boundary.geojson"),
                driver="GeoJSON",
            )
            bounds = self.city_boundary.total_bounds
            print(
                f"[OK] Boundary fetched: [{bounds[0]:.4f}, {bounds[1]:.4f}, "
                f"{bounds[2]:.4f}, {bounds[3]:.4f}]"
            )
        except Exception as e:
            print(f"[ERROR] Could not fetch boundary: {e}")
            raise

    def download_road_network(self):
        """Download the road network graph and convert to GeoDataFrame."""
        print("\n[INFO] Downloading road network...")
        try:
            graph = ox.graph_from_place(self.city_name, network_type="drive")
            nodes, edges = ox.graph_to_gdfs(graph)

            edges.to_file(
                os.path.join(self.output_dir, "roads.geojson"),
                driver="GeoJSON",
            )
            nodes.to_file(
                os.path.join(self.output_dir, "road_nodes.geojson"),
                driver="GeoJSON",
            )

            print(
                f"[OK] Roads: {len(edges)} segments, {len(nodes)} intersections"
            )
            return nodes, edges

        except Exception as e:
            print(f"[ERROR] Road network download failed: {e}")
            return gpd.GeoDataFrame(), gpd.GeoDataFrame()

    def download_facilities(self):
        """Download all facility layers defined in FACILITY_TAGS."""
        print("\n[INFO] Downloading urban facilities...")
        facilities = {}
        success_count = 0

        for name, tags in self.FACILITY_TAGS.items():
            try:
                gdf = ox.features_from_place(self.city_name, tags=tags)
                gdf = gdf[gdf.geometry.notnull()].reset_index()

                # Keep only useful columns
                keep_cols = ["geometry"]
                for col in ["name", "amenity", "leisure", "highway", "man_made"]:
                    if col in gdf.columns:
                        keep_cols.append(col)
                gdf = gdf[keep_cols]

                gdf.to_file(
                    os.path.join(self.output_dir, f"{name}.geojson"),
                    driver="GeoJSON",
                )
                facilities[name] = gdf
                success_count += 1
                print(f"  [OK] {name}: {len(gdf)} features found")

            except Exception as e:
                print(f"  [WARN] {name}: No data found - {e}")
                facilities[name] = gpd.GeoDataFrame()

        print(
            f"\n[SUMMARY] Downloaded {success_count}/{len(self.FACILITY_TAGS)} facility layers"
        )
        return facilities

    def download_buildings(self):
        """Download building footprints (proxy for population density)."""
        print("\n[INFO] Downloading building footprints...")
        try:
            gdf = ox.features_from_place(
                self.city_name, tags={"building": True}
            )
            gdf = gdf[gdf.geometry.notnull()].reset_index()

            # Keep only geometry and name
            keep_cols = ["geometry"]
            if "name" in gdf.columns:
                keep_cols.append("name")
            if "building" in gdf.columns:
                keep_cols.append("building")
            gdf = gdf[keep_cols]

            gdf.to_file(
                os.path.join(self.output_dir, "buildings.geojson"),
                driver="GeoJSON",
            )
            print(f"[OK] Buildings: {len(gdf)} footprints downloaded")
            return gdf

        except Exception as e:
            print(f"[ERROR] Buildings download failed: {e}")
            return gpd.GeoDataFrame()

    def download_all(self):
        """Run the complete data collection pipeline."""
        print("\n" + "=" * 60)
        print(f"  COLLECTING ALL DATA FOR: {self.city_name}")
        print("=" * 60)

        self.download_road_network()
        self.download_facilities()
        self.download_buildings()

        # List all saved files
        files = [
            f
            for f in os.listdir(self.output_dir)
            if f.endswith(".geojson")
        ]
        print(f"\n{'='*60}")
        print(f"  DATA COLLECTION COMPLETE")
        print(f"  Files saved to: {self.output_dir}")
        print(f"  Total files: {len(files)}")
        for f in sorted(files):
            size = os.path.getsize(os.path.join(self.output_dir, f))
            print(f"    - {f} ({size/1024:.1f} KB)")
        print(f"{'='*60}")


# ---- Run directly ----
if __name__ == "__main__":
    # CHANGE THIS to your target city
    CITY = "Coimbatore, Tamil Nadu, India"
    collector = CityDataCollector(CITY)
    collector.download_all()
