"""
==========================================================
  Google Earth Engine - Land Use / Land Cover Classification
  Adds satellite-derived features (NDVI, NDBI, LULC) to
  the urban planning analysis.
  
  NOTE: Run this in Google Colab or locally with
        earthengine-api and geemap installed.
  
  Install:
    pip install earthengine-api geemap
==========================================================
"""

# ── Uncomment below if running for first time ──
# import ee
# ee.Authenticate()
# ee.Initialize(project='your-gee-project-id')

import ee
import os

try:
    import geemap
    HAS_GEEMAP = True
except ImportError:
    HAS_GEEMAP = False
    print("[WARN] geemap not installed. Install with: pip install geemap")


def get_landcover_for_city(
    city_coords, city_name="Coimbatore", year=2023, buffer_km=15
):
    """
    Extract Land Use / Land Cover (LULC) statistics from
    Sentinel-2 imagery using Google Earth Engine.

    Args:
        city_coords: [longitude, latitude] of city center
        city_name: Name of the city (for labeling)
        year: Year of satellite imagery
        buffer_km: Radius around city center in km
    """
    print(f"\n{'='*60}")
    print(f"  Google Earth Engine - LULC Analysis")
    print(f"  City: {city_name} | Year: {year}")
    print(f"{'='*60}")

    # Define Area of Interest
    aoi = ee.Geometry.Point(city_coords).buffer(buffer_km * 1000)

    # ── Load Sentinel-2 Surface Reflectance ──
    print("[INFO] Loading Sentinel-2 imagery...")
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(f"{year}-01-01", f"{year}-12-31")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
        .median()
        .clip(aoi)
    )

    # ── Compute Spectral Indices ──
    print("[INFO] Computing spectral indices...")

    # NDVI - Normalized Difference Vegetation Index
    ndvi = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")

    # NDBI - Normalized Difference Built-up Index
    ndbi = s2.normalizedDifference(["B11", "B8"]).rename("NDBI")

    # NDWI - Normalized Difference Water Index
    ndwi = s2.normalizedDifference(["B3", "B8"]).rename("NDWI")

    # SAVI - Soil Adjusted Vegetation Index
    savi = s2.expression(
        "((NIR - RED) / (NIR + RED + 0.5)) * 1.5",
        {"NIR": s2.select("B8"), "RED": s2.select("B4")},
    ).rename("SAVI")

    composite = s2.select(
        ["B2", "B3", "B4", "B8", "B11", "B12"]
    ).addBands([ndvi, ndbi, ndwi, savi])

    # ── Simple Threshold-Based LULC Classification ──
    print("[INFO] Performing LULC classification...")

    # Classification rules:
    # 0 = Unknown, 1 = Water, 2 = Vegetation, 3 = Urban, 4 = Barren
    water = ndwi.gt(0.3)
    dense_vegetation = ndvi.gt(0.4)
    sparse_vegetation = ndvi.gt(0.2).And(ndvi.lte(0.4))
    urban = ndbi.gt(0.1).And(ndvi.lt(0.2))
    barren = ndvi.lt(0.1).And(ndbi.lt(0.1)).And(ndwi.lt(0.0))

    lulc = (
        ee.Image(0)
        .where(barren, 4)
        .where(sparse_vegetation, 5)
        .where(dense_vegetation, 2)
        .where(urban, 3)
        .where(water, 1)
        .clip(aoi)
        .rename("LULC")
    )

    # ── LULC Statistics ──
    print("[INFO] Computing LULC statistics...")
    stats = lulc.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=aoi,
        scale=10,
        maxPixels=1e9,
    )

    lulc_labels = {
        "0": "Unknown",
        "1": "Water",
        "2": "Dense Vegetation",
        "3": "Urban/Built-up",
        "4": "Barren Land",
        "5": "Sparse Vegetation",
    }

    try:
        histogram = stats.get("LULC").getInfo()
        total_pixels = sum(histogram.values())

        print(f"\n  LULC Distribution:")
        print(f"  {'Class':<25} {'Pixels':>10} {'Percentage':>10}")
        print(f"  {'-'*45}")
        for key, count in sorted(histogram.items()):
            label = lulc_labels.get(str(key), f"Class {key}")
            pct = count / total_pixels * 100
            bar = "#" * int(pct / 2)
            print(f"  {label:<25} {count:>10,} {pct:>9.1f}% {bar}")
    except Exception as e:
        print(f"[WARN] Could not fetch stats: {e}")

    # ── Visualization with geemap ──
    if HAS_GEEMAP:
        print("\n[INFO] Creating interactive map...")

        Map = geemap.Map(
            center=[city_coords[1], city_coords[0]],
            zoom=12,
        )

        # RGB True Color
        vis_rgb = {"min": 0, "max": 3000, "bands": ["B4", "B3", "B2"]}
        Map.addLayer(s2, vis_rgb, "Sentinel-2 RGB")

        # False Color (NIR)
        vis_nir = {"min": 0, "max": 4000, "bands": ["B8", "B4", "B3"]}
        Map.addLayer(s2, vis_nir, "False Color (NIR)")

        # NDVI
        vis_ndvi = {
            "min": -0.5,
            "max": 0.8,
            "palette": [
                "d73027", "f46d43", "fdae61",
                "fee08b", "d9ef8b", "a6d96a",
                "66bd63", "1a9850",
            ],
        }
        Map.addLayer(ndvi, vis_ndvi, "NDVI")

        # NDBI
        vis_ndbi = {
            "min": -0.5,
            "max": 0.5,
            "palette": ["blue", "white", "red"],
        }
        Map.addLayer(ndbi, vis_ndbi, "NDBI (Built-up)")

        # LULC
        vis_lulc = {
            "min": 0,
            "max": 5,
            "palette": [
                "000000",  # Unknown - black
                "0000ff",  # Water - blue
                "008000",  # Dense veg - green
                "ff0000",  # Urban - red
                "a0522d",  # Barren - brown
                "90ee90",  # Sparse veg - light green
            ],
        }
        Map.addLayer(lulc, vis_lulc, "LULC Classification")

        # Save
        os.makedirs("outputs/maps", exist_ok=True)
        map_path = "outputs/maps/gee_lulc_map.html"
        Map.save(map_path)
        print(f"[OK] GEE map saved: {map_path}")

        return Map

    print("\n[DONE] GEE LULC analysis complete")
    return None


def compute_urban_sprawl(city_coords, start_year=2018, end_year=2023):
    """
    Analyze urban sprawl by comparing NDBI between two time periods.
    
    Args:
        city_coords: [longitude, latitude]
        start_year: Start year for comparison
        end_year: End year for comparison
    """
    print(f"\n{'='*60}")
    print(f"  Urban Sprawl Analysis: {start_year} vs {end_year}")
    print(f"{'='*60}")

    aoi = ee.Geometry.Point(city_coords).buffer(15000)

    results = {}
    for year in [start_year, end_year]:
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(f"{year}-01-01", f"{year}-12-31")
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
            .median()
            .clip(aoi)
        )

        ndbi = s2.normalizedDifference(["B11", "B8"]).rename("NDBI")
        urban_mask = ndbi.gt(0.1)

        urban_area = urban_mask.multiply(ee.Image.pixelArea()).reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=10,
            maxPixels=1e9,
        )

        area_sqkm = urban_area.get("NDBI").getInfo() / 1e6
        results[year] = area_sqkm
        print(f"  {year}: Urban area = {area_sqkm:.2f} sq km")

    change = results[end_year] - results[start_year]
    change_pct = (change / results[start_year]) * 100

    print(f"\n  Change: {change:+.2f} sq km ({change_pct:+.1f}%)")
    print(f"{'='*60}")

    return results


# ── Main ──
if __name__ == "__main__":
    # Coimbatore coordinates [longitude, latitude]
    CITY_COORDS = [76.9558, 11.0168]
    CITY_NAME = "Coimbatore"

    try:
        ee.Initialize()
        print("[OK] Earth Engine initialized")

        # LULC Analysis
        get_landcover_for_city(CITY_COORDS, CITY_NAME, year=2023)

        # Urban Sprawl Analysis
        compute_urban_sprawl(CITY_COORDS, start_year=2018, end_year=2023)

    except Exception as e:
        print(f"\n[ERROR] Earth Engine not configured: {e}")
        print("\nTo set up Google Earth Engine:")
        print("  1. pip install earthengine-api geemap")
        print("  2. Run: import ee; ee.Authenticate()")
        print("  3. Create project at: https://console.cloud.google.com")
        print("  4. Run: ee.Initialize(project='your-project-id')")
