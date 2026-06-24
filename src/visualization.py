"""
==========================================================
  Visualization Module
  Generates thematic maps (static & interactive),
  multi-panel dashboards, and simulation comparison maps.
==========================================================
"""

import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
import warnings

warnings.filterwarnings("ignore")

try:
    import contextily as ctx

    HAS_CONTEXTILY = True
except ImportError:
    HAS_CONTEXTILY = False
    print("[WARN] contextily not installed - basemaps disabled")

try:
    import folium
    from folium.plugins import HeatMap

    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False
    print("[WARN] folium not installed - interactive maps disabled")


class SmartCityVisualizer:
    """Generate publication-quality maps and interactive web maps."""

    COLORS = {
        "Very Low": "#d73027",
        "Low": "#fc8d59",
        "Moderate": "#fee08b",
        "High": "#91cf60",
        "Very High": "#1a9850",
    }

    def __init__(self, grid_path):
        """
        Args:
            grid_path: Path to accessibility grid GeoJSON
        """
        self.grid = gpd.read_file(grid_path)
        os.makedirs("outputs/maps", exist_ok=True)
        print(f"[INFO] Loaded grid: {len(self.grid)} cells for visualization")

    # ═══════════════════════════════════════════
    #  1. Static Accessibility Map
    # ═══════════════════════════════════════════
    def plot_accessibility_map(
        self, save_path="outputs/maps/accessibility_map.png"
    ):
        """Generate a choropleth map of Urban Accessibility Index."""
        print("\n[MAP] Generating accessibility choropleth map...")

        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        grid_web = self.grid.to_crs(epsg=3857)

        grid_web.plot(
            column="UAI",
            cmap="RdYlGn",
            linewidth=0.1,
            edgecolor="grey",
            legend=True,
            legend_kwds={
                "label": "Urban Accessibility Index (0-100)",
                "shrink": 0.6,
                "orientation": "horizontal",
                "pad": 0.05,
            },
            ax=ax,
            vmin=0,
            vmax=100,
        )

        if HAS_CONTEXTILY:
            try:
                ctx.add_basemap(
                    ax, source=ctx.providers.CartoDB.Positron, zoom=12
                )
            except Exception:
                pass

        ax.set_title(
            "Smart City Accessibility Analysis\n"
            "Urban Accessibility Index (UAI)",
            fontsize=16,
            fontweight="bold",
            pad=15,
        )
        ax.set_axis_off()

        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[OK] Saved: {save_path}")

    # ═══════════════════════════════════════════
    #  2. Classification Map
    # ═══════════════════════════════════════════
    def plot_classification_map(
        self, save_path="outputs/maps/classification_map.png"
    ):
        """Generate classified accessibility zone map."""
        print("[MAP] Generating classification map...")

        fig, ax = plt.subplots(1, 1, figsize=(14, 10))
        grid_web = self.grid.to_crs(epsg=3857)

        for cls_name, color in self.COLORS.items():
            subset = grid_web[grid_web["accessibility_class"] == cls_name]
            if len(subset) > 0:
                subset.plot(
                    ax=ax, color=color, linewidth=0.1, edgecolor="grey"
                )

        if HAS_CONTEXTILY:
            try:
                ctx.add_basemap(
                    ax, source=ctx.providers.CartoDB.Positron, zoom=12
                )
            except Exception:
                pass

        patches = [
            mpatches.Patch(color=c, label=l) for l, c in self.COLORS.items()
        ]
        ax.legend(
            handles=patches, loc="lower right", fontsize=10,
            title="Accessibility Class", title_fontsize=11,
            framealpha=0.9,
        )
        ax.set_title(
            "Urban Accessibility Classification",
            fontsize=16,
            fontweight="bold",
        )
        ax.set_axis_off()

        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[OK] Saved: {save_path}")

    # ═══════════════════════════════════════════
    #  3. Distance Heatmaps (Individual Facilities)
    # ═══════════════════════════════════════════
    def plot_distance_maps(self, save_dir="outputs/maps"):
        """Generate distance heatmap for each facility type."""
        print("[MAP] Generating facility distance maps...")

        dist_cols = [c for c in self.grid.columns if c.startswith("dist_")]
        grid_web = self.grid.to_crs(epsg=3857)

        for col in dist_cols:
            facility = col.replace("dist_", "").replace("_", " ").title()

            fig, ax = plt.subplots(figsize=(12, 8))
            grid_web.plot(
                column=col,
                cmap="RdYlGn_r",  # reverse: red = far, green = close
                linewidth=0.1,
                edgecolor="grey",
                legend=True,
                legend_kwds={
                    "label": "Distance (meters)",
                    "shrink": 0.5,
                },
                ax=ax,
            )

            if HAS_CONTEXTILY:
                try:
                    ctx.add_basemap(
                        ax, source=ctx.providers.CartoDB.Positron, zoom=12
                    )
                except Exception:
                    pass

            ax.set_title(
                f"Distance to Nearest {facility}",
                fontsize=14,
                fontweight="bold",
            )
            ax.set_axis_off()

            path = os.path.join(save_dir, f"distance_{col.replace('dist_', '')}.png")
            fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
            plt.close()
            print(f"  [OK] {path}")

    # ═══════════════════════════════════════════
    #  4. Interactive Folium Map
    # ═══════════════════════════════════════════
    def create_interactive_map(
        self, save_path="outputs/maps/interactive_map.html"
    ):
        """Generate interactive web map with multiple layers."""
        if not HAS_FOLIUM:
            print("[SKIP] folium not installed")
            return

        print("[MAP] Generating interactive Folium map...")

        # Map center
        center_lat = self.grid.geometry.centroid.y.mean()
        center_lon = self.grid.geometry.centroid.x.mean()
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=12,
            tiles="CartoDB positron",
        )

        # ── Layer 1: UAI Choropleth ──
        grid_json = self.grid.copy()
        grid_json["cell_id"] = grid_json["cell_id"].astype(str)

        choropleth = folium.Choropleth(
            geo_data=grid_json.to_json(),
            data=grid_json,
            columns=["cell_id", "UAI"],
            key_on="feature.properties.cell_id",
            fill_color="RdYlGn",
            fill_opacity=0.7,
            line_opacity=0.2,
            legend_name="Urban Accessibility Index (0-100)",
            name="Accessibility Index",
        )
        choropleth.add_to(m)

        # ── Layer 2: Underserved Areas Heatmap ──
        underserved = self.grid[self.grid["UAI"] < 30]
        if len(underserved) > 0:
            heat_data = []
            for _, row in underserved.iterrows():
                pt = row.geometry.centroid
                heat_data.append([pt.y, pt.x, 100 - row["UAI"]])

            heatmap_layer = HeatMap(
                heat_data,
                name="Underserved Areas Heatmap",
                radius=15,
                blur=10,
                gradient={
                    0.2: "blue",
                    0.4: "lime",
                    0.6: "yellow",
                    1.0: "red",
                },
            )
            heatmap_layer.add_to(m)

        # ── Layer 3: Facility Markers ──
        facility_icons = {
            "hospitals": ("red", "plus-sign"),
            "schools": ("blue", "education"),
            "parks": ("green", "tree-deciduous"),
            "fire_stations": ("orange", "fire"),
            "police": ("darkblue", "star"),
            "bus_stops": ("purple", "road"),
            "waste_disposal": ("gray", "trash"),
            "pharmacies": ("pink", "heart"),
            "banks": ("darkgreen", "usd"),
        }

        for facility, (color, icon) in facility_icons.items():
            path = f"data/raw/{facility}.geojson"
            if not os.path.exists(path):
                continue
            try:
                fac_gdf = gpd.read_file(path)
                if len(fac_gdf) == 0:
                    continue

                fg = folium.FeatureGroup(
                    name=facility.replace("_", " ").title()
                )

                for _, row in fac_gdf.iterrows():
                    pt = row.geometry.centroid
                    name_val = row.get("name", facility)
                    try:
                        if name_val is None or pd.isna(name_val):
                            name_val = facility
                    except (TypeError, ValueError):
                        name_val = facility

                    folium.Marker(
                        location=[pt.y, pt.x],
                        popup=folium.Popup(
                            f"<b>{name_val}</b><br>Type: {facility}",
                            max_width=200,
                        ),
                        icon=folium.Icon(
                            color=color, icon=icon, prefix="glyphicon"
                        ),
                    ).add_to(fg)

                fg.add_to(m)
                print(f"  [+] {facility}: {len(fac_gdf)} markers")
            except Exception as e:
                print(f"  [-] {facility}: {e}")

        # ── Layer 4: Suggested Facility Locations ──
        suggested_path = "outputs/suggested_hospitals.geojson"
        if os.path.exists(suggested_path):
            try:
                suggestions = gpd.read_file(suggested_path)
                sg = folium.FeatureGroup(name="Suggested New Hospitals")

                for _, row in suggestions.iterrows():
                    pt = row.geometry.centroid
                    uai_val = row.get("UAI", "N/A")
                    priority = row.get("priority_score", "N/A")

                    folium.Marker(
                        location=[pt.y, pt.x],
                        popup=folium.Popup(
                            f"<b>SUGGESTED HOSPITAL</b><br>"
                            f"Current UAI: {uai_val}<br>"
                            f"Priority: {priority}",
                            max_width=200,
                        ),
                        icon=folium.Icon(
                            color="white",
                            icon="plus-sign",
                            icon_color="red",
                        ),
                    ).add_to(sg)

                sg.add_to(m)
                print(f"  [+] Suggested hospitals: {len(suggestions)} locations")
            except Exception:
                pass

        # Layer control
        folium.LayerControl(collapsed=False).add_to(m)

        m.save(save_path)
        print(f"[OK] Interactive map saved: {save_path}")
        return m

    # ═══════════════════════════════════════════
    #  5. Multi-Panel Dashboard
    # ═══════════════════════════════════════════
    def plot_dashboard(self, save_path="outputs/maps/dashboard.png"):
        """Generate a multi-panel analysis dashboard."""
        print("[MAP] Generating analysis dashboard...")

        fig, axes = plt.subplots(2, 3, figsize=(22, 14))
        fig.suptitle(
            "Smart City Planning - Analysis Dashboard",
            fontsize=18,
            fontweight="bold",
            y=0.98,
        )

        grid_proj = self.grid.to_crs(epsg=3857)

        # ── Panel 1: UAI Choropleth ──
        ax1 = axes[0, 0]
        grid_proj.plot(
            column="UAI",
            cmap="RdYlGn",
            linewidth=0.1,
            edgecolor="grey",
            ax=ax1,
            legend=True,
            legend_kwds={"shrink": 0.5, "label": "UAI Score"},
            vmin=0,
            vmax=100,
        )
        ax1.set_title("Urban Accessibility Index", fontsize=12, fontweight="bold")
        ax1.set_axis_off()

        # ── Panel 2: Classification ──
        ax2 = axes[0, 1]
        for cls_name, color in self.COLORS.items():
            subset = grid_proj[grid_proj["accessibility_class"] == cls_name]
            if len(subset) > 0:
                subset.plot(ax=ax2, color=color, linewidth=0.1, edgecolor="grey")
        patches = [
            mpatches.Patch(color=c, label=l) for l, c in self.COLORS.items()
        ]
        ax2.legend(handles=patches, loc="lower right", fontsize=8)
        ax2.set_title("Accessibility Classification", fontsize=12, fontweight="bold")
        ax2.set_axis_off()

        # ── Panel 3: Hospital Distance ──
        ax3 = axes[0, 2]
        if "dist_hospitals" in grid_proj.columns:
            grid_proj.plot(
                column="dist_hospitals",
                cmap="Reds",
                linewidth=0.1,
                edgecolor="grey",
                ax=ax3,
                legend=True,
                legend_kwds={"shrink": 0.5, "label": "Distance (m)"},
            )
        ax3.set_title("Distance to Nearest Hospital", fontsize=12, fontweight="bold")
        ax3.set_axis_off()

        # ── Panel 4: UAI Distribution ──
        ax4 = axes[1, 0]
        uai_values = self.grid["UAI"].dropna()
        ax4.hist(
            uai_values, bins=30, color="steelblue",
            edgecolor="white", alpha=0.8,
        )
        ax4.axvline(
            uai_values.mean(), color="red", linestyle="--", lw=2,
            label=f"Mean: {uai_values.mean():.1f}",
        )
        ax4.axvline(
            uai_values.median(), color="orange", linestyle="--", lw=2,
            label=f"Median: {uai_values.median():.1f}",
        )
        ax4.set_xlabel("UAI Score", fontsize=11)
        ax4.set_ylabel("Number of Grid Cells", fontsize=11)
        ax4.set_title("UAI Score Distribution", fontsize=12, fontweight="bold")
        ax4.legend(fontsize=10)
        ax4.grid(True, alpha=0.3)

        # ── Panel 5: Class Pie Chart ──
        ax5 = axes[1, 1]
        class_counts = self.grid["accessibility_class"].value_counts()
        colors_pie = [self.COLORS.get(str(c), "#cccccc") for c in class_counts.index]
        wedges, texts, autotexts = ax5.pie(
            class_counts.values,
            labels=class_counts.index,
            colors=colors_pie,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"fontsize": 9},
        )
        for autotext in autotexts:
            autotext.set_fontweight("bold")
        ax5.set_title(
            "Area Distribution by Class",
            fontsize=12,
            fontweight="bold",
        )

        # ── Panel 6: Building Density vs UAI ──
        ax6 = axes[1, 2]
        if "count_buildings" in self.grid.columns:
            x_data = self.grid["count_buildings"].fillna(0)
            y_data = self.grid["UAI"].fillna(0)

            ax6.scatter(x_data, y_data, alpha=0.3, s=8, c="teal", edgecolors="none")
            ax6.set_xlabel("Building Count (Population Proxy)", fontsize=11)
            ax6.set_ylabel("UAI Score", fontsize=11)
            ax6.set_title(
                "Population Density vs Accessibility",
                fontsize=12,
                fontweight="bold",
            )

            # Trend line
            if x_data.max() > 0:
                z = np.polyfit(x_data, y_data, 1)
                p = np.poly1d(z)
                x_line = np.linspace(0, x_data.max(), 100)
                ax6.plot(
                    x_line, p(x_line), "r--", lw=2,
                    label=f"Trend (slope={z[0]:.3f})",
                )
                ax6.legend(fontsize=10)
            ax6.grid(True, alpha=0.3)
        else:
            ax6.text(
                0.5, 0.5, "Building data\nnot available",
                ha="center", va="center", fontsize=14,
                transform=ax6.transAxes,
            )

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[OK] Dashboard saved: {save_path}")

    # ═══════════════════════════════════════════
    #  6. Simulation Before/After Map
    # ═══════════════════════════════════════════
    def plot_simulation_comparison(
        self, uai_before, uai_after,
        save_path="outputs/maps/simulation_comparison.png",
    ):
        """Side-by-side maps showing impact of adding a new facility."""
        print("[MAP] Generating simulation comparison map...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        grid_proj = self.grid.to_crs(epsg=3857).copy()

        # Before
        grid_proj["UAI_before"] = uai_before
        grid_proj.plot(
            column="UAI_before", cmap="RdYlGn", vmin=0, vmax=100,
            linewidth=0.1, edgecolor="grey", ax=ax1, legend=True,
            legend_kwds={"shrink": 0.5, "label": "UAI"},
        )
        ax1.set_title(
            f"BEFORE - Mean UAI: {uai_before.mean():.1f}",
            fontsize=14, fontweight="bold",
        )
        ax1.set_axis_off()

        # After
        grid_proj["UAI_after"] = uai_after
        grid_proj.plot(
            column="UAI_after", cmap="RdYlGn", vmin=0, vmax=100,
            linewidth=0.1, edgecolor="grey", ax=ax2, legend=True,
            legend_kwds={"shrink": 0.5, "label": "UAI"},
        )
        improvement = uai_after.mean() - uai_before.mean()
        ax2.set_title(
            f"AFTER - Mean UAI: {uai_after.mean():.1f} (+{improvement:.1f})",
            fontsize=14, fontweight="bold",
        )
        ax2.set_axis_off()

        fig.suptitle(
            "Impact Simulation: New Hospital Placement",
            fontsize=16, fontweight="bold",
        )
        fig.savefig(save_path, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close()
        print(f"[OK] Saved: {save_path}")


# ---- Run directly ----
if __name__ == "__main__":
    viz = SmartCityVisualizer("data/processed/accessibility_grid.geojson")
    viz.plot_accessibility_map()
    viz.plot_classification_map()
    viz.plot_distance_maps()
    viz.create_interactive_map()
    viz.plot_dashboard()
