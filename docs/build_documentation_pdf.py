from __future__ import annotations

import json
import math
import warnings
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

warnings.filterwarnings("ignore")

import geopandas as gpd
import joblib
import numpy as np
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
PDF_PATH = DOCS_DIR / "Smart_City_GIS_Project_Documentation.pdf"


def count_features(path: Path):
    if not path.exists():
        return "Not available"
    try:
        import fiona

        with fiona.open(path) as src:
            return len(src)
    except Exception:
        try:
            return len(gpd.read_file(path))
        except Exception:
            return "Not available"


def collect_stats():
    stats = {
        "city": "Coimbatore, Tamil Nadu, India",
        "generated": date.today().strftime("%B %d, %Y"),
    }

    raw_dir = ROOT / "data" / "raw"
    raw_layers = [
        "hospitals",
        "schools",
        "parks",
        "roads",
        "road_nodes",
        "buildings",
        "bus_stops",
        "police",
        "fire_stations",
        "pharmacies",
        "banks",
        "waste_disposal",
    ]
    stats["raw_counts"] = {
        layer: count_features(raw_dir / f"{layer}.geojson")
        for layer in raw_layers
    }

    grid_path = ROOT / "data" / "processed" / "accessibility_grid.geojson"
    gdf = gpd.read_file(grid_path)
    stats["grid_cells"] = len(gdf)
    stats["uai"] = {
        "mean": round(float(gdf["UAI"].mean()), 2),
        "median": round(float(gdf["UAI"].median()), 2),
        "std": round(float(gdf["UAI"].std()), 2),
        "min": round(float(gdf["UAI"].min()), 2),
        "max": round(float(gdf["UAI"].max()), 2),
        "underserved_count": int((gdf["UAI"] < 30).sum()),
        "underserved_pct": round(float((gdf["UAI"] < 30).mean() * 100), 1),
    }
    class_counts = gdf["accessibility_class"].value_counts().to_dict()
    stats["class_counts"] = {
        cls: int(class_counts.get(cls, 0))
        for cls in ["Very Low", "Low", "Moderate", "High", "Very High"]
    }

    feature_cols = [
        c for c in gdf.columns if c.startswith("dist_") or c.startswith("count_")
    ]
    stats["feature_cols"] = feature_cols

    stats["ml"] = collect_ml_stats(gdf, feature_cols)
    stats["suggestions"] = collect_suggestions()
    return stats


def collect_ml_stats(gdf, feature_cols):
    ml = {
        "best_model": "Not available",
        "accuracy_pct": "Not available",
        "reg_mae": "Not available",
        "reg_r2": "Not available",
        "feature_importance": [],
    }

    try:
        df = gdf[feature_cols + ["UAI", "accessibility_class"]].copy()
        df = df.dropna(subset=["UAI"])

        for col in feature_cols:
            if df[col].isna().all():
                df[col] = 0.0
            else:
                median = df[col].median()
                df[col] = df[col].fillna(
                    median if not math.isnan(float(median)) else 0.0
                )

        df[feature_cols] = (
            df[feature_cols]
            .replace([np.inf, -np.inf], 0.0)
            .fillna(0.0)
        )

        scaler = joblib.load(ROOT / "outputs" / "models" / "scaler.pkl")
        label_encoder = joblib.load(ROOT / "outputs" / "models" / "label_encoder.pkl")
        classifier = joblib.load(ROOT / "outputs" / "models" / "best_classifier.pkl")
        regressor = joblib.load(ROOT / "outputs" / "models" / "uai_regressor.pkl")

        x = scaler.transform(df[feature_cols].values)
        y_reg = df["UAI"].values
        y_cls = label_encoder.transform(df["accessibility_class"].astype(str))
        _, x_test, _, y_reg_test, _, y_cls_test = train_test_split(
            x, y_reg, y_cls, test_size=0.2, random_state=42
        )

        cls_pred = classifier.predict(x_test)
        reg_pred = regressor.predict(x_test)

        ml["best_model"] = type(classifier).__name__.replace("Classifier", "")
        ml["accuracy_pct"] = round(float(accuracy_score(y_cls_test, cls_pred) * 100), 2)
        ml["reg_mae"] = round(float(mean_absolute_error(y_reg_test, reg_pred)), 2)
        ml["reg_r2"] = round(float(r2_score(y_reg_test, reg_pred)), 4)

        if hasattr(classifier, "feature_importances_"):
            pairs = sorted(
                zip(feature_cols, classifier.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
            ml["feature_importance"] = [
                (clean_feature_name(name), round(float(value), 4))
                for name, value in pairs[:8]
            ]
    except Exception as exc:
        ml["error"] = str(exc)

    return ml


def collect_suggestions():
    suggestions = {}
    for facility in ["hospitals", "schools", "parks"]:
        path = ROOT / "outputs" / f"suggested_{facility}.geojson"
        rows = []
        if path.exists():
            try:
                gdf = gpd.read_file(path)
                for _, row in gdf.head(5).iterrows():
                    point = row.geometry.centroid
                    rows.append(
                        {
                            "lat": round(float(point.y), 4),
                            "lon": round(float(point.x), 4),
                            "uai": round(float(row.get("UAI", 0)), 1),
                            "priority": round(float(row.get("priority_score", 0)), 3),
                        }
                    )
            except Exception:
                rows = []
        suggestions[facility] = rows
    return suggestions


def clean_feature_name(name: str) -> str:
    return (
        name.replace("dist_", "Distance to ")
        .replace("count_", "Count of ")
        .replace("_", " ")
        .title()
    )


def make_styles():
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "CustomTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=29,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17324D"),
            spaceAfter=12,
        ),
        "Subtitle": ParagraphStyle(
            "CustomSubtitle",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#3D4B5C"),
            spaceAfter=20,
        ),
        "H1": ParagraphStyle(
            "CustomH1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#17324D"),
            spaceBefore=10,
            spaceAfter=8,
        ),
        "H2": ParagraphStyle(
            "CustomH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=colors.HexColor("#234B6D"),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "Body": ParagraphStyle(
            "CustomBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            alignment=TA_LEFT,
            spaceAfter=6,
        ),
        "Small": ParagraphStyle(
            "CustomSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=4,
        ),
    }
    return styles


def para(text: str, style):
    return Paragraph(escape(str(text)), style)


def heading(text: str, style):
    return Paragraph(escape(str(text)), style)


def bullet(text: str, styles):
    return Paragraph(escape(str(text)), styles["Body"], bulletText="-")


def table(data, widths=None, header=True):
    processed = []
    for row in data:
        processed.append([str(cell) for cell in row])

    t = Table(processed, colWidths=widths, repeatRows=1 if header else 0)
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D9E2EC")),
        ("FONT", (0, 0), (-1, -1), "Helvetica", 8.4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7FAFC")]),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17324D")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.6),
            ]
        )
    t.setStyle(TableStyle(commands))
    return t


def image_block(path: Path, max_width=6.9 * inch, max_height=4.2 * inch):
    if not path.exists():
        return None
    with PILImage.open(path) as img:
        width, height = img.size
    scale = min(max_width / width, max_height / height)
    return Image(str(path), width=width * scale, height=height * scale)


def add_image(story, path, caption, styles, max_height=4.2 * inch):
    img = image_block(ROOT / path, max_height=max_height)
    if img is not None:
        story.append(img)
        story.append(para(caption, styles["Small"]))
        story.append(Spacer(1, 6))


def add_key_results(story, stats, styles):
    raw = stats["raw_counts"]
    uai = stats["uai"]
    ml = stats["ml"]
    data = [
        ["Result", "Value"],
        ["City", stats["city"]],
        ["Grid cells analyzed", f"{stats['grid_cells']:,}"],
        ["Hospitals found", raw.get("hospitals")],
        ["Schools found", raw.get("schools")],
        ["Parks found", raw.get("parks")],
        ["Road segments found", raw.get("roads")],
        ["Road nodes / intersections found", raw.get("road_nodes")],
        ["Average UAI score", uai["mean"]],
        ["Underserved cells, UAI below 30", f"{uai['underserved_count']:,} ({uai['underserved_pct']}%)"],
        ["Best classifier", ml["best_model"]],
        ["Classifier accuracy", f"{ml['accuracy_pct']}%"],
        ["Regression error", f"MAE {ml['reg_mae']}, R2 {ml['reg_r2']}"],
    ]
    story.append(table(data, widths=[2.8 * inch, 3.5 * inch]))
    story.append(Spacer(1, 8))


def add_title_page(story, stats, styles):
    story.append(Spacer(1, 0.4 * inch))
    story.append(heading("Smart City Planning Using GIS and Machine Learning", styles["Title"]))
    story.append(para("Simple project documentation", styles["Subtitle"]))
    story.append(para(f"Generated on {stats['generated']}", styles["Subtitle"]))
    story.append(Spacer(1, 0.15 * inch))
    story.append(
        para(
            "This project checks whether different parts of Coimbatore have good access to important city services such as hospitals, schools, parks, and roads.",
            styles["Body"],
        )
    )
    story.append(Spacer(1, 0.12 * inch))
    add_key_results(story, stats, styles)
    add_image(
        story,
        Path("outputs/maps/dashboard.png"),
        "Project dashboard showing UAI map, classes, distribution, and supporting charts.",
        styles,
        max_height=3.5 * inch,
    )
    story.append(PageBreak())


def add_overview(story, stats, styles):
    story.append(heading("1. Project Idea", styles["H1"]))
    story.append(
        para(
            "The main question is: can people easily reach important services from every part of the city? The project answers this by using map data, distance calculations, weighted scoring, machine learning, and visual maps.",
            styles["Body"],
        )
    )
    story.append(para("Think of the city like a chessboard. Each square is one small area. For every square, the project checks distances to services and gives that square a score.", styles["Body"]))
    for item in [
        "Higher UAI means better access to services.",
        "Lower UAI means the area may need planning support.",
        "Underserved areas are cells with UAI below 30.",
    ]:
        story.append(bullet(item, styles))

    story.append(heading("2. Six-Step Workflow", styles["H1"]))
    workflow = [
        ["Step", "File", "Simple meaning"],
        ["1. Data collection", "src/data_loader.py", "Downloads city data from OpenStreetMap."],
        ["2. Preprocessing", "src/preprocessing.py", "Creates grid cells and calculates distance/count features."],
        ["3. Spatial analysis", "src/spatial_analysis.py", "Calculates the Urban Accessibility Index."],
        ["4. Machine learning", "src/ml_pipeline.py", "Trains models to classify areas and predict UAI."],
        ["5. Visualization", "src/visualization.py", "Creates maps, charts, dashboard, and an interactive map."],
        ["6. Simulation", "main.py", "Tests what may happen if a new facility is added."],
    ]
    story.append(table(workflow, widths=[1.35 * inch, 1.65 * inch, 3.35 * inch]))
    story.append(PageBreak())


def add_data_and_uai(story, stats, styles):
    story.append(heading("3. Data Used", styles["H1"]))
    story.append(
        para(
            "The current run uses OpenStreetMap data. The main available raw layers are hospitals, schools, parks, roads, and road intersections. Some optional layers in the code are not present as raw files in this data folder, so the current result mainly reflects the available layers.",
            styles["Body"],
        )
    )

    raw = stats["raw_counts"]
    rows = [["Layer", "Feature count"]]
    for layer in [
        "hospitals",
        "schools",
        "parks",
        "roads",
        "road_nodes",
        "buildings",
        "bus_stops",
        "police",
        "fire_stations",
        "pharmacies",
        "banks",
        "waste_disposal",
    ]:
        rows.append([layer.replace("_", " ").title(), raw.get(layer)])
    story.append(table(rows, widths=[2.8 * inch, 2.1 * inch]))

    story.append(heading("4. Urban Accessibility Index", styles["H1"]))
    story.append(
        para(
            "UAI is a score from 0 to 100. The project first converts each feature to a fair scale, then multiplies it by a weight. Important services such as hospitals and schools receive higher weights.",
            styles["Body"],
        )
    )
    weights = [
        ["Factor", "Weight"],
        ["Distance to hospitals", "18%"],
        ["Distance to schools", "15%"],
        ["Distance to bus stops", "12%"],
        ["Building count", "10%"],
        ["Road node count", "10%"],
        ["Distance to parks", "8%"],
        ["Distance to pharmacies", "7%"],
        ["Distance to police", "5%"],
        ["Distance to fire stations", "5%"],
        ["Distance to waste disposal", "5%"],
        ["Distance to banks", "5%"],
    ]
    story.append(table(weights, widths=[3.5 * inch, 1.2 * inch]))
    story.append(PageBreak())


def add_results(story, stats, styles):
    story.append(heading("5. Current Results", styles["H1"]))
    uai = stats["uai"]
    result_rows = [
        ["Metric", "Value"],
        ["Grid cells analyzed", f"{stats['grid_cells']:,}"],
        ["Mean UAI", uai["mean"]],
        ["Median UAI", uai["median"]],
        ["Lowest UAI", uai["min"]],
        ["Highest UAI", uai["max"]],
        ["Standard deviation", uai["std"]],
        ["Underserved cells", f"{uai['underserved_count']:,}"],
        ["Underserved share", f"{uai['underserved_pct']}%"],
    ]
    story.append(table(result_rows, widths=[3.2 * inch, 2.0 * inch]))
    story.append(Spacer(1, 8))

    class_rows = [["Class", "Grid cells", "Meaning"]]
    meanings = {
        "Very Low": "Poor access; needs attention.",
        "Low": "Access is weak.",
        "Moderate": "Some services available, but improvement needed.",
        "High": "Good access.",
        "Very High": "Excellent access.",
    }
    for cls, count in stats["class_counts"].items():
        class_rows.append([cls, f"{count:,}", meanings[cls]])
    story.append(table(class_rows, widths=[1.2 * inch, 1.2 * inch, 3.7 * inch]))
    story.append(Spacer(1, 8))
    story.append(
        para(
            "In this run, most cells are Low or Very Low. This means many areas have weak access according to the selected data and scoring method.",
            styles["Body"],
        )
    )
    add_image(
        story,
        Path("outputs/maps/accessibility_map.png"),
        "Accessibility map: green means higher UAI, red means lower UAI.",
        styles,
        max_height=3.9 * inch,
    )
    story.append(PageBreak())

    story.append(heading("6. Classification Map", styles["H1"]))
    story.append(
        para(
            "The classification map groups each grid cell into a simple category: Very Low, Low, Moderate, High, or Very High. It is easier to read than exact numbers when presenting the project.",
            styles["Body"],
        )
    )
    add_image(
        story,
        Path("outputs/maps/classification_map.png"),
        "Classification map showing accessibility classes.",
        styles,
        max_height=5.1 * inch,
    )
    story.append(PageBreak())


def add_ml(story, stats, styles):
    story.append(heading("7. Machine Learning", styles["H1"]))
    story.append(
        para(
            "Machine learning is used after the UAI score is created. The model learns the relationship between the grid features and the accessibility result.",
            styles["Body"],
        )
    )
    for item in [
        "Classification predicts the category, such as Low or Moderate.",
        "Regression predicts the exact UAI number.",
        "The saved best classifier is used for future classification support.",
    ]:
        story.append(bullet(item, styles))

    ml = stats["ml"]
    rows = [
        ["Metric", "Value"],
        ["Best classifier", ml["best_model"]],
        ["Test accuracy", f"{ml['accuracy_pct']}%"],
        ["Regression MAE", ml["reg_mae"]],
        ["Regression R2", ml["reg_r2"]],
    ]
    story.append(table(rows, widths=[2.6 * inch, 2.2 * inch]))
    story.append(Spacer(1, 8))

    fi_rows = [["Rank", "Feature", "Importance"]]
    for index, (name, value) in enumerate(ml.get("feature_importance", []), start=1):
        fi_rows.append([index, name, value])
    story.append(table(fi_rows, widths=[0.7 * inch, 3.4 * inch, 1.4 * inch]))
    story.append(Spacer(1, 8))
    add_image(
        story,
        Path("outputs/charts/feature_importance.png"),
        "Feature importance chart from the best classifier.",
        styles,
        max_height=3.8 * inch,
    )
    story.append(PageBreak())

    story.append(heading("8. Model Performance Charts", styles["H1"]))
    add_image(
        story,
        Path("outputs/charts/regression_scatter.png"),
        "Regression scatter plot: points near the red line mean the predicted UAI is close to the actual UAI.",
        styles,
        max_height=3.4 * inch,
    )
    add_image(
        story,
        Path("outputs/charts/cm_xgboost.png"),
        "XGBoost confusion matrix: diagonal cells show correct classifications.",
        styles,
        max_height=3.1 * inch,
    )
    story.append(PageBreak())


def add_suggestions_and_outputs(story, stats, styles):
    story.append(heading("9. Suggested New Facilities", styles["H1"]))
    story.append(
        para(
            "The project suggests locations by looking for underserved cells. A location gets high priority when it has a weak UAI score and is far from existing facilities.",
            styles["Body"],
        )
    )

    for facility, title in [
        ("hospitals", "Suggested Hospitals"),
        ("schools", "Suggested Schools"),
        ("parks", "Suggested Parks"),
    ]:
        story.append(heading(title, styles["H2"]))
        rows = [["Rank", "Latitude", "Longitude", "Current UAI", "Priority"]]
        for index, row in enumerate(stats["suggestions"].get(facility, []), start=1):
            rows.append([index, row["lat"], row["lon"], row["uai"], row["priority"]])
        story.append(table(rows, widths=[0.6 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch]))
        story.append(Spacer(1, 6))

    add_image(
        story,
        Path("outputs/maps/simulation_comparison.png"),
        "What-if simulation map comparing accessibility before and after a new hospital placement.",
        styles,
        max_height=3.5 * inch,
    )
    story.append(PageBreak())

    story.append(heading("10. Important Output Files", styles["H1"]))
    output_rows = [
        ["File", "Purpose"],
        ["outputs/maps/accessibility_map.png", "Main UAI map."],
        ["outputs/maps/classification_map.png", "Map of accessibility classes."],
        ["outputs/maps/dashboard.png", "One-page visual dashboard."],
        ["outputs/maps/interactive_map.html", "Interactive browser map."],
        ["outputs/maps/simulation_comparison.png", "Before/after simulation result."],
        ["outputs/charts/feature_importance.png", "Most important ML features."],
        ["outputs/charts/regression_scatter.png", "Actual UAI vs predicted UAI."],
        ["outputs/charts/cm_xgboost.png", "XGBoost confusion matrix."],
        ["outputs/models/best_classifier.pkl", "Saved best classifier."],
        ["outputs/models/uai_regressor.pkl", "Saved UAI regression model."],
    ]
    story.append(table(output_rows, widths=[3.0 * inch, 3.1 * inch]))

    story.append(heading("11. How To Run", styles["H1"]))
    story.append(para("Open a terminal in the project folder, then run:", styles["Body"]))
    story.append(
        Preformatted(
            "pip install -r requirements.txt\npython main.py",
            ParagraphStyle(
                "Code",
                fontName="Courier",
                fontSize=8.5,
                leading=11,
                leftIndent=8,
                backColor=colors.HexColor("#F3F6FA"),
                borderPadding=6,
            ),
        )
    )
    story.append(PageBreak())


def add_glossary(story, styles):
    story.append(heading("12. Simple Viva Explanation", styles["H1"]))
    story.append(
        para(
            "This project helps smart city planning by checking service accessibility across Coimbatore. First, it downloads real map data from OpenStreetMap. Then it divides the city into small grid cells. For each grid cell, it calculates distances to facilities like hospitals, schools, and parks. These values are combined into a UAI score from 0 to 100. Low score areas are treated as underserved. Machine learning models are trained to classify areas and predict UAI scores. Finally, the project creates maps, charts, an interactive map, and suggested locations for new facilities.",
            styles["Body"],
        )
    )

    story.append(heading("13. Glossary", styles["H1"]))
    glossary = [
        ["Term", "Simple meaning"],
        ["GIS", "Working with map and location data."],
        ["OpenStreetMap", "Free map data used by the project."],
        ["GeoJSON", "A file format that stores map shapes and locations."],
        ["Grid cell", "One small square area used for analysis."],
        ["UAI", "Urban Accessibility Index, a score from 0 to 100."],
        ["MCDA", "A method that combines many decision factors."],
        ["Feature", "A useful number, such as distance or count."],
        ["Classification", "Predicting a category, such as Low or Moderate."],
        ["Regression", "Predicting an exact number, such as UAI 30.5."],
        ["XGBoost", "A strong tree-based machine learning model."],
        ["Folium", "A Python tool for making interactive maps."],
        ["Underserved area", "A place with poor access to important services."],
    ]
    story.append(table(glossary, widths=[1.6 * inch, 4.6 * inch]))

    story.append(heading("14. Conclusion", styles["H1"]))
    story.append(
        para(
            "The project shows how GIS and machine learning can support city planning. It measures where service access is weak, visualizes the result on maps, and suggests where new facilities may help.",
            styles["Body"],
        )
    )


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#4B5563"))
    canvas.drawString(0.55 * inch, 0.35 * inch, "Smart City GIS Project Documentation")
    canvas.drawRightString(A4[0] - 0.55 * inch, 0.35 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf():
    stats = collect_stats()
    DOCS_DIR.mkdir(exist_ok=True)
    styles = make_styles()
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.65 * inch,
        title="Smart City GIS Project Documentation",
        author="Smart-City-GIS-Project",
    )

    story = []
    add_title_page(story, stats, styles)
    add_overview(story, stats, styles)
    add_data_and_uai(story, stats, styles)
    add_results(story, stats, styles)
    add_ml(story, stats, styles)
    add_suggestions_and_outputs(story, stats, styles)
    add_glossary(story, styles)

    doc.build(story, onFirstPage=footer, onLaterPages=footer)

    stats_path = DOCS_DIR / "documentation_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"PDF created: {PDF_PATH}")
    print(f"Stats saved: {stats_path}")


if __name__ == "__main__":
    build_pdf()
