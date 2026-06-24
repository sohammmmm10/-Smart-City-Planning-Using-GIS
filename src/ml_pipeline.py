"""
==========================================================
  Machine Learning Pipeline Module
  Trains classification and regression models to predict
  Urban Accessibility Index (UAI) and classify areas
  into development priority zones.
==========================================================
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    accuracy_score,
)
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings

warnings.filterwarnings("ignore")


class SmartCityMLPipeline:
    """ML models for urban planning decision support."""

    def __init__(self, grid_path):
        """
        Args:
            grid_path: Path to accessibility grid GeoJSON
        """
        self.gdf = gpd.read_file(grid_path)

        # Identify feature columns automatically
        self.feature_cols = [
            c
            for c in self.gdf.columns
            if c.startswith("dist_") or c.startswith("count_")
        ]

        self.scaler = StandardScaler()
        self.le = LabelEncoder()

        os.makedirs("outputs/models", exist_ok=True)
        os.makedirs("outputs/charts", exist_ok=True)

        print(f"[INFO] Loaded {len(self.gdf)} grid cells")
        print(f"[INFO] Feature columns ({len(self.feature_cols)}):")
        for col in self.feature_cols:
            print(f"  - {col}")

    def prepare_data(self):
        """
        Prepare feature matrix and labels for ML training.

        Returns:
            X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test
        """
        df = self.gdf[
            self.feature_cols + ["UAI", "accessibility_class"]
        ].copy()

        # Drop rows with missing UAI
        df = df.dropna(subset=["UAI"])

        # Fill missing feature values with median (or 0 if all NaN)
        for col in self.feature_cols:
            if df[col].isna().all():
                df[col] = 0.0
            else:
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val if not np.isnan(median_val) else 0.0)

        # Final safety: replace any remaining NaN/inf with 0
        df[self.feature_cols] = df[self.feature_cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)

        X = df[self.feature_cols].values
        y_reg = df["UAI"].values
        y_cls = self.le.fit_transform(
            df["accessibility_class"].astype(str)
        )

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split data
        (
            X_train, X_test,
            y_reg_train, y_reg_test,
            y_cls_train, y_cls_test,
        ) = train_test_split(
            X_scaled, y_reg, y_cls,
            test_size=0.2,
            random_state=42,
        )

        print(f"\n[DATA] Train: {len(X_train)}, Test: {len(X_test)}")
        print(f"[DATA] Classes: {list(self.le.classes_)}")

        return (
            X_train, X_test,
            y_reg_train, y_reg_test,
            y_cls_train, y_cls_test,
        )

    # ─────────────────────────────────────────────
    #  TASK 1: Classification
    # ─────────────────────────────────────────────
    def train_classifier(self):
        """
        Train Random Forest and XGBoost classifiers to predict
        accessibility zone classification.
        """
        (
            X_train, X_test,
            _, _,
            y_train, y_test,
        ) = self.prepare_data()

        models = {
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                use_label_encoder=False,
                eval_metric="mlogloss",
                random_state=42,
                verbosity=0,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.1,
                random_state=42,
            ),
        }

        results = {}

        for name, model in models.items():
            print(f"\n{'='*55}")
            print(f"  Training: {name}")
            print(f"{'='*55}")

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

            # Metrics
            acc = accuracy_score(y_test, y_pred)
            class_names = self.le.classes_
            report = classification_report(
                y_test, y_pred, target_names=class_names
            )
            print(report)

            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=5, scoring="accuracy"
            )
            print(
                f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} "
                f"(+/- {cv_scores.std():.4f})"
            )

            results[name] = {
                "model": model,
                "accuracy": acc,
                "cv_mean": cv_scores.mean(),
                "cv_std": cv_scores.std(),
            }

            # Plot confusion matrix
            self._plot_confusion_matrix(
                y_test, y_pred, class_names, name
            )

        # Save best model
        best_name = max(results, key=lambda k: results[k]["cv_mean"])
        best_model = results[best_name]["model"]
        joblib.dump(best_model, "outputs/models/best_classifier.pkl")
        joblib.dump(self.scaler, "outputs/models/scaler.pkl")
        joblib.dump(self.le, "outputs/models/label_encoder.pkl")

        print(f"\n{'='*55}")
        print(f"  BEST MODEL: {best_name}")
        print(f"  Test Accuracy: {results[best_name]['accuracy']:.4f}")
        print(f"  CV Accuracy:   {results[best_name]['cv_mean']:.4f}")
        print(f"  Saved to: outputs/models/best_classifier.pkl")
        print(f"{'='*55}")

        return results

    # ─────────────────────────────────────────────
    #  TASK 2: Regression
    # ─────────────────────────────────────────────
    def train_regressor(self):
        """
        Train Gradient Boosting Regressor to predict UAI score.
        """
        (
            X_train, X_test,
            y_train, y_test,
            _, _,
        ) = self.prepare_data()

        print(f"\n{'='*55}")
        print(f"  Training: Gradient Boosting Regressor")
        print(f"{'='*55}")

        model = GradientBoostingRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        print(f"\n  Mean Absolute Error (MAE): {mae:.2f}")
        print(f"  R-squared (R2):           {r2:.4f}")

        # Actual vs Predicted scatter plot
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(y_test, y_pred, alpha=0.4, s=10, c="steelblue", edgecolors="none")
        ax.plot([0, 100], [0, 100], "r--", lw=2, label="Perfect Prediction")
        ax.set_xlabel("Actual UAI", fontsize=12)
        ax.set_ylabel("Predicted UAI", fontsize=12)
        ax.set_title(
            f"UAI Prediction Performance\n"
            f"MAE = {mae:.2f} | R² = {r2:.3f}",
            fontsize=13,
        )
        ax.legend(fontsize=11)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            "outputs/charts/regression_scatter.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("  [OK] Scatter plot saved: outputs/charts/regression_scatter.png")

        # Residual plot
        fig, ax = plt.subplots(figsize=(8, 5))
        residuals = y_test - y_pred
        ax.scatter(y_pred, residuals, alpha=0.4, s=10, c="coral", edgecolors="none")
        ax.axhline(y=0, color="black", linestyle="-", lw=1)
        ax.set_xlabel("Predicted UAI")
        ax.set_ylabel("Residual (Actual - Predicted)")
        ax.set_title("Residual Plot")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(
            "outputs/charts/residual_plot.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("  [OK] Residual plot saved: outputs/charts/residual_plot.png")

        # Save model
        joblib.dump(model, "outputs/models/uai_regressor.pkl")
        print(f"  [OK] Model saved: outputs/models/uai_regressor.pkl")

        return model

    # ─────────────────────────────────────────────
    #  TASK 3: Feature Importance
    # ─────────────────────────────────────────────
    def plot_feature_importance(self):
        """Visualize which urban factors matter most for accessibility."""
        model_path = "outputs/models/best_classifier.pkl"
        if not os.path.exists(model_path):
            print("[ERROR] Train classifier first!")
            return

        model = joblib.load(model_path)
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        # Clean labels
        labels = []
        for i in indices:
            label = self.feature_cols[i]
            label = label.replace("dist_", "Distance to ")
            label = label.replace("count_", "Density of ")
            label = label.replace("_", " ").title()
            labels.append(label)

        fig, ax = plt.subplots(figsize=(10, 7))
        colors = plt.cm.RdYlGn(importances[indices] / importances.max())
        bars = ax.barh(
            range(len(indices)),
            importances[indices],
            color=colors,
            edgecolor="grey",
            linewidth=0.5,
        )
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels(labels, fontsize=10)
        ax.set_xlabel("Feature Importance Score", fontsize=12)
        ax.set_title(
            "Key Factors Affecting Urban Accessibility",
            fontsize=14,
            fontweight="bold",
        )
        ax.invert_yaxis()
        ax.grid(True, axis="x", alpha=0.3)

        # Add value labels
        for bar_item, val in zip(bars, importances[indices]):
            ax.text(
                bar_item.get_width() + 0.005,
                bar_item.get_y() + bar_item.get_height() / 2,
                f"{val:.3f}",
                va="center",
                fontsize=9,
            )

        fig.tight_layout()
        fig.savefig(
            "outputs/charts/feature_importance.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        print("[OK] Feature importance chart saved: outputs/charts/feature_importance.png")

    # ─────────────────────────────────────────────
    #  TASK 4: What-If Simulation
    # ─────────────────────────────────────────────
    def simulate_new_facility(self, grid_path, facility_type, location_idx):
        """
        What-if analysis: Predict how adding a new facility
        at a given location changes the city's accessibility.

        Args:
            grid_path: Path to grid GeoJSON
            facility_type: e.g., "hospitals"
            location_idx: Index of grid cell for new facility

        Returns:
            uai_before, uai_after: Arrays of UAI scores
        """
        model = joblib.load("outputs/models/uai_regressor.pkl")

        # Load the saved scaler (fitted during training)
        scaler_path = "outputs/models/scaler.pkl"
        if os.path.exists(scaler_path):
            saved_scaler = joblib.load(scaler_path)
        else:
            # Fallback: fit scaler on current data
            saved_scaler = self.scaler
            self.prepare_data()  # This fits self.scaler
            saved_scaler = self.scaler

        gdf = gpd.read_file(grid_path)

        # Available feature columns
        feat_cols = [
            c for c in gdf.columns
            if c.startswith("dist_") or c.startswith("count_")
        ]

        # BEFORE scenario
        X_before = saved_scaler.transform(
            gdf[feat_cols].fillna(0).values
        )
        uai_before = model.predict(X_before)

        # AFTER scenario - simulate reduced distances
        dist_col = f"dist_{facility_type}"
        if dist_col not in gdf.columns:
            print(f"[ERROR] {dist_col} not in data")
            return uai_before, uai_before

        gdf_sim = gdf.copy()
        new_loc = gdf_sim.geometry.iloc[location_idx].centroid

        # Calculate distance from every cell to the new facility
        gdf_sim_proj = gdf_sim.to_crs(epsg=3857)
        new_loc_proj = gdf_sim_proj.geometry.iloc[location_idx].centroid
        new_distances = gdf_sim_proj.geometry.centroid.distance(new_loc_proj)

        # Update: each cell takes the minimum of old distance or new distance
        gdf_sim[dist_col] = np.minimum(
            gdf_sim[dist_col].fillna(0).values,
            new_distances.values,
        )

        X_after = saved_scaler.transform(
            gdf_sim[feat_cols].fillna(0).values
        )
        uai_after = model.predict(X_after)

        # Results
        improvement = uai_after.mean() - uai_before.mean()
        cells_improved = (uai_after > uai_before).sum()

        print(f"\n{'='*55}")
        print(f"  WHAT-IF SIMULATION: New {facility_type}")
        print(f"{'='*55}")
        print(f"  Location:       Cell #{location_idx}")
        print(f"  Coordinates:    ({new_loc.y:.4f}, {new_loc.x:.4f})")
        print(f"  UAI Before:     {uai_before.mean():.2f}")
        print(f"  UAI After:      {uai_after.mean():.2f}")
        print(f"  Improvement:    +{improvement:.2f} points")
        print(f"  Cells Improved: {cells_improved}/{len(gdf)}")
        print(f"{'='*55}")

        return uai_before, uai_after

    # ─────────────────────────────────────────────
    #  Helper: Confusion Matrix Plot
    # ─────────────────────────────────────────────
    def _plot_confusion_matrix(self, y_true, y_pred, class_names, model_name):
        """Generate and save confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            linewidths=0.5,
            linecolor="grey",
        )
        ax.set_xlabel("Predicted", fontsize=12)
        ax.set_ylabel("Actual", fontsize=12)
        ax.set_title(f"Confusion Matrix - {model_name}", fontsize=13)
        ax.tick_params(axis="both", labelsize=9)

        fname = model_name.lower().replace(" ", "_")
        path = f"outputs/charts/cm_{fname}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  [OK] Confusion matrix saved: {path}")


# ---- Run directly ----
if __name__ == "__main__":
    pipeline = SmartCityMLPipeline(
        "data/processed/accessibility_grid.geojson"
    )
    pipeline.train_classifier()
    pipeline.train_regressor()
    pipeline.plot_feature_importance()
