import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder
import joblib, os

# ── Feature engineering ───────────────────────────────────────────
class FeatureBuilder:
    """Converts raw event logs into ML-ready feature vectors per user per day."""

    ALL_EVENTS = [
        "login","logout","file_read","file_write","email_send",
        "web_browse","print_doc","db_query","bulk_download",
        "usb_connect","after_hours_login","privilege_escalation",
        "mass_email_external","sensitive_file_access",
        "vpn_anomaly","account_enum"
    ]

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour
        records = []

        for (user_id, day), gdf in df.groupby(["user_id", "day"]):
            counts  = gdf["event"].value_counts()
            row     = {"user_id": user_id, "day": day}

            # event frequency features
            for ev in self.ALL_EVENTS:
                row[f"cnt_{ev}"] = counts.get(ev, 0)

            # time-based features
            row["after_hours_ratio"] = ((gdf["hour"] < 7) | (gdf["hour"] > 20)).mean()
            row["unique_events"]     = gdf["event"].nunique()
            row["total_events"]      = len(gdf)
            row["peak_hour"]         = gdf["hour"].mode()[0] if len(gdf) else 12

            # threat event ratio
            threat_evs = {"bulk_download","usb_connect","after_hours_login",
                          "privilege_escalation","mass_email_external",
                          "sensitive_file_access","vpn_anomaly","account_enum"}
            row["threat_ratio"] = sum(counts.get(e, 0) for e in threat_evs) / max(len(gdf), 1)

            row["is_malicious"] = gdf["is_malicious"].iloc[0]
            records.append(row)

        return pd.DataFrame(records).fillna(0)


# ── Isolation Forest scorer ───────────────────────────────────────
class AnomalyScorer:

    def __init__(self, contamination: float = 0.05):
        self.contamination = contamination
        self.model         = None
        self.feature_cols  = None

    def fit(self, features_df: pd.DataFrame):
        self.feature_cols = [c for c in features_df.columns
                             if c not in ("user_id","day","is_malicious")]
        X = features_df[self.feature_cols].values
        self.model = IsolationForest(
            n_estimators=200,
            contamination=self.contamination,
            random_state=42
        )
        self.model.fit(X)
        os.makedirs("data", exist_ok=True)
        joblib.dump(self.model, "data/iforest_model.pkl")
        print("✅ Isolation Forest trained and saved.")

    def score(self, features_df: pd.DataFrame) -> pd.DataFrame:
        X      = features_df[self.feature_cols].values
        raw    = self.model.decision_function(X)   # higher = more normal
        scores = 1 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-9)
        out    = features_df[["user_id","day","is_malicious"]].copy()
        out["anomaly_score"] = np.round(scores, 4)
        out["ml_alert"]      = scores > 0.65
        return out


if __name__ == "__main__":
    df       = pd.read_csv("data/user_activity_logs.csv")
    builder  = FeatureBuilder()
    features = builder.build(df)

    scorer = AnomalyScorer(contamination=0.05)
    scorer.fit(features)
    results = scorer.score(features)
    results.to_csv("data/ml_scores.csv", index=False)

    print(f"\n── ML anomaly alerts ───────────────────────────────────")
    alerts = results[results["ml_alert"]]
    print(f"  Alert days     : {len(alerts)}")
    print(f"  Unique users   : {alerts['user_id'].nunique()}")
    print(alerts.groupby("user_id")["anomaly_score"].mean()
          .sort_values(ascending=False).head(8).to_string())
    print("\n✅ ML scores saved → data/ml_scores.csv")