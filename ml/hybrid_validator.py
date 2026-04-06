import pandas as pd
import numpy as np

# ── Hybrid fusion: automata drift + ML anomaly ────────────────────
class HybridValidator:
    """
    Fuses signals from three sources:
      1. DFA drift score      (formal automata)
      2. NFA pattern matches  (threat signatures)
      3. ML anomaly score     (Isolation Forest)

    Final risk score = weighted combination.
    An alert fires only when MULTIPLE signals agree — reducing false positives.
    """

    def __init__(self,
                 w_drift: float = 0.40,
                 w_nfa:   float = 0.35,
                 w_ml:    float = 0.25,
                 threshold: float = 0.50):
        assert abs(w_drift + w_nfa + w_ml - 1.0) < 1e-6, "Weights must sum to 1"
        self.w_drift    = w_drift
        self.w_nfa      = w_nfa
        self.w_ml       = w_ml
        self.threshold  = threshold

    def fuse(self, drift_df: pd.DataFrame,
             nfa_df: pd.DataFrame,
             ml_df: pd.DataFrame) -> pd.DataFrame:

        # NFA: count matches per user per day
        if not nfa_df.empty and "user_id" in nfa_df.columns:
            nfa_df["day"] = pd.to_datetime(
                nfa_df["timestamp_start"]).dt.day - 1
            nfa_counts = (nfa_df.groupby(["user_id", "day"])
                          .size().reset_index(name="nfa_matches"))
            nfa_counts["nfa_score"] = np.clip(
                nfa_counts["nfa_matches"] / 5.0, 0, 1)
        else:
            nfa_counts = pd.DataFrame(
                columns=["user_id", "day", "nfa_score"])

        # merge all signals
        merged = drift_df[["user_id","day","drift_score","is_malicious"]].copy()
        merged = merged.merge(
            ml_df[["user_id","day","anomaly_score"]], on=["user_id","day"], how="left")
        merged = merged.merge(
            nfa_counts[["user_id","day","nfa_score"]], on=["user_id","day"], how="left")

        merged["anomaly_score"] = merged["anomaly_score"].fillna(0)
        merged["nfa_score"]     = merged["nfa_score"].fillna(0)

        # weighted fusion
        merged["risk_score"] = (
            self.w_drift * merged["drift_score"] +
            self.w_nfa   * merged["nfa_score"] +
            self.w_ml    * merged["anomaly_score"]
        ).round(4)

        # alert fires when risk exceeds threshold
        merged["final_alert"] = merged["risk_score"] >= self.threshold

        # signal agreement (how many of the 3 agree)
        merged["signals_firing"] = (
            (merged["drift_score"]   > 0.35).astype(int) +
            (merged["nfa_score"]     > 0.0).astype(int) +
            (merged["anomaly_score"] > 0.65).astype(int)
        )

        merged["confidence"] = merged["signals_firing"].map(
            {0: "none", 1: "low", 2: "medium", 3: "high"})

        return merged

    def evaluate(self, results: pd.DataFrame) -> dict:
        """Compute precision, recall, F1 against ground truth."""
        y_true = results["is_malicious"].astype(int)
        y_pred = results["final_alert"].astype(int)

        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()

        precision = tp / (tp + fp + 1e-9)
        recall    = tp / (tp + fn + 1e-9)
        f1        = 2 * precision * recall / (precision + recall + 1e-9)
        accuracy  = (tp + tn) / len(results)

        return {
            "precision": round(precision, 3),
            "recall":    round(recall, 3),
            "f1_score":  round(f1, 3),
            "accuracy":  round(accuracy, 3),
            "tp": int(tp), "fp": int(fp),
            "fn": int(fn), "tn": int(tn)
        }


if __name__ == "__main__":
    drift_df = pd.read_csv("data/drift_scores.csv")
    ml_df    = pd.read_csv("data/ml_scores.csv")
    try:
        nfa_df = pd.read_csv("data/nfa_matches.csv")
    except FileNotFoundError:
        nfa_df = pd.DataFrame()

    validator = HybridValidator(w_drift=0.40, w_nfa=0.35, w_ml=0.25)
    results   = validator.fuse(drift_df, nfa_df, ml_df)
    results.to_csv("data/final_results.csv", index=False)

    print("── Final hybrid results ─────────────────────────────────")
    print(results[["user_id","day","drift_score","nfa_score",
                   "anomaly_score","risk_score",
                   "confidence","final_alert"]].head(20).to_string(index=False))

    metrics = validator.evaluate(results)
    print("\n── Evaluation metrics ──────────────────────────────────")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v}")

    print("\n── High-confidence alerts ──────────────────────────────")
    high = results[results["confidence"] == "high"]
    print(high[["user_id","day","risk_score"]].to_string(index=False))
    print("\n✅ Final results saved → data/final_results.csv")