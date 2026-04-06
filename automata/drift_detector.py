import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import numpy as np
from automata.dfa_builder import DFABuilder, DFAMinimizer, UserDFA

# ── Drift score for one user on one day ──────────────────────────
class DriftDetector:
    """
    Computes a formal drift score between a user's current
    behavior and their baseline DFA.

    Drift score = weighted sum of:
      - rejection rate   (how many sequences the DFA rejects)
      - unknown events   (events never seen in baseline)
      - severity weight  (HIGH events score more)
      - time anomaly     (after-hours activity)
    """

    SEVERITY_WEIGHTS = {"HIGH": 3.0, "MEDIUM": 1.5, "LOW": 0.5}

    def __init__(self, dfas: dict, window: int = 1):
        self.dfas   = dfas    # {user_id: UserDFA}
        self.window = window  # days per scoring window

    def score_user_day(self, user_id: str,
                       day_events: list[dict]) -> dict:
        dfa    = self.dfas.get(user_id)
        if not dfa or not day_events:
            return self._empty_score(user_id)

        events     = [e["event"] for e in day_events]
        hours      = [e.get("hour", 12) for e in day_events]
        total      = len(events)

        # 1. rejection rate
        rejected = sum(
            1 for e in events
            if (dfa.start_state, e) not in dfa.transitions
            and not any(v == e for (_, v) in dfa.transitions)
        )

        # 2. unknown events (never in baseline alphabet)
        unknown = [e for e in events if e not in dfa.alphabet]

        # 3. severity-weighted threat score
        threat_score = sum(
            self.SEVERITY_WEIGHTS.get(dfa._score_event(e), 0.5)
            for e in events
            if e not in dfa.alphabet
        )

        # 4. after-hours ratio
        after_hours = sum(1 for h in hours if h < 7 or h > 20)
        time_score  = after_hours / max(total, 1)

        # 5. sequence-level drift: run sliding windows through DFA
        seq_rejections = 0
        win = 5
        for i in range(max(1, len(events) - win + 1)):
            window_seq = events[i:i + win]
            accepted, _, drift_pos = dfa.accepts(window_seq)
            if not accepted and drift_pos >= 0:
                seq_rejections += 1

        seq_drift = seq_rejections / max(1, len(events))

        # combine into final drift score (0.0 → 1.0+)
        drift = (
            0.30 * min(rejected / max(total, 1), 1.0) +
            0.25 * min(len(unknown) / max(total, 1), 1.0) +
            0.20 * min(threat_score / 10.0, 1.0) +
            0.15 * time_score +
            0.10 * seq_drift
        )

        return {
            "user_id":       user_id,
            "total_events":  total,
            "rejected":      rejected,
            "unknown":       len(unknown),
            "unknown_events": list(set(unknown)),
            "threat_score":  round(threat_score, 2),
            "time_score":    round(time_score, 3),
            "seq_drift":     round(seq_drift, 3),
            "drift_score":   round(drift, 4),
            "alert":         drift > 0.35
        }

    def score_all_days(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score every user for every day. Returns full drift timeline."""
        records = []
        df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour

        for user_id, udf in df.groupby("user_id"):
            for day, ddf in udf.groupby("day"):
                day_events = ddf[["event", "hour"]].to_dict("records")
                score = self.score_user_day(user_id, day_events)
                score["day"] = day
                score["is_malicious"] = ddf["is_malicious"].iloc[0]
                records.append(score)

        result = pd.DataFrame(records)
        result.to_csv("data/drift_scores.csv", index=False)
        print("✅ Drift scores saved → data/drift_scores.csv")
        return result

    def _empty_score(self, user_id):
        return {"user_id": user_id, "drift_score": 0.0, "alert": False}


# ── Symmetric difference metric (formal language distance) ────────
def language_distance(dfa_a: UserDFA, dfa_b: UserDFA) -> float:
    """
    Estimates the distance between two DFAs as the fraction of
    events in one's alphabet not accepted by the other.
    Used to compare a user's current vs baseline DFA.
    """
    shared   = dfa_a.alphabet & dfa_b.alphabet
    only_a   = dfa_a.alphabet - dfa_b.alphabet
    only_b   = dfa_b.alphabet - dfa_a.alphabet
    total    = len(dfa_a.alphabet | dfa_b.alphabet)
    if total == 0:
        return 0.0
    distance = (len(only_a) + len(only_b)) / total
    return round(distance, 4)


if __name__ == "__main__":
    df = pd.read_csv("data/user_activity_logs.csv")

    builder   = DFABuilder(baseline_days=20)
    minimizer = DFAMinimizer()
    dfas      = {uid: minimizer.minimize(dfa)
                 for uid, dfa in builder.build_all(df).items()}

    detector = DriftDetector(dfas)
    scores   = detector.score_all_days(df)

    print("\n── Top drifting users (avg score) ──────────────────────")
    summary = scores.groupby("user_id")["drift_score"].mean().sort_values(ascending=False)
    print(summary.head(8).to_string())

    print("\n── Alerts triggered ────────────────────────────────────")
    alerts = scores[scores["alert"]]
    print(f"  Total alert days : {len(alerts)}")
    print(f"  Unique users     : {alerts['user_id'].nunique()}")
    print(alerts[["user_id","day","drift_score","unknown_events"]].head(10).to_string(index=False))