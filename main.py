import pandas as pd
from data.generate_data       import generate_dataset
from automata.dfa_builder     import DFABuilder, DFAMinimizer
from automata.nfa_matcher     import NFAMatcher
from automata.drift_detector  import DriftDetector
from ml.anomaly_scorer        import FeatureBuilder, AnomalyScorer
from ml.lstm_model            import LSTMScorer
from ml.hybrid_validator      import HybridValidator

def run_pipeline():
    print("=" * 55)
    print("  Hybrid Automata + ML Drift Detection Pipeline")
    print("=" * 55)

    # step 1: generate data
    print("\n[1/7] Generating synthetic user activity data...")
    df = generate_dataset()

    # step 2: build & minimize DFAs
    print("\n[2/7] Building behavioral DFAs...")
    builder   = DFABuilder(baseline_days=20)
    minimizer = DFAMinimizer()
    dfas      = {uid: minimizer.minimize(dfa)
                 for uid, dfa in builder.build_all(df).items()}

    # step 3: NFA pattern matching
    print("\n[3/7] Running NFA threat pattern matcher...")
    matcher = NFAMatcher(window_size=10)
    nfa_df  = matcher.match_all_users(df)
    if not nfa_df.empty:
        nfa_df.to_csv("data/nfa_matches.csv", index=False)

    # step 4: drift detection
    print("\n[4/7] Computing DFA drift scores...")
    detector  = DriftDetector(dfas)
    drift_df  = detector.score_all_days(df)

    # step 5: ML anomaly scoring
    print("\n[5/7] Training Isolation Forest...")
    feat_builder = FeatureBuilder()
    features     = feat_builder.build(df)
    scorer       = AnomalyScorer(contamination=0.05)
    scorer.fit(features)
    ml_df = scorer.score(features)
    ml_df.to_csv("data/ml_scores.csv", index=False)

    # step 6: LSTM (optional, takes ~30s)
    print("\n[6/7] Training LSTM autoencoder...")
    lstm = LSTMScorer(seq_len=10)
    lstm.train(df, epochs=5)

    # step 7: hybrid fusion
    print("\n[7/7] Fusing signals — hybrid validation...")
    validator = HybridValidator(w_drift=0.40, w_nfa=0.35, w_ml=0.25)
    results   = validator.fuse(drift_df, nfa_df, ml_df)
    results.to_csv("data/final_results.csv", index=False)

    metrics = validator.evaluate(results)
    print("\n" + "=" * 55)
    print("  FINAL EVALUATION METRICS")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:12s}: {v}")

    print("\n  Run dashboard with:")
    print("  streamlit run dashboard/app.py")
    print("=" * 55)

if __name__ == "__main__":
    run_pipeline()