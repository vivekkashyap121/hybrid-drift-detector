import sys, os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import pandas as pd
from automata.dfa_builder   import DFABuilder, DFAMinimizer
from automata.nfa_matcher   import NFAMatcher, THREAT_PATTERNS
from automata.drift_detector import DriftDetector

# load the already-built DFAs
df      = pd.read_csv("data/user_activity_logs.csv")
builder = DFABuilder(baseline_days=20)
minimizer = DFAMinimizer()
dfas    = {uid: minimizer.minimize(dfa)
           for uid, dfa in builder.build_all(df).items()}

# pick any user to demo
USER = "U000"
dfa  = dfas[USER]

print(f"\n=== Live Demo: testing sequences against {USER}'s DFA ===")
print(f"Baseline alphabet (normal events): {sorted(dfa.alphabet)}\n")

# sequences to test live
test_cases = [
    {
        "label":    "Normal workday",
        "sequence": ["login", "file_read", "db_query", "email_send", "logout"]
    },
    {
        "label":    "Suspicious - bulk download",
        "sequence": ["login", "bulk_download", "file_read", "logout"]
    },
    {
        "label":    "Exfiltration pattern",
        "sequence": ["after_hours_login", "bulk_download", "usb_connect"]
    },
    {
        "label":    "Privilege abuse",
        "sequence": ["login", "privilege_escalation", "sensitive_file_access", "logout"]
    },
]

matcher = NFAMatcher()

for case in test_cases:
    seq      = case["sequence"]
    accepted, last_state, drift_pos = dfa.accepts(seq)
    drift    = dfa.get_drift_event(seq)
    nfa_hits = matcher.match_sequence(seq)

    print(f"Sequence  : {seq}")
    print(f"Label     : {case['label']}")
    print(f"DFA result: {'ACCEPTED - normal' if accepted else 'REJECTED - drift detected'}")
    if drift:
        print(f"Drift at  : position {drift['drift_at_index']} "
              f"(event: '{drift['drift_event']}', severity: {drift['severity']})")
        print(f"Expected  : {drift['known_events']}")
    if nfa_hits:
        for hit in nfa_hits:
            print(f"NFA match : pattern '{hit['pattern']}' "
                  f"(severity: {hit['severity']})")
    print("-" * 55)