import pandas as pd
from dataclasses import dataclass, field
from collections import defaultdict

# ── Threat pattern definitions ────────────────────────────────────
# Each pattern is a named sequence of events.
# The NFA tries to match each pattern anywhere in the event stream.

THREAT_PATTERNS = {
    "data_exfiltration": [
        "after_hours_login",
        "bulk_download",
        "usb_connect"
    ],
    "privilege_abuse": [
        "privilege_escalation",
        "sensitive_file_access"
    ],
    "mass_leak": [
        "bulk_download",
        "mass_email_external"
    ],
    "recon_attack": [
        "account_enum",
        "privilege_escalation",
        "sensitive_file_access"
    ],
    "vpn_exfil": [
        "vpn_anomaly",
        "bulk_download"
    ]
}


# ── NFA state for one active pattern match attempt ────────────────
@dataclass
class NFAThread:
    """Represents one active 'thread' in the NFA simulation."""
    pattern_name: str
    pattern:      list[str]
    position:     int = 0          # how many events matched so far
    start_index:  int = 0          # where in event stream this thread started

    @property
    def is_complete(self) -> bool:
        return self.position >= len(self.pattern)

    @property
    def next_expected(self) -> str | None:
        if self.is_complete:
            return None
        return self.pattern[self.position]


# ── NFA Matcher ───────────────────────────────────────────────────
class NFAMatcher:
    """
    Simulates an NFA over an event stream using the subset construction
    approach: maintains a SET of active threads (states) at each step.

    For each new event:
      1. Spawn a new thread for every pattern that starts with this event
      2. Advance all existing threads if next_expected matches
      3. Collect completed threads as matches
      4. Drop threads that didn't advance (dead threads)
    """

    def __init__(self, patterns: dict[str, list[str]] = None,
                 window_size: int = 10):
        self.patterns    = patterns or THREAT_PATTERNS
        self.window_size = window_size   # max gap allowed between pattern events

    def match_sequence(self, events: list[str],
                       timestamps: list = None) -> list[dict]:
        """
        Run the NFA over a full event sequence.
        Returns list of match records wherever a threat pattern completes.
        """
        matches      = []
        active       = []   # list of NFAThread currently alive

        for i, event in enumerate(events):
            newly_completed = []
            still_active    = []

            # step 1: try to advance all existing threads
            for thread in active:
                # kill thread if it's been open too long (window exceeded)
                if i - thread.start_index > self.window_size:
                    continue

                if thread.next_expected == event:
                    thread.position += 1
                    if thread.is_complete:
                        newly_completed.append((thread, i))
                    else:
                        still_active.append(thread)
                else:
                    still_active.append(thread)   # keep waiting

            # step 2: spawn fresh threads for patterns starting with this event
            for name, pattern in self.patterns.items():
                if pattern[0] == event:
                    new_thread = NFAThread(
                        pattern_name=name,
                        pattern=pattern,
                        position=1,
                        start_index=i
                    )
                    if new_thread.is_complete:
                        newly_completed.append((new_thread, i))
                    else:
                        still_active.append(new_thread)

            active = still_active

            # step 3: record completed matches
            for thread, end_idx in newly_completed:
                ts_start = timestamps[thread.start_index] if timestamps else None
                ts_end   = timestamps[end_idx] if timestamps else None
                matches.append({
                    "pattern":      thread.pattern_name,
                    "sequence":     thread.pattern,
                    "start_index":  thread.start_index,
                    "end_index":    end_idx,
                    "span":         end_idx - thread.start_index + 1,
                    "timestamp_start": ts_start,
                    "timestamp_end":   ts_end,
                    "severity":     self._severity(thread.pattern_name)
                })

        return matches

    def match_user(self, user_df: pd.DataFrame) -> list[dict]:
        """Convenience: run NFA on a single user's event DataFrame."""
        user_df   = user_df.sort_values("timestamp")
        events    = user_df["event"].tolist()
        timestamps = user_df["timestamp"].tolist()
        matches   = self.match_sequence(events, timestamps)
        for m in matches:
            m["user_id"] = user_df["user_id"].iloc[0]
        return matches

    def match_all_users(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run NFA on all users. Returns a DataFrame of all matches."""
        all_matches = []
        for user_id, group in df.groupby("user_id"):
            matches = self.match_user(group)
            all_matches.extend(matches)
            if matches:
                print(f"  {user_id}: {len(matches)} pattern match(es) found")
        return pd.DataFrame(all_matches) if all_matches else pd.DataFrame()

    def _severity(self, pattern_name: str) -> str:
        high   = {"data_exfiltration", "recon_attack"}
        medium = {"privilege_abuse", "mass_leak", "vpn_exfil"}
        if pattern_name in high:
            return "HIGH"
        if pattern_name in medium:
            return "MEDIUM"
        return "LOW"


# ── NFA → DFA conversion (subset construction) ───────────────────
class SubsetConstructor:
    """
    Converts the NFA pattern set into an equivalent DFA
    using the classical subset construction algorithm.
    This is used for formal equivalence proofs in the report.
    """

    def __init__(self, patterns: dict[str, list[str]] = None):
        self.patterns = patterns or THREAT_PATTERNS
        self._build_nfa_table()

    def _build_nfa_table(self):
        """Build NFA transition table from patterns."""
        self.nfa_states     = {}   # state_id → {event: [next_state_ids]}
        self.accept_states  = set()
        state_counter       = [0]

        def new_state():
            s = f"n{state_counter[0]}"
            state_counter[0] += 1
            self.nfa_states[s] = defaultdict(list)
            return s

        self.start = new_state()   # shared NFA start state

        for name, pattern in self.patterns.items():
            prev = self.start
            for i, event in enumerate(pattern):
                curr = new_state()
                self.nfa_states[prev][event].append(curr)
                prev = curr
            self.accept_states.add(prev)   # last state = accept

    def construct(self) -> dict:
        """
        Returns the DFA transition table as a dict:
        { frozenset_of_nfa_states: { event: frozenset_of_nfa_states } }
        """
        alphabet  = set()
        for transitions in self.nfa_states.values():
            alphabet.update(transitions.keys())

        start_set = frozenset([self.start])
        dfa_table = {}
        worklist  = [start_set]
        visited   = set()

        while worklist:
            current_set = worklist.pop()
            if current_set in visited:
                continue
            visited.add(current_set)
            dfa_table[current_set] = {}

            for symbol in alphabet:
                next_set = frozenset(
                    ns
                    for s in current_set
                    for ns in self.nfa_states.get(s, {}).get(symbol, [])
                )
                if next_set:
                    dfa_table[current_set][symbol] = next_set
                    if next_set not in visited:
                        worklist.append(next_set)

        dfa_accepts = {
            s for s in dfa_table
            if s & self.accept_states
        }

        return {
            "states":        len(dfa_table),
            "alphabet":      len(alphabet),
            "accept_states": len(dfa_accepts),
            "table":         {str(k): {e: str(v) for e, v in t.items()}
                              for k, t in dfa_table.items()}
        }


# ── Run standalone ────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv("data/user_activity_logs.csv")

    print("Running NFA pattern matcher on all users...\n")
    matcher = NFAMatcher(window_size=10)
    results = matcher.match_all_users(df)

    if results.empty:
        print("No threat patterns matched.")
    else:
        print(f"\n── Total pattern matches: {len(results)} ─────────────────")
        print(results[["user_id", "pattern", "severity",
                        "span", "timestamp_start"]].to_string(index=False))

        print("\n── Matches by pattern ──────────────────────────────────")
        print(results["pattern"].value_counts().to_string())

        print("\n── Matches by user ─────────────────────────────────────")
        print(results["user_id"].value_counts().to_string())

    print("\n── Subset construction (NFA → DFA) ─────────────────────")
    sc  = SubsetConstructor()
    dfa = sc.construct()
    print(f"  NFA patterns : {len(THREAT_PATTERNS)}")
    print(f"  DFA states   : {dfa['states']}")
    print(f"  DFA alphabet : {dfa['alphabet']}")
    print(f"  Accept states: {dfa['accept_states']}")

    # save results for next steps
    if not results.empty:
        results.to_csv("data/nfa_matches.csv", index=False)
        print("\n✅ Matches saved → data/nfa_matches.csv")