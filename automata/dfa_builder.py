import pandas as pd
import json
from collections import defaultdict
from dataclasses import dataclass, field

# ── Data structure for a single user's DFA ───────────────────────
@dataclass
class UserDFA:
    user_id:      str
    states:       set        = field(default_factory=set)
    alphabet:     set        = field(default_factory=set)
    transitions:  dict       = field(default_factory=dict)
    start_state:  str        = "S0"
    accept_states: set       = field(default_factory=set)
    state_counts: dict       = field(default_factory=dict)  # how often each state is visited

    def add_transition(self, from_state: str, event: str, to_state: str, count: int = 1):
        self.states.update([from_state, to_state])
        self.alphabet.add(event)
        key = (from_state, event)
        if key not in self.transitions:
            self.transitions[key] = to_state
        # track how many times this transition was seen
        tkey = (from_state, event, to_state)
        self.state_counts[tkey] = self.state_counts.get(tkey, 0) + count

    def accepts(self, event_sequence: list[str]) -> tuple[bool, str, int]:
        """
        Run an event sequence through the DFA.
        Returns: (accepted, last_valid_state, drift_position)
        drift_position = -1 means no drift (fully accepted)
        """
        current = self.start_state
        for i, event in enumerate(event_sequence):
            key = (current, event)
            if key in self.transitions:
                current = self.transitions[key]
            else:
                # no valid transition = DRIFT detected
                return False, current, i
        accepted = current in self.accept_states
        return accepted, current, -1

    def get_drift_event(self, event_sequence: list[str]) -> dict | None:
        """Returns details about where and what caused the drift."""
        current = self.start_state
        for i, event in enumerate(event_sequence):
            key = (current, event)
            if key in self.transitions:
                current = self.transitions[key]
            else:
                return {
                    "drift_at_index":  i,
                    "drift_event":     event,
                    "from_state":      current,
                    "known_events":    [e for (s, e) in self.transitions if s == current],
                    "severity":        self._score_event(event)
                }
        return None

    def _score_event(self, event: str) -> str:
        """Assign threat severity based on event type."""
        high   = {"bulk_download", "privilege_escalation",
                  "mass_email_external", "account_enum"}
        medium = {"usb_connect", "sensitive_file_access",
                  "after_hours_login", "vpn_anomaly"}
        if event in high:
            return "HIGH"
        if event in medium:
            return "MEDIUM"
        return "LOW"

    def summary(self) -> dict:
        return {
            "user_id":       self.user_id,
            "num_states":    len(self.states),
            "alphabet_size": len(self.alphabet),
            "transitions":   len(self.transitions),
            "accept_states": list(self.accept_states)
        }


# ── DFA Builder: learns DFA from a user's event history ──────────
class DFABuilder:
    """
    Builds one DFA per user from their BASELINE (normal) event logs.
    Strategy: treat consecutive events as transitions.
    S0 -[login]-> S1 -[file_read]-> S2 ... etc.
    States are named by the event that produced them.
    """

    def __init__(self, baseline_days: int = 20):
        self.baseline_days = baseline_days  # use first N days as "normal"

    def build_for_user(self, user_df: pd.DataFrame) -> UserDFA:
        user_id = user_df["user_id"].iloc[0]
        dfa     = UserDFA(user_id=user_id)

        # use only baseline period to learn normal behavior
        baseline_df = user_df[user_df["day"] < self.baseline_days].copy()
        baseline_df = baseline_df.sort_values("timestamp")

        events    = baseline_df["event"].tolist()
        prev_state = "S0"

        for event in events:
            next_state = f"S_{event}"      # state named after the event
            dfa.add_transition(prev_state, event, next_state)
            prev_state = next_state

        # accept state = logout (session completed normally)
        dfa.states.add("S0")
        if "S_logout" in dfa.states:
            dfa.accept_states.add("S_logout")
        else:
            # fallback: last state seen is accept
            dfa.accept_states.add(prev_state)

        return dfa

    def build_all(self, df: pd.DataFrame) -> dict[str, UserDFA]:
        """Build one DFA per user. Returns {user_id: UserDFA}."""
        dfas = {}
        for user_id, group in df.groupby("user_id"):
            dfas[user_id] = self.build_for_user(group)
            print(f"  Built DFA for {user_id}: "
                  f"{len(dfas[user_id].states)} states, "
                  f"{len(dfas[user_id].transitions)} transitions")
        return dfas


# ── DFA Minimizer: Hopcroft's algorithm ──────────────────────────
class DFAMinimizer:
    """
    Reduces redundant states using Hopcroft's partition refinement.
    This is the core Theory of Computation contribution.
    """

    def minimize(self, dfa: UserDFA) -> UserDFA:
        if not dfa.states:
            return dfa

        alphabet      = list(dfa.alphabet)
        states        = list(dfa.states)
        accept        = dfa.accept_states
        non_accept    = dfa.states - accept

        # initial partition: {accept states} vs {non-accept states}
        partitions = []
        if accept:
            partitions.append(frozenset(accept))
        if non_accept:
            partitions.append(frozenset(non_accept))

        worklist = list(partitions)

        while worklist:
            splitter = worklist.pop()
            for symbol in alphabet:
                # find states that transition INTO splitter on symbol
                predecessors = {
                    s for s in states
                    if dfa.transitions.get((s, symbol)) in splitter
                }
                if not predecessors:
                    continue

                new_partitions = []
                for part in partitions:
                    inside  = part & predecessors
                    outside = part - predecessors
                    if inside and outside:
                        new_partitions.extend([
                            frozenset(inside),
                            frozenset(outside)
                        ])
                        if part in worklist:
                            worklist.remove(part)
                            worklist.extend([frozenset(inside),
                                             frozenset(outside)])
                        else:
                            # add smaller of the two
                            worklist.append(
                                frozenset(inside)
                                if len(inside) <= len(outside)
                                else frozenset(outside)
                            )
                    else:
                        new_partitions.append(part)
                partitions = new_partitions

        # build minimized DFA from partitions
        # representative = first element of each partition block
        def rep(state):
            for part in partitions:
                if state in part:
                    return min(part)   # canonical representative
            return state

        min_dfa = UserDFA(user_id=dfa.user_id + "_min")
        for (from_s, event), to_s in dfa.transitions.items():
            min_dfa.add_transition(rep(from_s), event, rep(to_s))

        min_dfa.accept_states = {rep(s) for s in dfa.accept_states}
        min_dfa.start_state   = rep(dfa.start_state)

        return min_dfa


# ── Run standalone ────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv("data/user_activity_logs.csv")

    print("Building DFAs for all users...")
    builder = DFABuilder(baseline_days=20)
    dfas    = builder.build_all(df)

    print("\nMinimizing DFAs...")
    minimizer = DFAMinimizer()
    min_dfas  = {uid: minimizer.minimize(dfa) for uid, dfa in dfas.items()}

    print("\n── DFA Summaries (minimized) ───────────────────────────")
    for uid, dfa in min_dfas.items():
        s = dfa.summary()
        print(f"  {uid}: {s['num_states']} states, "
              f"{s['transitions']} transitions, "
              f"accepts: {s['accept_states']}")

    # test: run a suspicious sequence through user U000's DFA
    test_user = list(min_dfas.keys())[0]
    test_seq  = ["login", "bulk_download", "file_read", "logout"]
    accepted, last_state, drift_pos = min_dfas[test_user].accepts(test_seq)
    drift_info = min_dfas[test_user].get_drift_event(test_seq)

    print(f"\n── Drift test on {test_user} ────────────────────────────")
    print(f"  Sequence : {test_seq}")
    print(f"  Accepted : {accepted}")
    print(f"  Drift at : position {drift_pos}")
    print(f"  Details  : {drift_info}")