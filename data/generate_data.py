import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta

# ── Reproducibility ──────────────────────────────────────────────
random.seed(42)
np.random.seed(42)

# ── Config ───────────────────────────────────────────────────────
NUM_USERS        = 20       # total users
NUM_MALICIOUS    = 4        # users who become insider threats
DAYS             = 30       # simulation window
EVENTS_PER_DAY   = 15       # avg events per user per day
OUTPUT_PATH      = "data/user_activity_logs.csv"

# ── Event vocabulary ─────────────────────────────────────────────
NORMAL_EVENTS = [
    "login", "logout", "file_read", "file_write",
    "email_send", "web_browse", "print_doc", "db_query"
]

THREAT_EVENTS = [
    "bulk_download", "usb_connect", "after_hours_login",
    "privilege_escalation", "mass_email_external",
    "sensitive_file_access", "vpn_anomaly", "account_enum"
]

DEPARTMENTS = ["engineering", "finance", "hr", "sales", "it"]

# ── Helpers ──────────────────────────────────────────────────────
def random_time(is_threat: bool, day_offset: int) -> datetime:
    base = datetime(2024, 1, 1) + timedelta(days=day_offset)
    if is_threat and random.random() < 0.4:
        # threat actors often act after hours
        hour = random.choice([0, 1, 2, 22, 23])
    else:
        hour = random.randint(8, 18)
    minute = random.randint(0, 59)
    return base + timedelta(hours=hour, minutes=minute)


def generate_user_events(user_id: str, is_malicious: bool,
                         dept: str) -> list[dict]:
    events = []
    # threat behavior ramps up in the final 10 days
    threat_ramp_start = DAYS - 10

    for day in range(DAYS):
        n_events = np.random.poisson(EVENTS_PER_DAY)
        is_threat_day = is_malicious and day >= threat_ramp_start

        for _ in range(n_events):
            # malicious users mix threat events into normal activity
            if is_threat_day and random.random() < 0.35:
                event = random.choice(THREAT_EVENTS)
            else:
                event = random.choice(NORMAL_EVENTS)

            events.append({
                "user_id":    user_id,
                "department": dept,
                "event":      event,
                "timestamp":  random_time(is_threat_day, day),
                "is_malicious": is_malicious,
                "day":        day
            })

    return events


# ── Main generator ────────────────────────────────────────────────
def generate_dataset() -> pd.DataFrame:
    all_events = []

    malicious_ids = random.sample(range(NUM_USERS), NUM_MALICIOUS)

    for i in range(NUM_USERS):
        user_id    = f"U{i:03d}"
        dept       = random.choice(DEPARTMENTS)
        is_bad     = i in malicious_ids
        all_events.extend(generate_user_events(user_id, is_bad, dept))

    df = pd.DataFrame(all_events)
    df = df.sort_values("timestamp").reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"✅ Dataset saved → {OUTPUT_PATH}")
    print(f"   Total events   : {len(df)}")
    print(f"   Users          : {NUM_USERS}  ({NUM_MALICIOUS} malicious)")
    print(f"   Malicious users: {[f'U{i:03d}' for i in malicious_ids]}")
    print(f"   Date range     : {df['timestamp'].min()} → {df['timestamp'].max()}")
    return df


# ── Quick visual summary ──────────────────────────────────────────
def summarize(df: pd.DataFrame):
    print("\n── Event distribution ──────────────────────────────")
    print(df["event"].value_counts().to_string())

    print("\n── Malicious vs normal events ──────────────────────")
    print(df["is_malicious"].value_counts().rename(
        {True: "malicious", False: "normal"}).to_string())

    print("\n── Events per department ───────────────────────────")
    print(df["department"].value_counts().to_string())


if __name__ == "__main__":
    df = generate_dataset()
    summarize(df)