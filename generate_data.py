"""Generate fictional machine snapshots and next-24-hour failure outcomes."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SEED = 42
DAYS = 240
TYPES = [
    ("CNC machine", 55, 1.8, 3200, 17),
    ("Industrial pump", 46, 1.5, 1450, 12),
    ("Conveyor drive", 45, 1.3, 1100, 9),
    ("Hydraulic press", 52, 2.0, 850, 23),
]

def generate():
    rng = np.random.default_rng(SEED)
    history, latest = [], []
    dates = pd.date_range("2026-01-01", periods=DAYS + 1, freq="D")
    for idx in range(16):
        kind, temp0, vib0, rpm0, amps0 = TYPES[idx // 4]
        machine = f"M{idx+1:02d}"
        susceptibility = rng.uniform(-0.45, 0.45)
        age = int(rng.integers(10, 160))
        wear = rng.uniform(.10, .45)
        for day, date in enumerate(dates):
            hours = round(float(rng.uniform(8, 24)), 1)
            load = rng.uniform(.55, 1.18)
            ambient = 21 + 5*np.sin(day/50) + rng.normal(0, 2)
            stress = rng.normal(0, .35) + (rng.random() < .08)*rng.uniform(.7, 1.4)
            temperature = temp0 + 13*load + 24*wear + 3*stress + .5*(ambient-21) + rng.normal(0, 3.5)
            vibration = max(.1, vib0 + 4.5*wear + .9*stress + rng.normal(0, .6))
            rpm = max(100, rpm0*(.83+.18*load-.09*wear) + rng.normal(0, rpm0*.035))
            current = max(.5, amps0*(.65+.55*load+.28*wear+.1*stress) + rng.normal(0, amps0*.05))
            snapshot = {
                "snapshot_date": date.strftime("%Y-%m-%d"), "machine_id": machine,
                "machine_type": kind, "temperature_c": round(float(temperature), 2),
                "vibration_mm_s": round(float(vibration), 2),
                "rotational_speed_rpm": round(float(rpm), 1),
                "motor_current_a": round(float(current), 2),
                "ambient_temperature_c": round(float(ambient), 2),
                "operating_hours": hours, "hours_since_maintenance": age,
                "load_pct": round(float(100*load), 2),
            }
            if day == DAYS:
                # The latest snapshot has no observed future outcome.
                latest.append(snapshot)
                continue
            # Outcome sampled AFTER the observable snapshot. Latent wear,
            # susceptibility and random disturbances are not model features.
            logit = -4.85 + 4.7*wear + 1.15*(load-.7) + 1.2*stress + susceptibility
            hazard = 1/(1+np.exp(-logit))
            event = int(rng.random() < hazard)
            history.append({**snapshot, "failure_next_24h": event})
            age += hours
            wear = min(1.6, wear + hours/620*load + max(stress, 0)*.014)
            # Simplified simulated repair after failure, or planned servicing.
            if event or age > 860 + 45*(idx % 4):
                age = 0
                wear = rng.uniform(.05, .2)
    hist = pd.DataFrame(history).sort_values(["snapshot_date","machine_id"])
    current = pd.DataFrame(latest).sort_values("machine_id")
    hist.to_csv(ROOT/"sensor_data.csv", index=False)
    current.to_csv(ROOT/"current_snapshot.csv", index=False)
    return hist, current

if __name__ == "__main__":
    hist, current = generate()
    print(f"Generated {len(hist):,} labeled historical snapshots.")
    print(f"Machines: {hist.machine_id.nunique()} | Types: {hist.machine_type.nunique()}")
    print(f"Simulated next-24-hour failures: {hist.failure_next_24h.sum():,} ({hist.failure_next_24h.mean():.1%})")
    print(f"Generated {len(current)} unlabeled latest snapshots.")
    print("Saved sensor_data.csv and current_snapshot.csv.")
