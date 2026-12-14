"""Aggregate daily regional weather into monthly degree days for the energy panel."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import PROC, fetch_weather, monthly_degree_days


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    monthly = monthly_degree_days(fetch_weather())
    target = PROC / "weather_monthly_sido.csv"
    monthly.to_csv(target, index=False)
    print(f"Wrote {len(monthly)} region-months to {target}")


if __name__ == "__main__":
    main()
