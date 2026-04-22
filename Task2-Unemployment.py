
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


COVID_START = pd.Timestamp("2020-04-01")


def normalize_columns(columns: list[str]) -> list[str]:
    normalized = []
    seen: dict[str, int] = {}

    for col in columns:
        c = col.strip().replace("%", "pct").replace("(", "").replace(")", "")
        c = c.replace(" ", "_").replace("-", "_").replace("&", "and").replace(".", "_")
        c = c.replace("__", "_").lower()
        c = c.strip("_")

        if c not in seen:
            seen[c] = 0
            normalized.append(c)
        else:
            seen[c] += 1
            normalized.append(f"{c}_{seen[c]}")

    return normalized


def read_dataset_one(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df = df.dropna(how="all")
    df.columns = normalize_columns(list(df.columns))

    required = [
        "region",
        "date",
        "estimated_unemployment_rate_pct",
        "estimated_employed",
        "estimated_labour_participation_rate_pct",
        "area",
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {path}")

    df = df[required].copy()
    df = df.rename(
        columns={
            "region": "state",
            "estimated_unemployment_rate_pct": "unemployment_rate",
            "estimated_employed": "employed",
            "estimated_labour_participation_rate_pct": "labour_participation_rate",
        }
    )

    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df["state"] = df["state"].astype(str).str.strip()
    df["area"] = df["area"].astype(str).str.strip().str.title()

    numeric_cols = ["unemployment_rate", "employed", "labour_participation_rate"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "state", "unemployment_rate"])
    df["source"] = "dataset_1"
    df["zone"] = np.nan
    return df


def read_dataset_two(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df = df.dropna(how="all")
    df.columns = normalize_columns(list(df.columns))

    state_col = "region"
    zone_candidates = [c for c in df.columns if c.startswith("region_")]
    if not zone_candidates:
        raise ValueError(f"Could not detect zone column in {path}. Found columns: {list(df.columns)}")
    zone_col = zone_candidates[0]

    required = [
        state_col,
        "date",
        "estimated_unemployment_rate_pct",
        "estimated_employed",
        "estimated_labour_participation_rate_pct",
        zone_col,
    ]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {path}")

    df = df[required].copy()
    df = df.rename(
        columns={
            state_col: "state",
            zone_col: "zone",
            "estimated_unemployment_rate_pct": "unemployment_rate",
            "estimated_employed": "employed",
            "estimated_labour_participation_rate_pct": "labour_participation_rate",
        }
    )

    df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), dayfirst=True, errors="coerce")
    df["state"] = df["state"].astype(str).str.strip()
    df["zone"] = df["zone"].astype(str).str.strip().str.title()

    numeric_cols = ["unemployment_rate", "employed", "labour_participation_rate"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["date", "state", "unemployment_rate"])
    df["source"] = "dataset_2"
    df["area"] = np.nan
    return df


def combine_datasets(dataset_one: pd.DataFrame, dataset_two: pd.DataFrame) -> pd.DataFrame:
    combined = pd.concat([dataset_one, dataset_two], ignore_index=True)
    combined["month"] = combined["date"].dt.to_period("M").dt.to_timestamp()
    combined["month_name"] = combined["date"].dt.month_name().str.slice(0, 3)
    combined["period"] = np.where(combined["date"] >= COVID_START, "Covid period", "Pre-Covid")
    return combined


def compute_summary_metrics(df: pd.DataFrame) -> dict[str, pd.DataFrame | float]:
    monthly_trend = (
        df.groupby("month", as_index=False)["unemployment_rate"]
        .mean()
        .sort_values("month")
    )

    period_stats = (
        df.groupby("period")["unemployment_rate"]
        .agg(["count", "mean", "median", "max", "min"])
        .round(2)
        .reset_index()
    )

    area_df = df.dropna(subset=["area"]).copy()
    area_period_stats = (
        area_df.groupby(["area", "period"])["unemployment_rate"]
        .mean()
        .reset_index()
        .pivot(index="area", columns="period", values="unemployment_rate")
        .round(2)
    )

    state_baseline = (
        df[df["period"] == "Pre-Covid"]
        .groupby("state")["unemployment_rate"]
        .mean()
        .rename("pre_covid_mean")
    )
    state_peak = (
        df[df["period"] == "Covid period"]
        .groupby("state")["unemployment_rate"]
        .max()
        .rename("covid_peak")
    )

    shock_table = (
        pd.concat([state_baseline, state_peak], axis=1)
        .dropna()
        .assign(spike=lambda x: x["covid_peak"] - x["pre_covid_mean"])
        .sort_values("spike", ascending=False)
        .round(2)
    )

    seasonality = (
        df.groupby("month_name")["unemployment_rate"]
        .mean()
        .reindex(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        .dropna()
        .round(2)
        .reset_index(name="avg_unemployment_rate")
    )

    pre_mean = float(df[df["period"] == "Pre-Covid"]["unemployment_rate"].mean())
    covid_mean = float(df[df["period"] == "Covid period"]["unemployment_rate"].mean())
    absolute_change = covid_mean - pre_mean
    pct_change = (absolute_change / pre_mean) * 100 if pre_mean != 0 else np.nan

    return {
        "monthly_trend": monthly_trend,
        "period_stats": period_stats,
        "area_period_stats": area_period_stats,
        "shock_table": shock_table,
        "seasonality": seasonality,
        "pre_mean": pre_mean,
        "covid_mean": covid_mean,
        "absolute_change": absolute_change,
        "pct_change": pct_change,
    }


def plot_outputs(df: pd.DataFrame, metrics: dict[str, pd.DataFrame | float], output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    monthly_trend = metrics["monthly_trend"]
    area_df = df.dropna(subset=["area"]).copy()

    plt.figure(figsize=(12, 6))
    plt.plot(monthly_trend["month"], monthly_trend["unemployment_rate"], marker="o", linewidth=2)
    plt.axvline(COVID_START, color="red", linestyle="--", label="Covid shock (Apr 2020)")
    plt.title("India Unemployment Trend (Monthly Average)")
    plt.xlabel("Month")
    plt.ylabel("Unemployment Rate (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_unemployment_trend.png", dpi=200)
    plt.close()

    if not area_df.empty:
        area_monthly = (
            area_df.groupby(["month", "area"], as_index=False)["unemployment_rate"]
            .mean()
            .sort_values("month")
        )
        plt.figure(figsize=(12, 6))
        sns.lineplot(data=area_monthly, x="month", y="unemployment_rate", hue="area", marker="o")
        plt.axvline(COVID_START, color="red", linestyle="--")
        plt.title("Urban vs Rural Unemployment Trend")
        plt.xlabel("Month")
        plt.ylabel("Unemployment Rate (%)")
        plt.tight_layout()
        plt.savefig(output_dir / "urban_vs_rural_trend.png", dpi=200)
        plt.close()

    top_states = metrics["shock_table"].head(10).index.tolist()
    heatmap_df = (
        df[df["state"].isin(top_states)]
        .pivot_table(index="state", columns="month", values="unemployment_rate", aggfunc="mean")
        .sort_index()
    )
    if not heatmap_df.empty:
        plt.figure(figsize=(14, 6))
        sns.heatmap(heatmap_df, cmap="YlOrRd", linewidths=0.2)
        plt.title("Top Shocked States: Unemployment Heatmap")
        plt.xlabel("Month")
        plt.ylabel("State")
        plt.tight_layout()
        plt.savefig(output_dir / "state_unemployment_heatmap.png", dpi=200)
        plt.close()


def save_tables(metrics: dict[str, pd.DataFrame | float], output_dir: Path) -> None:
    metrics["monthly_trend"].to_csv(output_dir / "monthly_trend.csv", index=False)
    metrics["period_stats"].to_csv(output_dir / "period_stats.csv", index=False)
    metrics["seasonality"].to_csv(output_dir / "seasonality.csv", index=False)
    metrics["shock_table"].reset_index().to_csv(output_dir / "state_covid_shock_table.csv", index=False)

    area_stats = metrics["area_period_stats"]
    if isinstance(area_stats, pd.DataFrame) and not area_stats.empty:
        area_stats.reset_index().to_csv(output_dir / "area_period_stats.csv", index=False)


def print_terminal_report(metrics: dict[str, pd.DataFrame | float], output_dir: Path, rows: int) -> None:
    pre_mean = metrics["pre_mean"]
    covid_mean = metrics["covid_mean"]
    absolute_change = metrics["absolute_change"]
    pct_change = metrics["pct_change"]

    print("=" * 78)
    print("TASK 2 - UNEMPLOYMENT ANALYSIS WITH PYTHON")
    print("=" * 78)
    print(f"Rows analyzed after cleaning: {rows}")
    print(f"Pre-Covid mean unemployment rate: {pre_mean:.2f}%")
    print(f"Covid-period mean unemployment rate: {covid_mean:.2f}%")
    print(f"Absolute change: {absolute_change:.2f} percentage points")
    print(f"Relative change: {pct_change:.2f}%")
    print("-" * 78)

    period_stats = metrics["period_stats"]
    print("Period Summary:")
    print(period_stats.to_string(index=False))
    print("-" * 78)

    area_stats = metrics["area_period_stats"]
    if isinstance(area_stats, pd.DataFrame) and not area_stats.empty:
        print("Urban/Rural Comparison (mean unemployment rate):")
        print(area_stats.to_string())
        print("-" * 78)

    print("Top 10 states by Covid shock (Covid peak - Pre-Covid mean):")
    print(metrics["shock_table"].head(10).to_string())
    print("-" * 78)

    print("Seasonality (average by month across all available records):")
    print(metrics["seasonality"].to_string(index=False))
    print("-" * 78)

    print("Policy-Oriented Insights:")
    print("1. Unemployment rose sharply during early Covid months, indicating a systemic labor-market shock.")
    print("2. States with the largest spikes should be prioritized for emergency wage support and MSME credit relief.")
    print("3. Urban and rural patterns diverge; area-specific interventions are more effective than one-size-fits-all policy.")
    print("4. Seasonal variation exists, so policy targets should use month-adjusted baselines instead of raw month-to-month comparisons.")
    print("5. Strengthening social protection and active labor market programs can reduce future shock vulnerability.")
    print("-" * 78)
    print(f"Saved tables and visualizations to: {output_dir}")
    print("Generated files:")
    for item in sorted(output_dir.glob("*")):
        print(f"- {item.name}")
    print("=" * 78)


def resolve_default_paths() -> tuple[Path, Path]:
    default_one = Path(r"c:\Users\homka\Downloads\archive (4)\Unemployment in India.csv")
    default_two = Path(r"c:\Users\homka\Downloads\archive (4)\Unemployment_Rate_upto_11_2020.csv")
    return default_one, default_two


def main() -> None:
    default_one, default_two = resolve_default_paths()

    parser = argparse.ArgumentParser(description="Task 2: Unemployment Analysis with Python")
    parser.add_argument("--dataset1", type=str, default=str(default_one), help="Path to Unemployment in India.csv")
    parser.add_argument(
        "--dataset2",
        type=str,
        default=str(default_two),
        help="Path to Unemployment_Rate_upto_11_2020.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="task2_outputs",
        help="Directory to store charts and summary tables",
    )
    args = parser.parse_args()

    path1 = Path(args.dataset1)
    path2 = Path(args.dataset2)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not path1.exists():
        raise FileNotFoundError(f"Dataset 1 not found: {path1}")
    if not path2.exists():
        raise FileNotFoundError(f"Dataset 2 not found: {path2}")

    df1 = read_dataset_one(path1)
    df2 = read_dataset_two(path2)

    df = combine_datasets(df1, df2)
    metrics = compute_summary_metrics(df)

    save_tables(metrics, output_dir)
    plot_outputs(df, metrics, output_dir)
    print_terminal_report(metrics, output_dir, rows=len(df))


if __name__ == "__main__":
    main()
