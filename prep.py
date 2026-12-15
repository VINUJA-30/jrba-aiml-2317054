\
# AI-assisted (ChatGPT), checked by me.
import sys
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLUMNS = ["customer_id", "area", "area_type", "plan", "monthly_fee", "tenure_months",
           "avg_speed_mbps", "outages_last_3m", "support_calls_last_3m",
           "late_payments_last_6m", "payment_mode", "final_bill_raised", "churned"]


def load_raw(path):
    """Load all source values as strings, preserving empty cells as empty strings."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_customers(raw):
    """Return a cleaned copy; the supplied DataFrame is never modified."""
    df = raw.copy(deep=True)
    # R1: trim whitespace from every text value.
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip()
    # R2: standardize plan and area type.
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()
    # R3: remove currency marker and thousands separators before numeric conversion.
    fee = df["monthly_fee"].str.replace("Rs", "", regex=False).str.replace(",", "", regex=False).str.strip()
    df["monthly_fee"] = pd.to_numeric(fee, errors="coerce")
    # R4: keep only known outcomes and map them to binary labels.
    churn = df["churned"].str.lower()
    df = df.loc[churn.isin(["yes", "no"])].copy()
    df["churned"] = churn.loc[df.index].map({"yes": 1, "no": 0}).astype(int)
    # R5: keep the first record for each customer ID.
    df = df.drop_duplicates(subset="customer_id", keep="first")
    # R6: tenure must be an integer of at least one month.
    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    valid_tenure = tenure.notna() & (tenure >= 1) & (tenure % 1 == 0)
    df = df.loc[valid_tenure].copy()
    df["tenure_months"] = tenure.loc[df.index].astype(int)
    # R7: invalid/missing speed values remain NaN for the model imputer.
    df["avg_speed_mbps"] = pd.to_numeric(df["avg_speed_mbps"], errors="coerce")
    # R8: these operational count columns are integer-valued.
    for col in ["outages_last_3m", "support_calls_last_3m", "late_payments_last_6m"]:
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    df["monthly_fee"] = df["monthly_fee"].astype("Int64")
    return df[COLUMNS].reset_index(drop=True)


def churn_rate_by(df, column):
    """Return percentage churn by group, sorted by group label."""
    return (df.groupby(column, dropna=False)["churned"].mean().mul(100).round(1).sort_index())


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    source = Path(args[0]) if args else Path("data/customers.csv")
    raw = load_raw(source)
    clean = clean_customers(raw)
    out = Path("out")
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / "customers_clean.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title in [(axes[0], "payment_mode", "Churn by payment mode"),
                           (axes[1], "support_calls_last_3m", "Churn by support calls")]:
        rates = churn_rate_by(clean, col)
        ax.bar([str(x) for x in rates.index], rates.values)
        ax.set_title(title); ax.set_ylabel("Churn (%)"); ax.set_xlabel(col)
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(out / "eda.png", dpi=150); plt.close(fig)

    # Extra report chart: churn percentage by subscription plan.
    plan_rates = churn_rate_by(clean, "plan")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(plan_rates.index.astype(str), plan_rates.values)
    ax.set(title="Churn by plan", xlabel="Plan", ylabel="Churn (%)")
    fig.tight_layout(); fig.savefig(out / "churn_by_plan.png", dpi=150); plt.close(fig)

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
