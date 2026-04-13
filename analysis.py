import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent / "transactional-sample.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["transaction_date"])
    if df["has_cbk"].dtype == object:
        df["has_cbk"] = df["has_cbk"].astype(str).str.upper() == "TRUE"
    return df


def summarize(df: pd.DataFrame) -> None:
    print("DATASET SUMMARY")
    print("================")
    print("rows:", len(df))
    print("unique merchants:", df["merchant_id"].nunique())
    print("unique users:", df["user_id"].nunique())
    print("unique cards:", df["card_number"].nunique())
    print("missing device_id:", df["device_id"].isna().sum())
    print("overall chargeback rate:", df["has_cbk"].mean())
    print(df["transaction_amount"].describe())
    print()


def analyze_chargebacks(df: pd.DataFrame) -> pd.DataFrame:
    merchants = (
        df.groupby("merchant_id")
        .agg(tx_count=("transaction_id", "count"), cbk_count=("has_cbk", "sum"))
        .query("tx_count >= 5")
    )
    merchants["cbk_rate"] = merchants["cbk_count"] / merchants["tx_count"]
    merchants = merchants.sort_values(["cbk_rate", "tx_count"], ascending=[False, False])
    return merchants



def analyze_cards(df: pd.DataFrame) -> pd.DataFrame:
    cards = (
        df.groupby("card_number")
        .agg(tx_count=("transaction_id", "count"), cbk_count=("has_cbk", "sum"))
        .sort_values(["cbk_count", "tx_count"], ascending=[False, False])
    )
    print("TOP CARDS WITH CHARGEBACKS")
    print(cards.head(20))
    print()
    return cards


def detect_rapid_reuse(df: pd.DataFrame) -> pd.DataFrame:
    suspicious = []
    for card, group in df.sort_values("transaction_date").groupby("card_number"):
        times = group["transaction_date"].sort_values().reset_index(drop=True)
        for i in range(len(times) - 2):
            if times[i + 2] - times[i] <= pd.Timedelta(minutes=5):
                suspicious.append(
                    {
                        "card_number": card,
                        "tx_count": len(group),
                        "cbk_count": int(group["has_cbk"].sum()),
                    }
                )
                break
    suspicious_df = pd.DataFrame(suspicious).sort_values(["cbk_count", "tx_count"], ascending=False)
    print("CARDS WITH AT LEAST 3 TRANSACTIONS WITHIN 5 MINUTES")
    print(suspicious_df.head(20))
    print()
    return suspicious_df


def amount_band_analysis(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 50, 100, 200, 500, 1000, 2000, 5000, np.inf]
    labels = ["0-50", "50-100", "100-200", "200-500", "500-1k", "1k-2k", "2k-5k", "5k+"]
    df = df.copy()
    df["amount_band"] = pd.cut(df["transaction_amount"], bins=bins, labels=labels, right=False)
    summary = (
        df.groupby("amount_band")
        .agg(transactions=("transaction_id", "count"), chargebacks=("has_cbk", "sum"))
        .assign(chargeback_rate=lambda x: x["chargebacks"] / x["transactions"] * 100)
    )
    print("AMOUNT BAND CHARGEBACKS")
    print(summary)
    print()
    return summary


def spreading_analysis(df: pd.DataFrame) -> pd.DataFrame:
    high_500 = df[df["transaction_amount"] >= 500]
    high_2000 = df[df["transaction_amount"] >= 2000]

    users_with_many_cards = (
        df.groupby("user_id")["card_number"].nunique().ge(5)
    )
    high_risk_users = df[df["user_id"].isin(users_with_many_cards[users_with_many_cards].index)]

    devices_with_many_cards = (
        df.dropna(subset=["device_id"]).groupby("device_id")["card_number"].nunique().ge(5)
    )
    high_risk_devices = df[df["device_id"].isin(devices_with_many_cards[devices_with_many_cards].index)]

    rows = [
        (
            "Amount >= 500",
            len(high_500),
            int(high_500["has_cbk"].sum()),
            high_500["has_cbk"].mean() * 100,
        ),
        (
            "Amount >= 2000",
            len(high_2000),
            int(high_2000["has_cbk"].sum()),
            high_2000["has_cbk"].mean() * 100,
        ),
        (
            "User has >= 5 cards",
            len(high_risk_users),
            int(high_risk_users["has_cbk"].sum()),
            high_risk_users["has_cbk"].mean() * 100,
        ),
        (
            "Device has >= 5 cards",
            len(high_risk_devices),
            int(high_risk_devices["has_cbk"].sum()),
            high_risk_devices["has_cbk"].mean() * 100,
        ),
    ]
    summary = pd.DataFrame(
        rows,
        columns=["pattern", "transactions", "chargebacks", "chargeback_rate"],
    )
    print("SPREADING AND HIGH-RISK PATTERNS")
    print(summary)
    print()
    return summary


def suspicious_clusters(df: pd.DataFrame):
    user_stats = df.groupby("user_id").agg(
        tx_count=("transaction_id", "count"),
        cbk_count=("has_cbk", "sum"),
        cards=("card_number", "nunique"),
        devices=("device_id", "nunique"),
        merchants=("merchant_id", "nunique"),
        total_amt=("transaction_amount", "sum"),
    )
    user_stats["fraud_rate"] = user_stats["cbk_count"] / user_stats["tx_count"] * 100
    top_users = user_stats.sort_values(["cbk_count", "fraud_rate", "tx_count"], ascending=[False, False, False]).head(10)

    device_stats = (
        df.dropna(subset=["device_id"]) 
        .groupby("device_id")
        .agg(
            tx_count=("transaction_id", "count"),
            users=("user_id", "nunique"),
            cards=("card_number", "nunique"),
            frauds=("has_cbk", "sum"),
            total_amt=("transaction_amount", "sum"),
        )
    )
    device_stats["fraud_rate"] = device_stats["frauds"] / device_stats["tx_count"] * 100
    top_devices = device_stats.sort_values(["tx_count", "cards", "fraud_rate"], ascending=[False, False, False]).head(10)

    merchant_stats = (
        df.groupby("merchant_id")
        .agg(tx_count=("transaction_id", "count"), cbk_count=("has_cbk", "sum"))
        .assign(cbk_rate=lambda x: x["cbk_count"] / x["tx_count"] * 100)
        .query("tx_count >= 5")
        .sort_values(["cbk_count", "cbk_rate"], ascending=[False, False])
    )
    top_merchants = merchant_stats.head(10)

    print("TOP SUSPICIOUS USERS")
    print(top_users[["tx_count", "cbk_count", "fraud_rate", "cards", "devices", "merchants", "total_amt"]])
    print()
    print("TOP SUSPICIOUS DEVICES")
    print(top_devices[["tx_count", "users", "cards", "frauds", "fraud_rate", "total_amt"]])
    print()
    print("TOP SUSPICIOUS MERCHANTS")
    print(top_merchants)
    print()
    return top_users, top_devices, top_merchants


def velocity_analysis(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for user_id, group in df.sort_values(["user_id", "transaction_date"]).groupby("user_id"):
        group = group.sort_values("transaction_date").reset_index(drop=True)
        amount_1h = np.zeros(len(group), dtype=float)
        amount_24h = np.zeros(len(group), dtype=float)
        count_5m = np.zeros(len(group), dtype=int)

        sum_1h = 0.0
        sum_24h = 0.0
        start_1h = 0
        start_24h = 0
        start_5m = 0

        for i, timestamp in enumerate(group["transaction_date"]):
            sum_1h += group.at[i, "transaction_amount"]
            sum_24h += group.at[i, "transaction_amount"]

            while start_1h < i and timestamp - group.at[start_1h, "transaction_date"] > pd.Timedelta(hours=1):
                sum_1h -= group.at[start_1h, "transaction_amount"]
                start_1h += 1
            while start_24h < i and timestamp - group.at[start_24h, "transaction_date"] > pd.Timedelta(hours=24):
                sum_24h -= group.at[start_24h, "transaction_amount"]
                start_24h += 1
            while start_5m < i and timestamp - group.at[start_5m, "transaction_date"] > pd.Timedelta(minutes=5):
                start_5m += 1

            amount_1h[i] = sum_1h
            amount_24h[i] = sum_24h
            count_5m[i] = i - start_5m + 1

        group["amount_1h"] = amount_1h
        group["amount_24h"] = amount_24h
        group["count_5m"] = count_5m
        frames.append(group)

    df_vel = pd.concat(frames, ignore_index=True)
    one_hour = df_vel[df_vel["amount_1h"] >= 3000]
    twenty_four = df_vel[df_vel["amount_24h"] >= 5000]
    burst_5m = df_vel[df_vel["count_5m"] >= 3]

    results = [
        (
            "User amount >= 3000 in 1 hour",
            len(one_hour),
            int(one_hour["has_cbk"].sum()),
            one_hour["has_cbk"].mean() * 100 if len(one_hour) else 0,
        ),
        (
            "User amount >= 5000 in 24 hours",
            len(twenty_four),
            int(twenty_four["has_cbk"].sum()),
            twenty_four["has_cbk"].mean() * 100 if len(twenty_four) else 0,
        ),
        (
            "User has 3+ attempts in 5 minutes",
            len(burst_5m),
            int(burst_5m["has_cbk"].sum()),
            burst_5m["has_cbk"].mean() * 100 if len(burst_5m) else 0,
        ),
    ]
    summary = pd.DataFrame(results, columns=["pattern", "transactions", "chargebacks", "chargeback_rate"])
    print("VELOCITY RISK PATTERNS")
    print(summary)
    print()
    plot_velocity_risk_patterns(summary)
    return df_vel


def plot_spreading_patterns(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary["pattern"], summary["chargeback_rate"], color="#d62728")
    ax.set_title("Spreading and High-Risk Pattern Chargeback Rates")
    ax.set_xlabel("Pattern")
    ax.set_ylabel("Chargeback Rate (%)")
    ax.set_ylim(0, 100)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "spreading_high_risk_patterns.png")
    plt.close(fig)


def plot_velocity_risk_patterns(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary["pattern"], summary["chargeback_rate"], color="#9467bd")
    ax.set_title("Velocity Risk Pattern Chargeback Rates")
    ax.set_xlabel("Pattern")
    ax.set_ylabel("Chargeback Rate (%)")
    ax.set_ylim(0, 100)
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "velocity_risk_patterns.png")
    plt.close(fig)


def plot_amount_band_summary(summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary.index.astype(str), summary["chargeback_rate"], color="#17becf")
    ax.set_title("Amount Band Chargeback Rates")
    ax.set_xlabel("Amount Band")
    ax.set_ylabel("Chargeback Rate (%)")
    ax.set_ylim(0, 100)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "amount_band_chargeback_rates.png")
    plt.close(fig)


def plot_transaction_amount(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df["transaction_amount"], bins=40, color="#1f77b4", alpha=0.8)
    ax.set_title("Transaction Amount Distribution")
    ax.set_xlabel("Amount")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "transaction_amount_distribution.png")
    plt.close(fig)


def plot_chargeback_rate_by_amount(df: pd.DataFrame) -> None:
    bins = [0, 200, 500, 1000, 2000, 5000]
    df["amount_bin"] = pd.cut(df["transaction_amount"], bins=bins)
    summary = df.groupby("amount_bin")["has_cbk"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary["amount_bin"].astype(str), summary["has_cbk"], color="#ff7f0e")
    ax.set_title("Chargeback Rate by Amount Bucket")
    ax.set_xlabel("Amount Bucket")
    ax.set_ylabel("Chargeback Rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "chargeback_rate_by_amount.png")
    plt.close(fig)


def plot_top_merchant_chargebacks(merchants: pd.DataFrame) -> None:
    top = merchants.head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = top.index.astype(str).tolist()
    ax.bar(range(len(labels)), top["cbk_rate"], color="#2ca02c")
    ax.set_title("Top Merchant Chargeback Rate")
    ax.set_xlabel("Merchant ID")
    ax.set_ylabel("Chargeback Rate")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_merchant_chargeback_rate.png")
    plt.close(fig)


def plot_top_suspicious_users(top_users: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(top_users.index.astype(str), top_users["cbk_count"], color="#1f77b4")
    ax.set_title("Top Suspicious Users by Chargeback Count")
    ax.set_xlabel("User ID")
    ax.set_ylabel("Chargeback Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_suspicious_users.png")
    plt.close(fig)


def plot_top_suspicious_devices(top_devices: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(top_devices.index.astype(str), top_devices["cards"], color="#ff7f0e")
    ax.set_title("Top Suspicious Devices by Distinct Card Count")
    ax.set_xlabel("Device ID")
    ax.set_ylabel("Distinct Card Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_suspicious_devices.png")
    plt.close(fig)


def plot_top_suspicious_merchants(top_merchants: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(top_merchants.index.astype(str), top_merchants["cbk_count"], color="#2ca02c")
    ax.set_title("Top Suspicious Merchants by Chargeback Count")
    ax.set_xlabel("Merchant ID")
    ax.set_ylabel("Chargeback Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "top_suspicious_merchants.png")
    plt.close(fig)


def export_summary_csv(path: Path, sections: list[tuple[str, pd.DataFrame]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as output_file:
        for index, (name, table) in enumerate(sections):
            output_file.write(f"SECTION,{name}\n")
            table.to_csv(output_file, index=True)
            if index < len(sections) - 1:
                output_file.write("\n")


def main() -> None:
    df = load_data()
    summarize(df)
    merchants = analyze_chargebacks(df)
    analyze_cards(df)
    detect_rapid_reuse(df)
    amount_band_summary = amount_band_analysis(df)
    spreading_summary = spreading_analysis(df)
    top_users, top_devices, top_merchants = suspicious_clusters(df)
    df_vel = velocity_analysis(df)

    summary_path = OUTPUT_DIR / "analysis_summary.csv"
    export_summary_csv(
        summary_path,
        [
            ("amount_band_chargebacks", amount_band_summary),
            ("spreading_high_risk_patterns", spreading_summary),
            ("top_suspicious_users", top_users),
            ("top_suspicious_devices", top_devices),
            ("top_suspicious_merchants", top_merchants),
            ("top_chargeback_merchants", merchants),
        ],
    )

    plot_amount_band_summary(amount_band_summary)
    plot_spreading_patterns(spreading_summary)
    plot_top_suspicious_users(top_users)
    plot_top_suspicious_devices(top_devices)
    plot_top_suspicious_merchants(top_merchants)
    plot_transaction_amount(df)
    plot_chargeback_rate_by_amount(df)
    plot_top_merchant_chargebacks(merchants)
    print("Charts saved to", OUTPUT_DIR)
    print("Summary CSV written to", summary_path)


if __name__ == "__main__":
    main()
