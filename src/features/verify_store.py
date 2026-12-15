import statistics
import time
from pathlib import Path

import boto3
import pandas as pd


def benchmark_get_record(
    fs_client, fg_name: str, record_id: str, runs: int = 10
) -> tuple[dict, float, float]:
    # 1 warm-up call to establish TCP/TLS connection
    resp = fs_client.get_record(FeatureGroupName=fg_name, RecordIdentifierValueAsString=record_id)
    record = {f["FeatureName"]: f["ValueAsString"] for f in resp.get("Record", [])}

    latencies_ms = []
    for _ in range(runs):
        start = time.perf_counter()
        fs_client.get_record(FeatureGroupName=fg_name, RecordIdentifierValueAsString=record_id)
        latencies_ms.append((time.perf_counter() - start) * 1000)

    latencies_ms.sort()
    p50 = statistics.median(latencies_ms)
    p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
    return record, round(p50, 2), round(p95, 2)


def main():
    root_dir = Path(__file__).parents[2]
    df = pd.read_csv(root_dir / "data" / "processed" / "clean_delivery_data.csv")
    fs_client = boto3.client("sagemaker-featurestore-runtime")

    fg_name = "restaurant_feature_group"
    print("Benchmarking restaurant feature group...")
    record_id = str(df["restaurant_id"].iloc[0])
    record, p50, p95 = benchmark_get_record(fs_client, fg_name, record_id)
    print(f"Record: {record}")
    print(f"P50 latency: {p50} ms")
    print(f"P95 latency: {p95} ms")

    fg_name = "driver_feature_group"
    print("Benchmarking driver feature group...")
    record_id = str(df["Delivery_person_ID"].iloc[0])
    record, p50, p95 = benchmark_get_record(fs_client, fg_name, record_id)
    print(f"Record: {record}")
    print(f"P50 latency: {p50} ms")
    print(f"P95 latency: {p95} ms")


if __name__ == "__main__":
    main()
