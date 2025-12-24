from prometheus_client import Counter, Histogram

HALLUCINATION_DETECTED_TOTAL = Counter(
    "hallucination_detected_total",
    "Total detected hallucinations",
    ["detection_method"]
)

MITIGATION_TRIGGERED_TOTAL = Counter(
    "mitigation_triggered_total",
    "Total mitigation actions triggered",
    ["action_type"]
)

QUERY_LATENCY_SECONDS = Histogram(
    "query_latency_seconds",
    "End-to-end query latency",
    buckets=[0.1, 0.5, 1.0, 2.5, 5.0, 10.0]
)

FAITHFULNESS_SCORE = Histogram(
    "faithfulness_score",
    "Distribution of faithfulness scores",
    buckets=[0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]
)
