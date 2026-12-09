
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

EXPERIMENT_IDS = [
    "STRICT_S1_INV",
    "STRICT_S3_SQRT",
    "STRICT_S3_INV",
]

REFERENCE_K = 40
DEFAULT_K_VALUES = [8, 10, 16, 24, 32, 40]
EPSILON = 1e-8

MAXIMIZE_COLUMNS = [
    "adjusted_inverse_coverage",
    "high_similarity_coverage",
    "pairwise_diversity",
]

MINIMIZE_COLUMNS = [
    "worldcup_match_count",
]


def load_results(target):
    validation_path = (
        RESULTS_DIR
        / f"selection_elbow_validation_{target}.json"
    )

    with validation_path.open(
        "r", encoding="utf-8"
    ) as file:
        validation = json.load(file)

    if not validation.get("overall_passed", False):
        raise ValueError("이전 Elbow 분석 검증 실패")

    elbow_path = (
        RESULTS_DIR
        / f"selection_elbow_summary_{target}.csv"
    )

    gain_path = (
        RESULTS_DIR
        / f"selection_marginal_gain_{target}.csv"
    )

    elbow = pd.read_csv(elbow_path)
    gains = pd.read_csv(gain_path)

    return elbow, gains


def validate_input(elbow, gains):
    expected_count = len(EXPERIMENT_IDS) * REFERENCE_K

    if len(elbow) != 9:
        raise ValueError("Elbow 실험 수 불일치")

    if len(gains) != expected_count:
        raise ValueError("한계효용 데이터 수 불일치")

    if gains.duplicated(["experiment_id", "k"]).any():
        raise ValueError("중복된 실험 및 선정 개수")

    if set(gains["experiment_id"]) != set(EXPERIMENT_IDS):
        raise ValueError("실험 모델 불일치")

    if gains["review_count"].ne(0).any():
        raise ValueError("STRICT 결과에 REVIEW 유물 포함")

    if gains["excluded_count"].ne(0).any():
        raise ValueError("STRICT 결과에 EXCLUDED 유물 포함")

    for experiment_id in EXPERIMENT_IDS:
        curve = (
            gains[gains["experiment_id"] == experiment_id]
            .sort_values("k")
        )

        if curve["k"].tolist() != list(
            range(1, REFERENCE_K + 1)
        ):
            raise ValueError(f"K 범위 오류: {experiment_id}")

    return True


def collect_candidate_reasons(elbow):
    reasons = {}

    def add_reason(k, reason):
        if pd.isna(k):
            return

        k = int(k)

        if 2 <= k <= REFERENCE_K:
            reasons.setdefault(k, set()).add(reason)

    for k in DEFAULT_K_VALUES:
        add_reason(k, "DEFAULT_COMPARISON")

    for _, row in elbow.iterrows():
        experiment_id = row["experiment_id"]
        limit = int(row["analysis_limit"])

        add_reason(
            row["elbow_k"],
            f"ELBOW_{experiment_id}_RANGE_{limit}",
        )

        add_reason(
            row["k_at_gain_recovery_80"],
            f"GAIN80_{experiment_id}",
        )

        add_reason(
            row["k_at_gain_recovery_90"],
            f"GAIN90_{experiment_id}",
        )

    return {
        k: "|".join(sorted(values))
        for k, values in sorted(reasons.items())
    }


def build_comparison(gains):
    rows = []

    for experiment_id in EXPERIMENT_IDS:
        curve = (
            gains[gains["experiment_id"] == experiment_id]
            .sort_values("k")
        )

        first_coverage = float(
            curve.iloc[0]["adjusted_inverse_coverage"]
        )

        reference = curve[
            curve["k"] == REFERENCE_K
        ].iloc[0]

        reference_coverage = float(
            reference["adjusted_inverse_coverage"]
        )

        for _, row in curve.iterrows():
            k = int(row["k"])

            if k == 1:
                continue

            coverage = float(
                row["adjusted_inverse_coverage"]
            )

            match_count = k - 1

            record = row.to_dict()

            record.update({
                "worldcup_match_count": match_count,
                "coverage_gain_per_match": (
                    (coverage - first_coverage)
                    / match_count
                ),
                "coverage_difference_from_k40": (
                    reference_coverage - coverage
                ),
                "match_reduction_from_k40": (
                    REFERENCE_K - k
                ),
                "balanced_bracket": (
                    k & (k - 1)
                ) == 0,
            })

            rows.append(record)

    result = pd.DataFrame(rows)

    required_metrics = (
        MAXIMIZE_COLUMNS + MINIMIZE_COLUMNS
    )

    values = result[required_metrics].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError("평가 지표에 유효하지 않은 값 존재")

    return result


def dominates(a, b):
    no_worse = np.all(a >= b - EPSILON)
    strictly_better = np.any(a > b + EPSILON)

    return bool(no_worse and strictly_better)


def calculate_pareto(data):
    values = np.column_stack([
        data[MAXIMIZE_COLUMNS].to_numpy(dtype=float),
        -data[MINIMIZE_COLUMNS].to_numpy(dtype=float),
    ])

    dominator_counts = []

    for i in range(len(values)):
        count = 0

        for j in range(len(values)):
            if i == j:
                continue

            if dominates(values[j], values[i]):
                count += 1

        dominator_counts.append(count)

    result = data.copy()

    result["dominator_count"] = dominator_counts

    result["is_pareto_optimal"] = (
        result["dominator_count"] == 0
    )

    return result


def run(target):
    elbow, gains = load_results(target)

    input_passed = validate_input(elbow, gains)

    candidate_reasons = collect_candidate_reasons(
        elbow
    )

    comparison = build_comparison(gains)

    comparison = calculate_pareto(comparison)

    comparison["candidate_reason"] = (
        comparison["k"]
        .map(candidate_reasons)
        .fillna("")
    )

    comparison["is_primary_candidate"] = (
        comparison["candidate_reason"].ne("")
    )

    primary = (
        comparison[comparison["is_primary_candidate"]]
        .copy()
        .sort_values(["k", "experiment_id"])
    )

    pareto = (
        comparison[comparison["is_pareto_optimal"]]
        .copy()
        .sort_values(["k", "experiment_id"])
    )

    print("=" * 65)
    print("유물살롱 대표 유물 선정 개수 종합 평가")
    print("=" * 65)

    print(f"전체 분석 대상: {target:,}건")
    print(f"비교 모델 수: {len(EXPERIMENT_IDS)}")
    print(f"전체 비교 조합: {len(comparison)}")
    print(f"주요 검토 개수: {list(candidate_reasons)}")
    print(f"주요 검토 조합: {len(primary)}")
    print(f"Pareto 최적 조합: {len(pareto)}")

    display_columns = [
        "experiment_id",
        "k",
        "adjusted_inverse_coverage",
        "high_similarity_coverage",
        "pairwise_diversity",
        "worldcup_match_count",
        "gain_recovery_ratio",
        "is_pareto_optimal",
    ]

    print("\n[Elbow 분석 결과]")

    print(
        elbow[[
            "experiment_id",
            "analysis_limit",
            "elbow_k",
            "elbow_score",
            "k_at_gain_recovery_80",
            "k_at_gain_recovery_90",
        ]].to_string(index=False)
    )

    print("\n[주요 선정 개수 비교]")

    print(
        primary[display_columns].to_string(
            index=False
        )
    )

    print("\n[Pareto 최적 조합]")

    print(
        pareto[display_columns].to_string(
            index=False
        )
    )

    print("\n[모델별 Pareto 최적 조합 수]")

    print(
        pareto["experiment_id"]
        .value_counts()
        .to_string()
    )

    validation = {
        "input_passed": input_passed,
        "comparison_count_passed": (
            len(comparison)
            == len(EXPERIMENT_IDS) * (REFERENCE_K - 1)
        ),
        "duplicate_passed": (
            not comparison.duplicated(
                ["experiment_id", "k"]
            ).any()
        ),
        "candidate_count_passed": (
            len(primary)
            == len(candidate_reasons) * len(EXPERIMENT_IDS)
        ),
        "pareto_nonempty_passed": not pareto.empty,
        "match_count_passed": bool(
            (
                comparison["worldcup_match_count"]
                == comparison["k"] - 1
            ).all()
        ),
        "candidate_eligibility_passed": bool(
            comparison["review_count"].eq(0).all()
            and comparison["excluded_count"].eq(0).all()
        ),
    }

    overall_passed = bool(all(validation.values()))

    if not overall_passed:
        raise RuntimeError("종합 평가 검증 실패")

    summary = {
        "target_count": target,
        "reference_k": REFERENCE_K,
        "experiment_ids": EXPERIMENT_IDS,
        "comparison_count": len(comparison),
        "candidate_k_values": list(candidate_reasons),
        "primary_candidate_count": len(primary),
        "pareto_count": len(pareto),
        "pareto_maximize_columns": MAXIMIZE_COLUMNS,
        "pareto_minimize_columns": MINIMIZE_COLUMNS,
        "candidate_reasons": candidate_reasons,
        "validation": validation,
        "overall_passed": overall_passed,
    }

    comparison_path = (
        RESULTS_DIR
        / f"worldcup_selection_comparison_{target}.csv"
    )

    primary_path = (
        RESULTS_DIR
        / f"worldcup_selection_primary_{target}.csv"
    )

    pareto_path = (
        RESULTS_DIR
        / f"worldcup_selection_pareto_{target}.csv"
    )

    summary_path = (
        RESULTS_DIR
        / f"worldcup_selection_comparison_summary_{target}.json"
    )

    comparison.to_csv(
        comparison_path, index=False, encoding="utf-8"
    )

    primary.to_csv(
        primary_path, index=False, encoding="utf-8"
    )

    pareto.to_csv(
        pareto_path, index=False, encoding="utf-8"
    )

    with summary_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[파일 저장]")

    for path in [
        comparison_path,
        primary_path,
        pareto_path,
        summary_path,
    ]:
        print(path.name)

    print("\n최종 종합 평가 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target", type=int, default=1000
    )

    args = parser.parse_args()

    run(args.target)
