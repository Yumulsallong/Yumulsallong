
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"

METRIC = "adjusted_inverse_coverage"

EXPERIMENT_IDS = [
    "STRICT_S1_INV",
    "STRICT_S3_SQRT",
    "STRICT_S3_INV",
]

ANALYSIS_LIMITS = [24, 32, 40]
REFERENCE_K = 40
EPSILON = 1e-8


def load_curves(target):
    path = RESULTS_DIR / f"worldcup_selection_curves_{target}.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    data = pd.read_csv(path)

    required_columns = {
        "experiment_id",
        "k",
        "raw_inverse_coverage",
        "adjusted_inverse_coverage",
        "high_similarity_coverage",
        "pairwise_diversity",
        "review_count",
        "excluded_count",
        "random_mean",
        "random_improvement",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(f"필수 컬럼 누락: {missing}")

    return data


def validate_curve(curve):
    if curve.empty:
        raise ValueError("실험 데이터가 존재하지 않습니다.")

    expected_k = list(range(1, REFERENCE_K + 1))
    actual_k = curve["k"].tolist()

    if actual_k != expected_k:
        raise ValueError("K 범위 누락 또는 중복")

    coverage = curve[METRIC].to_numpy(dtype=float)

    if not np.isfinite(coverage).all():
        raise ValueError("유효하지 않은 커버리지 값")

    if (coverage < -EPSILON).any():
        raise ValueError("커버리지 범위 오류")

    if (coverage > 1 + EPSILON).any():
        raise ValueError("커버리지 범위 오류")

    if (np.diff(coverage) < -EPSILON).any():
        raise ValueError("커버리지 단조 증가 검증 실패")

    if curve["review_count"].ne(0).any():
        raise ValueError("STRICT에 REVIEW 유물 포함")

    if curve["excluded_count"].ne(0).any():
        raise ValueError("STRICT에 EXCLUDED 유물 포함")

    if coverage[-1] - coverage[0] <= EPSILON:
        raise ValueError("커버리지 증가량이 너무 작습니다.")

    return True


def analyze_elbow(curve, max_k):
    subset = curve[curve["k"] <= max_k].copy()

    k_values = subset["k"].to_numpy(dtype=float)
    coverage = subset[METRIC].to_numpy(dtype=float)

    x = (k_values - k_values[0]) / (
        k_values[-1] - k_values[0]
    )

    span = coverage[-1] - coverage[0]

    if span <= EPSILON:
        raise ValueError("정규화 가능한 커버리지 증가량 부족")

    y = (coverage - coverage[0]) / span

    distances = y - x

    subset["normalized_k"] = x
    subset["normalized_coverage"] = y
    subset["elbow_score"] = distances

    best_index = int(np.argmax(distances))
    elbow_score = float(distances[best_index])

    if elbow_score <= EPSILON:
        elbow_k = None
        elbow_row = None
    else:
        elbow_k = int(k_values[best_index])
        elbow_row = subset.iloc[best_index]

    subset["is_elbow"] = subset["k"].eq(elbow_k)
    subset["analysis_limit"] = max_k

    return elbow_k, elbow_score, elbow_row, subset


def analyze_incremental_gain(curve):
    result = curve.copy()

    first_coverage = float(result.iloc[0][METRIC])
    last_coverage = float(result.iloc[-1][METRIC])
    total_gain = last_coverage - first_coverage

    result["common_marginal_gain"] = (
        result[METRIC].diff()
    )

    result["gain_recovery_ratio"] = (
        (result[METRIC] - first_coverage) / total_gain
    )

    result["next_marginal_gain"] = (
        result[METRIC].shift(-1) - result[METRIC]
    )

    result["worldcup_match_count"] = result["k"] - 1

    return result


def first_k_at_ratio(curve, ratio):
    matched = curve[
        curve["gain_recovery_ratio"] >= ratio - EPSILON
    ]

    if matched.empty:
        return None

    return int(matched.iloc[0]["k"])


def run(target):
    data = load_curves(target)

    elbow_results = []
    elbow_points = []
    gain_results = []

    validation = {}

    print("=" * 65)
    print("유물살롱 대표 유물 선정 개수 Elbow 분석")
    print("=" * 65)
    print(f"분석 대상: {target:,}건")
    print(f"공통 평가 지표: {METRIC}")
    print(f"분석 범위: {ANALYSIS_LIMITS}")

    for experiment_id in EXPERIMENT_IDS:
        curve = (
            data[data["experiment_id"] == experiment_id]
            .sort_values("k")
            .reset_index(drop=True)
        )

        validation[experiment_id] = validate_curve(curve)

        gain_curve = analyze_incremental_gain(curve)
        gain_results.append(gain_curve)

        k_80 = first_k_at_ratio(gain_curve, 0.8)
        k_90 = first_k_at_ratio(gain_curve, 0.9)

        print(f"\n[{experiment_id}]")

        for max_k in ANALYSIS_LIMITS:
            elbow_k, score, row, points = analyze_elbow(
                gain_curve, max_k
            )

            elbow_points.append(points)

            record = {
                "experiment_id": experiment_id,
                "analysis_limit": max_k,
                "elbow_k": elbow_k,
                "elbow_score": score,
                "k_at_gain_recovery_80": k_80,
                "k_at_gain_recovery_90": k_90,
            }

            if row is not None:
                record.update({
                    "raw_inverse_coverage": float(
                        row["raw_inverse_coverage"]
                    ),
                    "adjusted_inverse_coverage": float(
                        row[METRIC]
                    ),
                    "high_similarity_coverage": float(
                        row["high_similarity_coverage"]
                    ),
                    "pairwise_diversity": float(
                        row["pairwise_diversity"]
                    ),
                    "common_marginal_gain": float(
                        row["common_marginal_gain"]
                    ),
                    "gain_recovery_ratio": float(
                        row["gain_recovery_ratio"]
                    ),
                    "worldcup_match_count": elbow_k - 1,
                })

            elbow_results.append(record)

            print(
                f"RANGE_{max_k}: K={elbow_k}, "
                f"score={score:.6f}"
            )

        print(f"80% 추가 증가량 확보 K: {k_80}")
        print(f"90% 추가 증가량 확보 K: {k_90}")
        print("입력 검증: PASS")

    elbow_df = pd.DataFrame(elbow_results)

    points_df = pd.concat(
        elbow_points,
        ignore_index=True,
    )

    gains_df = pd.concat(
        gain_results,
        ignore_index=True,
    )

    validation.update({
        "elbow_experiment_count_passed": (
            len(elbow_df) == 9
        ),
        "elbow_points_count_passed": (
            len(points_df) == 3 * sum(ANALYSIS_LIMITS)
        ),
        "gain_curve_count_passed": (
            len(gains_df) == len(EXPERIMENT_IDS) * REFERENCE_K
        ),
    })

    overall_passed = bool(all(validation.values()))

    summary = {
        "target_count": target,
        "coverage_metric": METRIC,
        "experiment_ids": EXPERIMENT_IDS,
        "analysis_limits": ANALYSIS_LIMITS,
        "reference_k": REFERENCE_K,
        "elbow_experiment_count": len(elbow_df),
        "validation": validation,
        "overall_passed": overall_passed,
    }

    print("\n" + "=" * 65)
    print("Elbow 분석 결과")
    print("=" * 65)

    display_columns = [
        "experiment_id",
        "analysis_limit",
        "elbow_k",
        "elbow_score",
        "k_at_gain_recovery_80",
        "k_at_gain_recovery_90",
    ]

    print(
        elbow_df[display_columns].to_string(index=False)
    )

    if not overall_passed:
        raise RuntimeError("Elbow 분석 검증 실패")

    elbow_path = (
        RESULTS_DIR / f"selection_elbow_summary_{target}.csv"
    )

    points_path = (
        RESULTS_DIR / f"selection_elbow_points_{target}.csv"
    )

    gains_path = (
        RESULTS_DIR / f"selection_marginal_gain_{target}.csv"
    )

    validation_path = (
        RESULTS_DIR / f"selection_elbow_validation_{target}.json"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    elbow_df.to_csv(
        elbow_path, index=False, encoding="utf-8"
    )

    points_df.to_csv(
        points_path, index=False, encoding="utf-8"
    )

    gains_df.to_csv(
        gains_path, index=False, encoding="utf-8"
    )

    with validation_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n[파일 저장]")
    print(elbow_path.name)
    print(points_path.name)
    print(gains_path.name)
    print(validation_path.name)

    print("\n[최종 검증]")
    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n최종 Elbow 분석 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1000)
    args = parser.parse_args()

    run(args.target)
