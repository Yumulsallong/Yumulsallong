import json

from collections import Counter, defaultdict

import numpy as np

from analyze_pilot_keywords_v2 import (
    read_json,
    save_csv,
    sha256,
)

from select_pilot_representatives_v2 import (
    BASE_DIR,
    RESULT_DIR,
    K,
    SEED,
    RANDOM_REPEAT,
    TOLERANCE,
    require,
    load_similarity_data,
    prepare_similarity_matrices,
    facility_objective,
    greedy_facility_location,
    generate_random_selections,
    validate_selection,
    evaluate_selection,
    evaluate_random_baseline,
)


# 1. 실험 설정

BASELINE_NAME = "facility_location_baseline_summary_500.json"

SCOPES = [
    "ALL",
    "ELIGIBLE",
]

SIMILARITY_MODES = [
    "RAW",
    "ADJUSTED",
]

WEIGHT_POLICIES = {
    "UNIFORM": 0.0,
    "SQRT_INVERSE": 0.5,
    "INVERSE": 1.0,
}


# 2. 기존 기본 실험 결과 검증

def load_baseline(metadata, rows, candidate_indices):

    baseline_path = RESULT_DIR / BASELINE_NAME

    baseline = read_json(baseline_path)

    require(
        baseline["overall_passed"],
        "기본 대표 유물 선정 실험 검증 실패"
    )

    for key in metadata:

        require(
            baseline[key] == metadata[key],
            f"기본 실험 메타데이터 불일치: {key}"
        )

    require(
        baseline["target_count"] == len(rows),
        "기본 실험 분석 대상 수 불일치"
    )

    require(
        baseline["candidate_count"] == len(candidate_indices),
        "기본 실험 참가 후보 수 불일치"
    )

    require(
        baseline["selected_k"] == K,
        "대표 유물 선정 개수 불일치"
    )

    require(
        baseline["random_seed"] == SEED
        and baseline["random_repeat"] == RANDOM_REPEAT,
        "무작위 실험 설정 불일치"
    )

    for filename, digest in baseline["output_sha256"].items():

        require(
            sha256(RESULT_DIR / filename) == digest,
            f"기본 실험 결과 파일 변경 감지: {filename}"
        )

    experiments = {
        row["experiment_id"]: row
        for row in baseline["experiments"]
    }

    expected_ids = {
        f"{scope}_{mode}"
        for scope in SCOPES
        for mode in SIMILARITY_MODES
    }

    require(
        set(experiments) == expected_ids,
        "기본 실험 구성 불일치"
    )

    print("기본 Facility Location 실험 검증: PASS")

    return (
        baseline,
        experiments,
        sha256(baseline_path),
    )


# 3. 동일 유물명 빈도 기반 가중치

def build_name_weights(
    rows,
    candidate_indices,
    scope,
    policy,
):

    document_count = len(rows)

    if scope == "ALL":

        demand_indices = list(
            range(document_count)
        )

    elif scope == "ELIGIBLE":

        demand_indices = list(candidate_indices)

    else:

        raise ValueError(
            f"지원하지 않는 분석 범위: {scope}"
        )

    exponent = WEIGHT_POLICIES[policy]

    # 해당 분석 대상 범위 안에서만
    # 동일 정규화 유물명의 빈도를 계산한다.

    frequencies = Counter(
        rows[index]["normalized_name"]
        for index in demand_indices
    )

    require(
        all(frequencies),
        "정규화 유물명 누락"
    )

    weights = np.zeros(
        document_count,
        dtype=np.float64,
    )

    # w_i = 1 / f_i^alpha

    for index in demand_indices:

        name = rows[index]["normalized_name"]

        frequency = frequencies[name]

        weights[index] = (
            1.0 / (frequency ** exponent)
        )

    # 전체 가중치 합을 1로 정규화

    weight_sum_before = float(weights.sum())

    require(
        weight_sum_before > 0,
        "가중치 합이 0 이하"
    )

    weights /= weight_sum_before

    # 동일 유물명 집단별 총가중치

    group_weights = defaultdict(float)

    for index in demand_indices:

        name = rows[index]["normalized_name"]

        group_weights[name] += float(
            weights[index]
        )

    # 이론적인 집단 총가중치:
    # f^(1-alpha) / sum(w)

    group_balance_passed = all(
        np.isclose(
            group_weights[name],
            (
                frequency ** (1.0 - exponent)
            ) / weight_sum_before,
            atol=TOLERANCE,
            rtol=0,
        )

        for name, frequency in frequencies.items()
    )

    positive_weights = weights[
        weights > 0
    ]

    validation = {
        "finite_passed": bool(
            np.isfinite(weights).all()
        ),

        "nonnegative_passed": bool(
            np.all(weights >= 0)
        ),

        "weight_sum_passed": bool(
            np.isclose(weights.sum(), 1.0)
        ),

        "demand_count_passed": (
            len(positive_weights)
            == len(demand_indices)
        ),

        "group_balance_passed": bool(
            group_balance_passed
        ),
    }

    if policy == "INVERSE":

        validation["equal_name_weight_passed"] = all(
            np.isclose(
                group_weight,
                1.0 / len(frequencies),
                atol=TOLERANCE,
                rtol=0,
            )

            for group_weight in group_weights.values()
        )

    validation["passed"] = all(
        validation.values()
    )

    require(
        validation["passed"],
        f"가중치 검증 실패: {scope}_{policy}"
    )

    statistics = {
        "demand_scope": scope,
        "weight_policy": policy,
        "exponent": exponent,

        "demand_count": len(demand_indices),

        "unique_name_count": len(frequencies),

        "duplicate_name_excess_count": (
            len(demand_indices) - len(frequencies)
        ),

        "duplicate_name_group_count": sum(
            count > 1
            for count in frequencies.values()
        ),

        "max_name_frequency": max(
            frequencies.values()
        ),

        "weight_sum_before": weight_sum_before,

        "normalized_weight_sum": float(
            weights.sum()
        ),

        "minimum_positive_weight": float(
            positive_weights.min()
        ),

        "maximum_positive_weight": float(
            positive_weights.max()
        ),

        "maximum_name_group_weight": max(
            group_weights.values()
        ),

        "minimum_name_group_weight": min(
            group_weights.values()
        ),

        "group_weight_ratio": (
            max(group_weights.values())
            / min(group_weights.values())
        ),

        "validation": validation,
    }

    records = []

    for index in demand_indices:

        row = rows[index]

        name = row["normalized_name"]

        records.append({
            "demand_scope": scope,
            "weight_policy": policy,
            "row_index": index,
            "artifact_id": row["id"],
            "name": row["name"],
            "normalized_name": name,
            "name_frequency": frequencies[name],
            "weight": float(weights[index]),
            "name_group_weight": group_weights[name],
        })

    return weights, statistics, records


# 4. 동일 기준의 추가 평가 지표

def evaluate_common_weighted_coverage(
    selected,
    adjusted,
    weight_map,
):

    best_similarity = adjusted[
        :, selected
    ].max(axis=1)

    metrics = {}

    for scope in SCOPES:

        for policy in (
            "SQRT_INVERSE",
            "INVERSE",
        ):

            weights = weight_map[
                (scope, policy)
            ]

            metric_name = (
                f"adjusted_{scope.lower()}"
                f"_{policy.lower()}_coverage"
            )

            metrics[metric_name] = float(
                np.dot(
                    weights,
                    best_similarity,
                )
            )

    return metrics


# 5. 기존 균등 가중치 실험 재현

def validate_baseline_replay(
    selected,
    rows,
    objective,
    baseline_result,
    random_stats,
):

    selected_ids = [
        rows[index]["id"]
        for index in selected
    ]

    validation = {
        "selected_ids_passed": (
            selected_ids
            == baseline_result["selected_ids"]
        ),

        "objective_passed": bool(
            np.isclose(
                objective,
                baseline_result["objective_value"],
                atol=TOLERANCE,
                rtol=0,
            )
        ),

        "random_mean_passed": bool(
            np.isclose(
                random_stats["objective_mean"],
                baseline_result["random_objective_mean"],
                atol=TOLERANCE,
                rtol=0,
            )
        ),

        "random_max_passed": bool(
            np.isclose(
                random_stats["objective_max"],
                baseline_result["random_objective_max"],
                atol=TOLERANCE,
                rtol=0,
            )
        ),
    }

    validation["passed"] = all(
        validation.values()
    )

    require(
        validation["passed"],
        "기존 균등 가중치 실험 재현 실패"
    )

    return validation


# 6. 대표 유물 집합 변화 계산

def compare_selected_sets(
    selected,
    rows,
    baseline_ids,
):

    selected_ids = {
        rows[index]["id"]
        for index in selected
    }

    baseline_ids = set(baseline_ids)

    common_ids = (
        selected_ids & baseline_ids
    )

    return {
        "baseline_common_count": len(common_ids),

        "baseline_replaced_count": (
            len(selected_ids - baseline_ids)
        ),

        "baseline_jaccard": (
            len(common_ids)
            / len(selected_ids | baseline_ids)
        ),
    }


# 7. 전체 실험 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 동일 유물명 영향 보정 실험")
    print("=" * 65)

    (
        rows,
        matrix,
        candidate_indices,
        metadata,
    ) = load_similarity_data()

    (
        raw,
        adjusted,
        adjustment_baseline,
        threshold,
    ) = prepare_similarity_matrices(matrix)

    (
        baseline,
        baseline_experiments,
        baseline_hash,
    ) = load_baseline(
        metadata,
        rows,
        candidate_indices,
    )

    require(
        np.isclose(
            adjustment_baseline,
            baseline["adjustment_baseline"],
            atol=TOLERANCE,
            rtol=0,
        ),
        "유사도 보정 기준 불일치"
    )

    require(
        np.isclose(
            threshold,
            baseline["high_similarity_threshold"],
            atol=TOLERANCE,
            rtol=0,
        ),
        "상위 유사도 기준 불일치"
    )

    print(f"모델: {metadata['model_id']}")
    print(f"전체 유물: {len(rows)}")
    print(f"참가 후보: {len(candidate_indices)}")
    print(f"선정 유물: {K}")
    print(f"월드컵 선택 횟수: {K - 1}")

    # 8. 가중치 사전 생성 및 검증

    weight_map = {}
    weight_statistics = []
    weight_records = []

    print("\n[동일 유물명 기반 가중치 검증]")

    for scope in SCOPES:

        for policy in WEIGHT_POLICIES:

            weights, stats, records = (
                build_name_weights(
                    rows,
                    candidate_indices,
                    scope,
                    policy,
                )
            )

            weight_map[
                (scope, policy)
            ] = weights

            weight_statistics.append(stats)

            weight_records.extend(records)

            print(
                f"{scope:<10} "
                f"{policy:<13} | "
                f"대상={stats['demand_count']} | "
                f"고유명={stats['unique_name_count']} | "
                f"최대 빈도={stats['max_name_frequency']} | "
                f"집단 가중치 비율="
                f"{stats['group_weight_ratio']:.4f} | PASS"
            )

    # 9. 이전 실험과 동일한 무작위 선정 집합 생성

    random_selections = generate_random_selections(
        rows,
        candidate_indices,
        K,
        RANDOM_REPEAT,
        SEED,
    )

    index_by_id = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    comparison_records = []
    selected_records = []
    step_records = []
    random_records = []
    experiment_results = []
    replay_results = []

    # 10. 12개 교차 실험

    for scope in SCOPES:

        for mode in SIMILARITY_MODES:

            similarity = (
                raw if mode == "RAW" else adjusted
            )

            baseline_id = f"{scope}_{mode}"

            baseline_result = baseline_experiments[
                baseline_id
            ]

            baseline_selected = [
                index_by_id[artifact_id]
                for artifact_id
                in baseline_result["selected_ids"]
            ]

            baseline_common_metrics = (
                evaluate_common_weighted_coverage(
                    baseline_selected,
                    adjusted,
                    weight_map,
                )
            )

            for policy in WEIGHT_POLICIES:

                experiment_id = (
                    f"{scope}_{mode}_{policy}"
                )

                print("\n" + "-" * 65)
                print(f"[{experiment_id}]")
                print("-" * 65)

                weights = weight_map[
                    (scope, policy)
                ]

                selected, steps = (
                    greedy_facility_location(
                        similarity,
                        candidate_indices,
                        rows,
                        weights,
                        K,
                    )
                )

                validation = validate_selection(
                    selected,
                    rows,
                    candidate_indices,
                    K,
                )

                objective = facility_objective(
                    similarity,
                    selected,
                    weights,
                )

                # 이전 실험의 유물 집합도
                # 새 가중치를 적용하여 다시 평가

                baseline_objective = (
                    facility_objective(
                        similarity,
                        baseline_selected,
                        weights,
                    )
                )

                objective_improvement = (
                    objective - baseline_objective
                )

                metrics = evaluate_selection(
                    selected,
                    rows,
                    matrix,
                    adjusted,
                    candidate_indices,
                    threshold,
                )

                common_metrics = (
                    evaluate_common_weighted_coverage(
                        selected,
                        adjusted,
                        weight_map,
                    )
                )

                overlap = compare_selected_sets(
                    selected,
                    rows,
                    baseline_result["selected_ids"],
                )

                random_rows, random_stats = (
                    evaluate_random_baseline(
                        random_selections,
                        rows,
                        matrix,
                        adjusted,
                        candidate_indices,
                        threshold,
                        similarity,
                        weights,
                    )
                )

                random_win_ratio = float(
                    np.mean([
                        objective
                        > record["objective_value"]
                        + TOLERANCE
                        for record in random_rows
                    ])
                )

                # 균등 가중치 실험은
                # 이전 STEP 12-A와 동일해야 한다.

                if policy == "UNIFORM":

                    replay = validate_baseline_replay(
                        selected,
                        rows,
                        objective,
                        baseline_result,
                        random_stats,
                    )

                    replay_results.append({
                        "experiment_id": experiment_id,
                        **replay,
                    })

                    print("기존 실험 재현 검증: PASS")

                # 모든 실험을 동일한 평가 기준으로 비교

                comparison = {
                    "experiment_id": experiment_id,
                    "demand_scope": scope,
                    "similarity_mode": mode,
                    "weight_policy": policy,

                    "selected_k": K,

                    "demand_count": int(
                        np.count_nonzero(weights)
                    ),

                    "candidate_count": len(
                        candidate_indices
                    ),

                    "objective_value": objective,

                    "baseline_objective_same_weights": (
                        baseline_objective
                    ),

                    "objective_improvement": (
                        objective_improvement
                    ),

                    **metrics,

                    **common_metrics,

                    "delta_raw_all_coverage": (
                        metrics["raw_all_coverage"]
                        - baseline_result["raw_all_coverage"]
                    ),

                    "delta_raw_eligible_coverage": (
                        metrics["raw_eligible_coverage"]
                        - baseline_result["raw_eligible_coverage"]
                    ),

                    "delta_inverse_adjusted_all_coverage": (
                        common_metrics[
                            "adjusted_all_inverse_coverage"
                        ]
                        - baseline_common_metrics[
                            "adjusted_all_inverse_coverage"
                        ]
                    ),

                    "delta_inverse_adjusted_eligible_coverage": (
                        common_metrics[
                            "adjusted_eligible_inverse_coverage"
                        ]
                        - baseline_common_metrics[
                            "adjusted_eligible_inverse_coverage"
                        ]
                    ),

                    "delta_pairwise_diversity": (
                        metrics["pairwise_diversity"]
                        - baseline_result["pairwise_diversity"]
                    ),

                    **overlap,

                    "random_objective_mean": (
                        random_stats["objective_mean"]
                    ),

                    "random_objective_percentile_95": (
                        random_stats["objective_percentile_95"]
                    ),

                    "random_objective_max": (
                        random_stats["objective_max"]
                    ),

                    "random_improvement": (
                        objective
                        - random_stats["objective_mean"]
                    ),

                    "random_win_ratio": (
                        random_win_ratio
                    ),

                    "random_mean_pairwise_diversity": (
                        random_stats["mean_pairwise_diversity"]
                    ),

                    "passed": validation["passed"],
                }

                comparison_records.append(
                    comparison
                )

                for order, index in enumerate(
                    selected,
                    start=1,
                ):

                    row = rows[index]

                    selected_records.append({
                        "experiment_id": experiment_id,
                        "selection_order": order,
                        "row_index": index,
                        "artifact_id": row["id"],
                        "name": row["name"],
                        "normalized_name": row["normalized_name"],
                        "era": row["era"],
                        "material": row["material"],
                        "purpose": row["purpose"],
                        "museum": row["museum"],
                        "final_status": "ELIGIBLE",
                        "demand_weight": float(
                            weights[index]
                        ),
                    })

                    print(
                        f"{order:>2}. "
                        f"{row['name']} | "
                        f"{row['era']} | "
                        f"{row['material']}"
                    )

                for step in steps:

                    step_records.append({
                        "experiment_id": experiment_id,
                        **step,
                    })

                for record in random_rows:

                    random_records.append({
                        "experiment_id": experiment_id,
                        "repeat": record["repeat"],
                        "selected_ids": record["selected_ids"],
                        "objective_value": (
                            record["objective_value"]
                        ),
                        "pairwise_diversity": (
                            record["pairwise_diversity"]
                        ),
                    })

                experiment_results.append({
                    **comparison,

                    "random_baseline": random_stats,

                    "selection_validation": validation,

                    "selected_ids": [
                        rows[index]["id"]
                        for index in selected
                    ],
                })

                print("\n[기본 선정 결과와 비교]")

                print(
                    "변경 유물 수: "
                    f"{overlap['baseline_replaced_count']}"
                )

                print(
                    "기존 집합 목적함수(새 가중치): "
                    f"{baseline_objective:.6f}"
                )

                print(
                    f"새 집합 목적함수: "
                    f"{objective:.6f}"
                )

                print(
                    f"목적함수 개선량: "
                    f"{objective_improvement:+.6f}"
                )

                print(
                    "전체 대표성 변화: "
                    f"{comparison['delta_raw_all_coverage']:+.6f}"
                )

                print(
                    "참가 가능 유물 대표성 변화: "
                    f"{comparison['delta_raw_eligible_coverage']:+.6f}"
                )

                print(
                    "의미적 다양성 변화: "
                    f"{comparison['delta_pairwise_diversity']:+.6f}"
                )

                print(
                    f"재질 종류: "
                    f"{metrics['material_count']}"
                )

                print(
                    f"시대 종류: "
                    f"{metrics['era_count']}"
                )

                print(
                    "동일 재질 최대 선정 수: "
                    f"{metrics['max_same_material_count']}"
                )

                print(
                    f"무작위 선정 승률: "
                    f"{random_win_ratio:.2%}"
                )

                print("대표 유물 선정 검증: PASS")

    # 11. 최종 검증

    expected_experiments = (
        len(SCOPES)
        * len(SIMILARITY_MODES)
        * len(WEIGHT_POLICIES)
    )

    expected_weight_rows = (
        len(rows) + len(candidate_indices)
    ) * len(WEIGHT_POLICIES)

    validation = {
        "expected_experiment_count": (
            expected_experiments
        ),

        "actual_experiment_count": (
            len(comparison_records)
        ),

        "expected_selected_count": (
            expected_experiments * K
        ),

        "actual_selected_count": (
            len(selected_records)
        ),

        "expected_step_count": (
            expected_experiments * K
        ),

        "actual_step_count": len(step_records),

        "expected_weight_record_count": (
            expected_weight_rows
        ),

        "actual_weight_record_count": (
            len(weight_records)
        ),

        "expected_random_count": (
            expected_experiments * RANDOM_REPEAT
        ),

        "actual_random_count": (
            len(random_records)
        ),

        "baseline_replay_count": (
            len(replay_results)
        ),

        "baseline_replay_passed": (
            len(replay_results) == 4
            and all(
                row["passed"]
                for row in replay_results
            )
        ),

        "all_weights_passed": all(
            row["validation"]["passed"]
            for row in weight_statistics
        ),

        "all_experiments_passed": all(
            row["passed"]
            for row in comparison_records
        ),
    }

    validation["passed"] = (

        validation["expected_experiment_count"]
        == validation["actual_experiment_count"]

        and validation["expected_selected_count"]
        == validation["actual_selected_count"]

        and validation["expected_step_count"]
        == validation["actual_step_count"]

        and validation["expected_weight_record_count"]
        == validation["actual_weight_record_count"]

        and validation["expected_random_count"]
        == validation["actual_random_count"]

        and validation["baseline_replay_passed"]

        and validation["all_weights_passed"]

        and validation["all_experiments_passed"]
    )

    require(
        validation["passed"],
        "전체 가중치 기반 선정 실험 검증 실패"
    )

    # 12. 결과 파일 저장

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "facility_location_weighted_comparison_500.csv": (
            comparison_records
        ),

        "facility_location_weighted_selected_500.csv": (
            selected_records
        ),

        "facility_location_weighted_steps_500.csv": (
            step_records
        ),

        "facility_location_weighted_random_500.csv": (
            random_records
        ),

        "representative_name_weights_500.csv": (
            weight_records
        ),
    }

    output_hashes = {}

    for filename, records in outputs.items():

        path = RESULT_DIR / filename

        save_csv(
            path,
            records,
            list(records[0].keys()),
        )

        output_hashes[filename] = sha256(path)

    summary = {
        **metadata,

        "baseline_summary_sha256": baseline_hash,

        "target_count": len(rows),

        "candidate_count": len(candidate_indices),

        "selected_k": K,

        "worldcup_match_count": K - 1,

        "random_seed": SEED,

        "random_repeat": RANDOM_REPEAT,

        "weight_policies": WEIGHT_POLICIES,

        "weight_frequency_scope_policy": (
            "normalized-name frequency counted "
            "within each demand scope"
        ),

        "weight_normalization": (
            "all demand weights sum to 1"
        ),

        "adjustment_baseline": adjustment_baseline,

        "high_similarity_threshold": threshold,

        "weight_statistics": weight_statistics,

        "baseline_replay": replay_results,

        "experiments": experiment_results,

        "validation": validation,

        "output_sha256": output_hashes,

        "overall_passed": validation["passed"],
    }

    summary_path = (
        RESULT_DIR
        / "facility_location_weighted_summary_500.json"
    )

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("동일 유물명 영향 보정 종합 비교")
    print("=" * 65)

    for row in comparison_records:

        print(
            f"{row['experiment_id']:<32} | "
            f"ALL={row['raw_all_coverage']:.6f} | "
            f"ELIGIBLE="
            f"{row['raw_eligible_coverage']:.6f} | "
            f"Diversity="
            f"{row['pairwise_diversity']:.6f} | "
            f"Changed="
            f"{row['baseline_replaced_count']}"
        )

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[파일 저장 완료]")

    for filename in outputs:
        print(filename)

    print(summary_path.name)

    print("최종 가중치 기반 대표 유물 선정 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()