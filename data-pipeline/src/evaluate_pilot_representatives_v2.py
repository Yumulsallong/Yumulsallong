import json

from collections import defaultdict

import numpy as np

from analyze_pilot_keywords_v2 import (
    read_json,
    read_csv,
    save_csv,
    sha256,
)

from select_pilot_representatives_v2 import (
    RESULT_DIR,
    K,
    TOLERANCE,
    require,
    load_similarity_data,
    prepare_similarity_matrices,
    facility_objective,
    validate_selection,
    evaluate_selection,
)

from select_pilot_weighted_representatives_v2 import (
    SCOPES,
    WEIGHT_POLICIES,
    build_name_weights,
    evaluate_common_weighted_coverage,
)

from select_pilot_constrained_representatives_v2 import (
    CONSTRAINTS,
    build_constraint_groups,
    validate_constraints,
)


# 1. 종합 평가 설정

OBJECTIVES = [
    "adjusted_all_inverse_coverage",
    "adjusted_eligible_inverse_coverage",
    "pairwise_diversity",
    "material_count",
    "era_count",
]

SERVICE_REQUIREMENTS = {
    "max_material_frequency": 2,
    "max_era_frequency": 2,
    "min_known_era_count": 4,
}

SENSITIVITY_WEIGHTS = {
    "BALANCED": [
        0.20,
        0.20,
        0.20,
        0.20,
        0.20,
    ],

    "COVERAGE_PRIORITY": [
        0.35,
        0.35,
        0.10,
        0.10,
        0.10,
    ],

    "DIVERSITY_PRIORITY": [
        0.15,
        0.15,
        0.30,
        0.20,
        0.20,
    ],
}


# 2. 제약 실험 결과 로드 및 무결성 검증

def load_constrained_results(
    metadata,
    rows,
    candidate_indices,
):

    summary_path = (
        RESULT_DIR
        / "facility_location_constrained_summary_500.json"
    )

    summary = read_json(summary_path)

    require(
        summary["overall_passed"],
        "기존 제약 실험 검증 실패"
    )

    for key, value in metadata.items():

        require(
            summary[key] == value,
            f"제약 실험 데이터 불일치: {key}"
        )

    require(
        summary["target_count"] == len(rows)
        and summary["candidate_count"]
        == len(candidate_indices),
        "실험 데이터 건수 불일치"
    )

    require(
        summary["selected_k"] == K,
        "대표 유물 선정 개수 불일치"
    )

    require(
        summary["constraints"] == CONSTRAINTS,
        "제약 조건 설정 불일치"
    )

    require(
        summary["weight_policies"] == WEIGHT_POLICIES,
        "가중치 설정 불일치"
    )

    weighted_path = (
        RESULT_DIR
        / "facility_location_weighted_summary_500.json"
    )

    require(
        sha256(weighted_path)
        == summary["weighted_baseline_summary_sha256"],
        "이전 가중치 실험 변경 감지"
    )

    for filename, digest in summary["output_sha256"].items():

        require(
            sha256(RESULT_DIR / filename) == digest,
            f"제약 실험 결과 파일 변경 감지: {filename}"
        )

    expected_ids = {
        f"{scope}_ADJUSTED_{policy}_{constraint_id}"

        for scope in SCOPES
        for policy in WEIGHT_POLICIES
        for constraint_id in CONSTRAINTS
    }

    experiments = summary["experiments"]

    require(
        len(experiments) == len(expected_ids)
        and {
            row["experiment_id"]
            for row in experiments
        } == expected_ids,
        "종합 평가 대상 실험 구성 불일치"
    )

    selected_path = (
        RESULT_DIR
        / "facility_location_constrained_selected_500.csv"
    )

    selected_rows = read_csv(selected_path)

    require(
        len(selected_rows) == len(experiments) * K,
        "선정 결과 CSV 건수 불일치"
    )

    selected_groups = defaultdict(list)

    for row in selected_rows:

        selected_groups[
            row["experiment_id"]
        ].append(row)

    require(
        set(selected_groups) == expected_ids,
        "선정 결과 CSV 실험 구성 불일치"
    )

    for experiment in experiments:

        experiment_id = experiment["experiment_id"]

        records = sorted(
            selected_groups[experiment_id],
            key=lambda row: int(row["selection_order"]),
        )

        require(
            [
                int(row["selection_order"])
                for row in records
            ] == list(range(1, K + 1)),
            f"선정 순서 불일치: {experiment_id}"
        )

        require(
            [row["artifact_id"] for row in records]
            == experiment["selected_ids"],
            f"선정 유물 ID 불일치: {experiment_id}"
        )

    print("기존 제약 실험 결과 무결성 검증: PASS")

    return (
        summary,
        sha256(summary_path),
    )


# 3. 서비스 적합성 기준 검사

def check_service_requirements(
    metrics,
    constraint_validation,
):

    checks = {
        "material_passed": (
            constraint_validation[
                "maximum_material_frequency"
            ]
            <= SERVICE_REQUIREMENTS[
                "max_material_frequency"
            ]
        ),

        "era_passed": (
            constraint_validation[
                "maximum_era_frequency"
            ]
            <= SERVICE_REQUIREMENTS[
                "max_era_frequency"
            ]
        ),

        "known_era_count_passed": (
            metrics["era_count"]
            >= SERVICE_REQUIREMENTS[
                "min_known_era_count"
            ]
        ),
    }

    checks["passed"] = all(
        checks.values()
    )

    return checks


# 4. 모든 실험의 평가 지표 재계산

def recalculate_experiments(
    experiments,
    rows,
    matrix,
    adjusted,
    candidate_indices,
    material_groups,
    era_groups,
    weight_map,
    threshold,
):

    index_by_id = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    results = []

    for experiment in experiments:

        experiment_id = experiment["experiment_id"]

        require(
            experiment["passed"],
            f"검증 실패한 실험 발견: {experiment_id}"
        )

        selected = [
            index_by_id[artifact_id]

            for artifact_id
            in experiment["selected_ids"]
        ]

        validate_selection(
            selected,
            rows,
            candidate_indices,
            K,
        )

        constraint = CONSTRAINTS[
            experiment["constraint_id"]
        ]

        require(
            experiment["constraint"] == constraint,
            f"실험 제약 설정 불일치: {experiment_id}"
        )

        constraint_validation = (
            validate_constraints(
                selected,
                material_groups,
                era_groups,
                constraint,
            )
        )

        weights = weight_map[
            (
                experiment["demand_scope"],
                experiment["weight_policy"],
            )
        ]

        objective = facility_objective(
            adjusted,
            selected,
            weights,
        )

        require(
            np.isclose(
                objective,
                experiment["objective_value"],
                atol=TOLERANCE,
                rtol=0,
            ),
            f"기존 목적함수 재현 실패: {experiment_id}"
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

        all_metrics = {
            **metrics,
            **common_metrics,
        }

        # 모든 공통 평가 지표가
        # 이전 실험과 동일한지 검증한다.

        for key, value in all_metrics.items():

            require(
                np.isclose(
                    value,
                    experiment[key],
                    atol=TOLERANCE,
                    rtol=0,
                ),
                (
                    "평가 지표 재현 실패: "
                    f"{experiment_id}, {key}"
                )
            )

        service_validation = (
            check_service_requirements(
                metrics,
                constraint_validation,
            )
        )

        results.append({
            "experiment_id": experiment_id,

            "demand_scope": (
                experiment["demand_scope"]
            ),

            "weight_policy": (
                experiment["weight_policy"]
            ),

            "constraint_id": (
                experiment["constraint_id"]
            ),

            "selected_ids": (
                experiment["selected_ids"]
            ),

            **all_metrics,

            "maximum_material_frequency": (
                constraint_validation[
                    "maximum_material_frequency"
                ]
            ),

            "maximum_era_frequency": (
                constraint_validation[
                    "maximum_era_frequency"
                ]
            ),

            "unknown_era_count": (
                constraint_validation[
                    "unknown_era_count"
                ]
            ),

            "service_validation": (
                service_validation
            ),

            "service_eligible": (
                service_validation["passed"]
            ),

            "passed": True,
        })

    return results


# 5. 동일 유물 집합을 하나로 통합

def experiment_preference(experiment):

    # 같은 8개 유물을 생성한 여러 실험은
    # 하나의 대표 실험으로 정리한다.
    #
    # 더 강한 다양성 제약을 우선하고,
    # 동일한 경우 참가 가능 유물 대상,
    # 동일 유물명 균형 가중치를 우선한다.

    constraint_order = {
        "C3": 0,
        "C2": 1,
        "C1": 2,
        "C0": 3,
    }

    scope_order = {
        "ELIGIBLE": 0,
        "ALL": 1,
    }

    weight_order = {
        "INVERSE": 0,
        "SQRT_INVERSE": 1,
        "UNIFORM": 2,
    }

    return (
        constraint_order[
            experiment["constraint_id"]
        ],

        scope_order[
            experiment["demand_scope"]
        ],

        weight_order[
            experiment["weight_policy"]
        ],

        experiment["experiment_id"],
    )


def group_identical_selections(experiments):

    groups = defaultdict(list)

    for experiment in experiments:

        # 선정 순서가 달라도 8개의 ID가
        # 동일하면 같은 집합으로 취급한다.

        key = tuple(
            sorted(experiment["selected_ids"])
        )

        groups[key].append(experiment)

    results = []

    for group_number, key in enumerate(
        sorted(groups),
        start=1,
    ):

        members = groups[key]

        representative = sorted(
            members,
            key=experiment_preference,
        )[0]

        # 동일 집합의 공통 지표는 동일해야 한다.

        for member in members:

            for metric in OBJECTIVES:

                require(
                    np.isclose(
                        member[metric],
                        representative[metric],
                        atol=TOLERANCE,
                        rtol=0,
                    ),
                    "동일 유물 집합의 평가 지표 불일치"
                )

            require(
                member["service_eligible"]
                == representative["service_eligible"],
                "동일 유물 집합의 적합성 판정 불일치"
            )

        results.append({
            "selection_set_id": f"S{group_number:02d}",

            **representative,

            "equivalent_experiment_count": len(members),

            "equivalent_experiment_ids": "|".join(
                sorted(
                    member["experiment_id"]
                    for member in members
                )
            ),
        })

    return results


# 6. Pareto 지배 관계 판단

def dominates(left, right):

    left_values = np.array(
        [left[key] for key in OBJECTIVES],
        dtype=np.float64,
    )

    right_values = np.array(
        [right[key] for key in OBJECTIVES],
        dtype=np.float64,
    )

    no_worse = bool(
        np.all(
            left_values >= right_values - TOLERANCE
        )
    )

    strictly_better = bool(
        np.any(
            left_values > right_values + TOLERANCE
        )
    )

    return no_worse and strictly_better


def find_pareto_front(records):

    result = []

    for candidate in records:

        dominated = any(
            other["selection_set_id"]
            != candidate["selection_set_id"]

            and dominates(other, candidate)

            for other in records
        )

        if not dominated:

            result.append(candidate)

    require(
        bool(result),
        "Pareto Front 생성 실패"
    )

    return result


# 7. 상대 달성률 계산

def calculate_relative_attainment(records):

    maxima = {
        metric: max(
            float(row[metric])
            for row in records
        )

        for metric in OBJECTIVES
    }

    require(
        all(
            np.isfinite(value) and value > 0
            for value in maxima.values()
        ),
        "평가 지표 정규화 불가"
    )

    for row in records:

        ratios = []

        for metric in OBJECTIVES:

            ratio = (
                float(row[metric])
                / maxima[metric]
            )

            require(
                -TOLERANCE <= ratio <= 1.0 + TOLERANCE,
                "상대 달성률 범위 오류"
            )

            row[f"attainment_{metric}"] = ratio

            ratios.append(ratio)

        # 가장 부족한 지표를 우선 개선하는 Maximin

        row["minimum_attainment"] = min(
            ratios
        )

        row["mean_attainment"] = float(
            np.mean(ratios)
        )

        row["attainment_values"] = ratios

    return maxima


# 8. 최종 초기 표본 선정

def select_balanced_solution(pareto_front):

    ranked = sorted(
        pareto_front,
        key=lambda row: (
            -round(
                row["minimum_attainment"],
                12,
            ),

            -round(
                row["mean_attainment"],
                12,
            ),

            -round(
                row["adjusted_eligible_inverse_coverage"],
                12,
            ),

            row["selection_set_id"],
        ),
    )

    return ranked[0]


# 9. 우선순위 민감도 분석

def run_priority_sensitivity(
    pareto_front,
    primary,
):

    results = [{
        "scenario": "MAXIMIN",

        "selection_set_id": (
            primary["selection_set_id"]
        ),

        "experiment_id": primary["experiment_id"],

        "score": primary["minimum_attainment"],

        "same_as_primary": True,

        **{
            key: primary[key]
            for key in OBJECTIVES
        },
    }]

    for scenario, weight_values in (
        SENSITIVITY_WEIGHTS.items()
    ):

        weights = np.array(
            weight_values,
            dtype=np.float64,
        )

        require(
            np.isclose(weights.sum(), 1.0),
            "민감도 분석 가중치 합 불일치"
        )

        scored = []

        for row in pareto_front:

            score = float(
                np.dot(
                    weights,
                    row["attainment_values"],
                )
            )

            scored.append((
                score,
                row,
            ))

        scored.sort(
            key=lambda item: (
                -round(item[0], 12),
                -round(
                    item[1]["minimum_attainment"],
                    12,
                ),
                item[1]["selection_set_id"],
            ),
        )

        score, winner = scored[0]

        results.append({
            "scenario": scenario,

            "selection_set_id": (
                winner["selection_set_id"]
            ),

            "experiment_id": (
                winner["experiment_id"]
            ),

            "score": score,

            "same_as_primary": (
                winner["selection_set_id"]
                == primary["selection_set_id"]
            ),

            **{
                key: winner[key]
                for key in OBJECTIVES
            },
        })

    return results


# 10. 전체 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 대표 유물 선정 종합 평가")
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
        baseline_value,
        threshold,
    ) = prepare_similarity_matrices(matrix)

    (
        constrained_summary,
        constrained_hash,
    ) = load_constrained_results(
        metadata,
        rows,
        candidate_indices,
    )

    require(
        np.isclose(
            baseline_value,
            constrained_summary["adjustment_baseline"],
            atol=TOLERANCE,
            rtol=0,
        ),

        "유사도 보정 기준 불일치"
    )

    require(
        np.isclose(
            threshold,
            constrained_summary["high_similarity_threshold"],
            atol=TOLERANCE,
            rtol=0,
        ),

        "상위 유사도 기준 불일치"
    )

    material_groups, era_groups = (
        build_constraint_groups(rows)
    )

    weight_map = {}

    for scope in SCOPES:

        for policy in WEIGHT_POLICIES:

            weights, stats, _ = build_name_weights(
                rows,
                candidate_indices,
                scope,
                policy,
            )

            require(
                stats["validation"]["passed"],
                "공통 가중치 검증 실패"
            )

            weight_map[
                (scope, policy)
            ] = weights

    # 이전 24개 실험의 지표 재계산

    experiments = recalculate_experiments(
        constrained_summary["experiments"],
        rows,
        matrix,
        adjusted,
        candidate_indices,
        material_groups,
        era_groups,
        weight_map,
        threshold,
    )

    print(
        f"공통 평가 지표 재현: "
        f"{len(experiments)}건 PASS"
    )

    unique_sets = group_identical_selections(
        experiments
    )

    feasible_sets = [
        row
        for row in unique_sets
        if row["service_eligible"]
    ]

    require(
        bool(feasible_sets),
        "서비스 다양성 기준을 충족하는 집합 없음"
    )

    print(f"전체 실험 수: {len(experiments)}")

    print(
        f"고유 선정 집합: {len(unique_sets)}"
    )

    print(
        "중복 선정 집합 제거 수: "
        f"{len(experiments) - len(unique_sets)}"
    )

    print(
        f"서비스 기준 충족 집합: "
        f"{len(feasible_sets)}"
    )

    # 전체 집합과 서비스 가능 집합의
    # Pareto Front를 각각 기록

    global_front = find_pareto_front(
        unique_sets
    )

    feasible_front = find_pareto_front(
        feasible_sets
    )

    global_front_ids = {
        row["selection_set_id"]
        for row in global_front
    }

    feasible_front_ids = {
        row["selection_set_id"]
        for row in feasible_front
    }

    reference_maxima = (
        calculate_relative_attainment(
            unique_sets
        )
    )

    for row in unique_sets:

        row["global_pareto"] = (
            row["selection_set_id"]
            in global_front_ids
        )

        row["feasible_pareto"] = (
            row["selection_set_id"]
            in feasible_front_ids
        )

    selected = select_balanced_solution(
        feasible_front
    )

    sensitivity = run_priority_sensitivity(
        feasible_front,
        selected,
    )

    selected_set_id = (
        selected["selection_set_id"]
    )

    by_id = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    selected_indices = [
        by_id[artifact_id]
        for artifact_id in selected["selected_ids"]
    ]

    final_validation = validate_selection(
        selected_indices,
        rows,
        candidate_indices,
        K,
    )

    selected_constraint = CONSTRAINTS[
        selected["constraint_id"]
    ]

    final_constraint_validation = (
        validate_constraints(
            selected_indices,
            material_groups,
            era_groups,
            selected_constraint,
        )
    )

    print("\n[Pareto 분석]")

    print(
        f"전체 Pareto 집합 수: "
        f"{len(global_front)}"
    )

    print(
        "서비스 기준 충족 Pareto 집합 수: "
        f"{len(feasible_front)}"
    )

    for row in feasible_front:

        print(
            f"{row['selection_set_id']} | "
            f"{row['experiment_id']} | "
            f"최소 달성률="
            f"{row['minimum_attainment']:.4f} | "
            f"재질={row['material_count']} | "
            f"시대={row['era_count']}"
        )

    print("\n[대표 유물 선정 방식 결정]")

    print(
        f"선정 집합: {selected_set_id}"
    )

    print(
        f"대표 실험: "
        f"{selected['experiment_id']}"
    )

    print(
        f"최소 상대 달성률: "
        f"{selected['minimum_attainment']:.4f}"
    )

    print(
        f"평균 상대 달성률: "
        f"{selected['mean_attainment']:.4f}"
    )

    for metric in OBJECTIVES:

        print(
            f"{metric}: "
            f"{selected[metric]:.6f}"
        )

    print("\n[우선순위 민감도 분석]")

    for result in sensitivity:

        print(
            f"{result['scenario']:<20} "
            f"{result['experiment_id']} | "
            f"기본 선정 일치="
            f"{result['same_as_primary']}"
        )

    print("\n[초기 표본 선정 유물]")

    finalist_records = []

    for order, index in enumerate(
        selected_indices,
        start=1,
    ):

        row = rows[index]

        finalist_records.append({
            "selection_set_id": selected_set_id,

            "experiment_id": selected["experiment_id"],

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
        })

        print(
            f"{order:>2}. {row['name']} | "
            f"{row['era']} | "
            f"{row['material']}"
        )

    # 11. 결과 파일 구성

    comparison_records = []

    for row in unique_sets:

        record = {
            "selection_set_id": (
                row["selection_set_id"]
            ),

            "experiment_id": row["experiment_id"],

            "demand_scope": row["demand_scope"],

            "weight_policy": row["weight_policy"],

            "constraint_id": row["constraint_id"],

            "equivalent_experiment_count": (
                row["equivalent_experiment_count"]
            ),

            "equivalent_experiment_ids": (
                row["equivalent_experiment_ids"]
            ),

            "raw_all_coverage": (
                row["raw_all_coverage"]
            ),

            "raw_eligible_coverage": (
                row["raw_eligible_coverage"]
            ),

            **{
                key: row[key]
                for key in OBJECTIVES
            },

            "maximum_material_frequency": (
                row["maximum_material_frequency"]
            ),

            "maximum_era_frequency": (
                row["maximum_era_frequency"]
            ),

            "unknown_era_count": (
                row["unknown_era_count"]
            ),

            **{
                f"attainment_{key}": (
                    row[f"attainment_{key}"]
                )

                for key in OBJECTIVES
            },

            "minimum_attainment": (
                row["minimum_attainment"]
            ),

            "mean_attainment": (
                row["mean_attainment"]
            ),

            "service_eligible": (
                row["service_eligible"]
            ),

            "global_pareto": row["global_pareto"],

            "feasible_pareto": row["feasible_pareto"],

            "primary_selected": (
                row["selection_set_id"]
                == selected_set_id
            ),
        }

        comparison_records.append(record)

    pareto_records = [
        row
        for row in comparison_records
        if row["feasible_pareto"]
    ]

    pareto_records.sort(
        key=lambda row: (
            -row["minimum_attainment"],
            -row["mean_attainment"],
            row["selection_set_id"],
        )
    )

    # 12. 전체 검증

    validation = {
        "experiment_count": len(experiments),

        "unique_selection_count": len(unique_sets),

        "duplicate_selection_count": (
            len(experiments) - len(unique_sets)
        ),

        "feasible_selection_count": (
            len(feasible_sets)
        ),

        "global_pareto_count": len(global_front),

        "feasible_pareto_count": len(feasible_front),

        "all_experiments_recalculated": (
            len(experiments) == 24

            and all(
                row["passed"]
                for row in experiments
            )
        ),

        "group_count_passed": (
            sum(
                row["equivalent_experiment_count"]
                for row in unique_sets
            )
            == len(experiments)
        ),

        "primary_count_passed": (
            sum(
                row["primary_selected"]
                for row in comparison_records
            ) == 1
        ),

        "primary_pareto_passed": (
            selected_set_id in feasible_front_ids
        ),

        "service_requirement_passed": (
            selected["service_eligible"]
        ),

        "selected_count_passed": (
            len(finalist_records) == K
        ),

        "selection_validation_passed": (
            final_validation["passed"]
        ),

        "constraint_validation_passed": (
            final_constraint_validation["passed"]
        ),
    }

    validation["passed"] = all([
        validation["all_experiments_recalculated"],
        validation["group_count_passed"],
        validation["primary_count_passed"],
        validation["primary_pareto_passed"],
        validation["service_requirement_passed"],
        validation["selected_count_passed"],
        validation["selection_validation_passed"],
        validation["constraint_validation_passed"],
    ])

    require(
        validation["passed"],
        "대표 유물 선정 종합 평가 실패"
    )

    # 13. 파일 저장

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "pilot_selection_comparison_500.csv": (
            comparison_records
        ),

        "pilot_selection_pareto_500.csv": (
            pareto_records
        ),

        "pilot_selection_sensitivity_500.csv": (
            sensitivity
        ),

        "pilot_selected_representatives_500.csv": (
            finalist_records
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

        "constrained_summary_sha256": (
            constrained_hash
        ),

        "target_count": len(rows),

        "candidate_count": len(candidate_indices),

        "selected_k": K,

        "worldcup_match_count": K - 1,

        "evaluation_objectives": OBJECTIVES,

        "objective_direction": "MAXIMIZE",

        "service_requirements": (
            SERVICE_REQUIREMENTS
        ),

        "normalization_method": (
            "divide by maximum observed metric "
            "across all unique selection sets"
        ),

        "reference_maxima": reference_maxima,

        "decision_method": (
            "service eligibility filter, "
            "Pareto front, maximin relative attainment"
        ),

        "sensitivity_weights": (
            SENSITIVITY_WEIGHTS
        ),

        "selected_set_id": selected_set_id,

        "selected_experiment_id": (
            selected["experiment_id"]
        ),

        "selected_configuration": {
            "demand_scope": (
                selected["demand_scope"]
            ),

            "similarity_mode": "ADJUSTED",

            "weight_policy": (
                selected["weight_policy"]
            ),

            "constraint_id": (
                selected["constraint_id"]
            ),

            "constraint": selected_constraint,
        },

        "equivalent_experiment_ids": (
            selected["equivalent_experiment_ids"].split("|")
        ),

        "selected_metrics": {
            key: selected[key]
            for key in OBJECTIVES
        },

        "raw_all_coverage": (
            selected["raw_all_coverage"]
        ),

        "raw_eligible_coverage": (
            selected["raw_eligible_coverage"]
        ),

        "minimum_attainment": (
            selected["minimum_attainment"]
        ),

        "mean_attainment": (
            selected["mean_attainment"]
        ),

        "sensitivity": sensitivity,

        "selected_ids": selected["selected_ids"],

        "selection_validation": final_validation,

        "constraint_validation": (
            final_constraint_validation
        ),

        "validation": validation,

        "output_sha256": output_hashes,

        "sample_size_validation_completed": False,

        "human_review_completed": False,

        "image_validation_completed": False,

        "production_finalized": False,

        "selection_status": "PILOT_SELECTED",

        "overall_passed": validation["passed"],
    }

    summary_path = (
        RESULT_DIR
        / "pilot_selection_decision_500.json"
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

    print("\n[종합 평가 최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[파일 저장 완료]")

    for filename in outputs:
        print(filename)

    print(summary_path.name)

    print("\n초기 표본 대표 유물 선정: PASS")
    print("표본 크기 충분성 검증: PENDING")
    print("최종 참가 유물 수동 검토: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    main()