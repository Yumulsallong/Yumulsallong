import json
import random

from collections import defaultdict

import numpy as np

from analyze_pilot_keywords_v2 import (
    read_json,
    save_csv,
    sha256,
)

from select_pilot_representatives_v2 import (
    BASE_DIR,
    RESULT_DIR as REPRESENTATIVE_DIR,
    K,
    SEED,
    TOLERANCE,
    require,
    load_similarity_data,
    prepare_similarity_matrices,
    validate_selection,
    evaluate_selection,
)

from select_pilot_weighted_representatives_v2 import (
    build_name_weights,
)

from select_pilot_constrained_representatives_v2 import (
    CONSTRAINTS,
    build_constraint_groups,
    constrained_facility_location,
    validate_constraints,
)

from evaluate_pilot_representatives_v2 import (
    SERVICE_REQUIREMENTS,
    check_service_requirements,
)


# 1. 안정성 실험 설정

RESULT_DIR = BASE_DIR / "results/v2/stability"

TARGET = 500
HOLDOUT_SIZE = 100
TRAIN_SIZES = [200, 300, 400]
REPEAT = 30

STABILITY_CRITERIA = {
    "maximum_median_absolute_change": 0.02,
    "maximum_p90_absolute_change": 0.04,
    "minimum_median_material_jaccard": 0.60,
    "minimum_service_pass_ratio": 0.90,
}


# 2. 선정 방식 로드 및 검증

def load_selection_decision(metadata, rows):

    path = (
        REPRESENTATIVE_DIR
        / "pilot_selection_decision_500.json"
    )

    decision = read_json(path)

    require(
        decision["overall_passed"],
        "기존 종합 평가 검증 실패"
    )

    require(
        decision["selection_status"] == "PILOT_SELECTED",
        "초기 표본 선정 상태 불일치"
    )

    require(
        decision["target_count"] == len(rows) == TARGET,
        "초기 표본 건수 불일치"
    )

    require(
        decision["selected_k"] == K,
        "대표 유물 선정 개수 불일치"
    )

    for key, value in metadata.items():

        require(
            decision[key] == value,
            f"선정 데이터 변경 감지: {key}"
        )

    constrained_path = (
        REPRESENTATIVE_DIR
        / "facility_location_constrained_summary_500.json"
    )

    require(
        sha256(constrained_path)
        == decision["constrained_summary_sha256"],
        "제약 실험 결과 변경 감지"
    )

    for filename, digest in decision["output_sha256"].items():

        require(
            sha256(REPRESENTATIVE_DIR / filename) == digest,
            f"선정 결과 파일 변경 감지: {filename}"
        )

    configuration = decision["selected_configuration"]

    require(
        configuration["similarity_mode"] == "ADJUSTED",
        "선정 유사도 방식 불일치"
    )

    require(
        configuration["constraint"]
        == CONSTRAINTS[configuration["constraint_id"]],
        "선정 제약 조건 불일치"
    )

    require(
        decision["service_requirements"]
        == SERVICE_REQUIREMENTS,
        "서비스 다양성 기준 변경 감지"
    )

    return decision, sha256(path)


# 3. 비례 배정

def proportional_allocation(groups, target):

    capacities = {
        code: len(indices)
        for code, indices in groups.items()
    }

    total = sum(capacities.values())

    require(
        0 < target <= total,
        "표본 배정 가능 범위 초과"
    )

    # Largest Remainder 방식
    # 정수 나눗셈으로 부동소수점 오차 방지

    allocation = {
        code: size * target // total
        for code, size in capacities.items()
    }

    remainders = {
        code: size * target % total
        for code, size in capacities.items()
    }

    remaining = target - sum(
        allocation.values()
    )

    ranked_codes = sorted(
        capacities,
        key=lambda code: (
            -remainders[code],
            code,
        ),
    )

    for code in ranked_codes:

        if remaining == 0:
            break

        if allocation[code] < capacities[code]:

            allocation[code] += 1
            remaining -= 1

    require(
        remaining == 0
        and sum(allocation.values()) == target,
        "표본 배정 합계 검증 실패"
    )

    require(
        all(
            0 <= allocation[code] <= capacities[code]
            for code in capacities
        ),
        "층별 배정 가능 범위 초과"
    )

    return allocation


# 4. 층화 표본 분리

def take_stratified(groups, target):

    allocation = proportional_allocation(
        groups,
        target,
    )

    selected = {}
    remaining = {}

    for code, indices in groups.items():

        count = allocation[code]

        selected[code] = indices[:count]

        remaining[code] = indices[count:]

    return selected, remaining


def flatten_groups(groups):

    return sorted([
        index
        for indices in groups.values()
        for index in indices
    ])


# 5. 재질 층화를 유지한 중첩 표본 생성

def create_nested_split(rows, seed):

    groups = defaultdict(list)

    for index, row in enumerate(rows):

        code = row["_sampling"]["stratum_code"]

        groups[code].append(index)

    rng = random.Random(seed)

    shuffled_groups = {}

    for code in sorted(groups):

        indices = sorted(
            groups[code],
            key=lambda index: rows[index]["id"],
        )

        rng.shuffle(indices)

        shuffled_groups[code] = indices

    holdout_groups, training_pool = (
        take_stratified(
            shuffled_groups,
            HOLDOUT_SIZE,
        )
    )

    holdout_indices = flatten_groups(
        holdout_groups
    )

    train_sets = {}

    current_groups = training_pool

    # 400건 → 300건 → 200건 순으로 줄여서
    # 작은 표본이 큰 표본에 포함되도록 한다.

    for size in sorted(
        TRAIN_SIZES,
        reverse=True,
    ):

        selected_groups, _ = take_stratified(
            current_groups,
            size,
        )

        train_sets[size] = flatten_groups(
            selected_groups
        )

        current_groups = selected_groups

    require(
        len(holdout_indices) == HOLDOUT_SIZE
        and len(set(holdout_indices)) == HOLDOUT_SIZE,
        "평가 표본 건수 또는 중복 오류"
    )

    holdout_set = set(holdout_indices)

    expected_strata = set(groups)

    previous_train = set()

    for size in sorted(TRAIN_SIZES):

        train = train_sets[size]

        train_set = set(train)

        require(
            len(train) == len(train_set) == size,
            "선정용 표본 건수 또는 중복 오류"
        )

        require(
            not train_set & holdout_set,
            "선정용 데이터와 평가용 데이터 중복"
        )

        require(
            previous_train.issubset(train_set),
            "중첩 표본 구조 불일치"
        )

        train_strata = {
            rows[index]["_sampling"]["stratum_code"]
            for index in train
        }

        require(
            train_strata == expected_strata,
            "선정용 표본의 재질 층 누락"
        )

        previous_train = train_set

    holdout_strata = {
        rows[index]["_sampling"]["stratum_code"]
        for index in holdout_indices
    }

    require(
        holdout_strata == expected_strata,
        "평가 표본의 재질 층 누락"
    )

    require(
        previous_train | holdout_set
        == set(range(len(rows))),
        "전체 표본 분할 불일치"
    )

    return train_sets, holdout_indices


# 6. 고정된 선정 방식 실행

def select_with_configuration(
    rows,
    matrix,
    adjusted,
    eligible_indices,
    configuration,
    threshold,
):

    weights, _, _ = build_name_weights(
        rows,
        eligible_indices,
        configuration["demand_scope"],
        configuration["weight_policy"],
    )

    material_groups, era_groups = (
        build_constraint_groups(rows)
    )

    selected, steps, search_stats = (
        constrained_facility_location(
            adjusted,
            eligible_indices,
            rows,
            weights,
            material_groups,
            era_groups,
            configuration["constraint"],
            K,
        )
    )

    selection_validation = validate_selection(
        selected,
        rows,
        eligible_indices,
        K,
    )

    constraint_validation = validate_constraints(
        selected,
        material_groups,
        era_groups,
        configuration["constraint"],
    )

    metrics = evaluate_selection(
        selected,
        rows,
        matrix,
        adjusted,
        eligible_indices,
        threshold,
    )

    service_validation = (
        check_service_requirements(
            metrics,
            constraint_validation,
        )
    )

    return {
        "selected_indices": selected,

        "selected_ids": [
            rows[index]["id"]
            for index in selected
        ],

        "selected_material_groups": sorted({
            material_groups[index]
            for index in selected
        }),

        "selected_names": [
            rows[index]["name"]
            for index in selected
        ],

        "training_objective": (
            steps[-1]["objective_value"]
        ),

        "training_pairwise_diversity": (
            metrics["pairwise_diversity"]
        ),

        "material_count": metrics["material_count"],

        "era_count": metrics["era_count"],

        "unknown_era_count": (
            constraint_validation["unknown_era_count"]
        ),

        "service_eligible": (
            service_validation["passed"]
        ),

        "search_stats": search_stats,

        "passed": (
            selection_validation["passed"]
            and constraint_validation["passed"]
        ),
    }


# 7. 평가용 표본 가중치 계산

def prepare_holdout_weights(
    rows,
    holdout_indices,
    eligible_set,
):

    holdout_rows = [
        rows[index]
        for index in holdout_indices
    ]

    holdout_eligible = [
        local_index

        for local_index, global_index
        in enumerate(holdout_indices)

        if global_index in eligible_set
    ]

    require(
        bool(holdout_eligible),
        "평가 표본에 참가 가능 유물 없음"
    )

    weight_map = {}

    for scope in (
        "ALL",
        "ELIGIBLE",
    ):

        weights, stats, _ = build_name_weights(
            holdout_rows,
            holdout_eligible,
            scope,
            "INVERSE",
        )

        require(
            stats["validation"]["passed"],
            "평가 표본 가중치 검증 실패"
        )

        weight_map[scope] = weights

    return (
        weight_map,
        len(holdout_eligible),
    )


# 8. 평가용 표본 대표성 검증

def evaluate_holdout(
    matrix,
    adjusted,
    holdout_indices,
    selected_indices,
    holdout_weights,
    threshold,
):

    require(
        not set(holdout_indices)
        & set(selected_indices),
        "선정 대표 유물이 평가 표본에 포함됨"
    )

    # 평가용 유물은 선정 과정에 참여하지 않으며
    # 선정된 대표 유물과의 유사도로만 평가한다.

    holdout_raw = matrix[
        np.ix_(
            holdout_indices,
            selected_indices,
        )
    ].max(axis=1)

    holdout_adjusted = adjusted[
        np.ix_(
            holdout_indices,
            selected_indices,
        )
    ].max(axis=1)

    metrics = {}

    for scope, weights in (
        holdout_weights.items()
    ):

        prefix = f"holdout_{scope.lower()}"

        metrics[
            f"{prefix}_raw_inverse_coverage"
        ] = float(
            np.dot(
                weights,
                holdout_raw,
            )
        )

        metrics[
            f"{prefix}_adjusted_inverse_coverage"
        ] = float(
            np.dot(
                weights,
                holdout_adjusted,
            )
        )

        metrics[
            f"{prefix}_high_similarity_ratio"
        ] = float(
            np.dot(
                weights,
                (
                    holdout_raw >= threshold
                ).astype(np.float64),
            )
        )

    require(
        all(
            np.isfinite(value)
            for value in metrics.values()
        ),
        "평가 표본 대표성 지표 오류"
    )

    return metrics


# 9. 집합 안정성 비교

def jaccard(left, right):

    left = set(left)
    right = set(right)

    union = left | right

    if not union:

        return 1.0

    return len(left & right) / len(union)


# 10. 전체 실험 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 초기 표본 크기 안정성 검증")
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

    decision, decision_hash = (
        load_selection_decision(
            metadata,
            rows,
        )
    )

    configuration = (
        decision["selected_configuration"]
    )

    eligible_set = set(candidate_indices)

    print(f"전체 표본: {len(rows)}")
    print(f"선정 모델: {metadata['model_id']}")
    print(
        f"선정 방식: {decision['selected_experiment_id']}"
    )
    print(f"평가 표본 크기: {HOLDOUT_SIZE}")
    print(f"선정용 표본 크기: {TRAIN_SIZES}")
    print(f"반복 횟수: {REPEAT}")

    # 11. 500건 기존 선정 결과 재현

    full_result = select_with_configuration(
        rows,
        matrix,
        adjusted,
        candidate_indices,
        configuration,
        threshold,
    )

    require(
        full_result["passed"]
        and full_result["selected_ids"]
        == decision["selected_ids"],
        "500건 기존 선정 결과 재현 실패"
    )

    require(
        full_result["service_eligible"],
        "기존 500건 서비스 적합성 검증 실패"
    )

    print("500건 대표 유물 선정 재현: PASS")

    experiment_records = []
    split_records = []
    paired_records = []

    # 12. 반복 재표본 추출 실험

    for repeat in range(1, REPEAT + 1):

        seed = SEED + repeat - 1

        train_sets, holdout_indices = (
            create_nested_split(
                rows,
                seed,
            )
        )

        holdout_weights, holdout_eligible_count = (
            prepare_holdout_weights(
                rows,
                holdout_indices,
                eligible_set,
            )
        )

        split_records.append({
            "repeat": repeat,
            "seed": seed,
            "holdout_count": len(holdout_indices),
            "holdout_eligible_count": (
                holdout_eligible_count
            ),

            "holdout_ids": "|".join(
                rows[index]["id"]
                for index in holdout_indices
            ),

            "train_200_ids": "|".join(
                rows[index]["id"]
                for index in train_sets[200]
            ),

            "train_300_ids": "|".join(
                rows[index]["id"]
                for index in train_sets[300]
            ),

            "train_400_ids": "|".join(
                rows[index]["id"]
                for index in train_sets[400]
            ),
        })

        repeat_results = {}

        for size in TRAIN_SIZES:

            train_indices = train_sets[size]

            train_rows = [
                rows[index]
                for index in train_indices
            ]

            train_matrix = matrix[
                np.ix_(
                    train_indices,
                    train_indices,
                )
            ]

            train_adjusted = adjusted[
                np.ix_(
                    train_indices,
                    train_indices,
                )
            ]

            train_eligible = [
                local_index

                for local_index, global_index
                in enumerate(train_indices)

                if global_index in eligible_set
            ]

            selected = select_with_configuration(
                train_rows,
                train_matrix,
                train_adjusted,
                train_eligible,
                configuration,
                threshold,
            )

            # 부분 표본 내부 행 번호를
            # 전체 500건에서의 행 번호로 변환한다.

            selected_global_indices = [
                train_indices[index]

                for index
                in selected["selected_indices"]
            ]

            require(
                set(selected_global_indices)
                .issubset(set(train_indices)),
                "선정용 부분 표본 범위 위반"
            )

            require(
                all(
                    index in eligible_set
                    for index in selected_global_indices
                ),
                "참가 불가능 유물 선정"
            )

            test_metrics = evaluate_holdout(
                matrix,
                adjusted,
                holdout_indices,
                selected_global_indices,
                holdout_weights,
                threshold,
            )

            record = {
                "repeat": repeat,

                "seed": seed,

                "train_size": size,

                "train_eligible_count": len(
                    train_eligible
                ),

                "holdout_count": HOLDOUT_SIZE,

                "holdout_eligible_count": (
                    holdout_eligible_count
                ),

                "training_objective": (
                    selected["training_objective"]
                ),

                **test_metrics,

                "pairwise_diversity": (
                    selected["training_pairwise_diversity"]
                ),

                "material_count": (
                    selected["material_count"]
                ),

                "era_count": (
                    selected["era_count"]
                ),

                "unknown_era_count": (
                    selected["unknown_era_count"]
                ),

                "full_id_jaccard": jaccard(
                    selected["selected_ids"],
                    full_result["selected_ids"],
                ),

                "full_material_jaccard": jaccard(
                    selected["selected_material_groups"],
                    full_result["selected_material_groups"],
                ),

                "selected_ids": "|".join(
                    selected["selected_ids"]
                ),

                "selected_names": "|".join(
                    selected["selected_names"]
                ),

                "selected_material_groups": "|".join(
                    selected["selected_material_groups"]
                ),

                "service_eligible": (
                    selected["service_eligible"]
                ),

                "passed": selected["passed"],
            }

            experiment_records.append(record)

            repeat_results[size] = record

        # 동일한 평가용 표본에서
        # 200→300, 300→400의 성능 변화 비교

        for small, large in zip(
            TRAIN_SIZES[:-1],
            TRAIN_SIZES[1:],
        ):

            before = repeat_results[small]
            after = repeat_results[large]

            all_delta = (
                after[
                    "holdout_all_adjusted_inverse_coverage"
                ]

                - before[
                    "holdout_all_adjusted_inverse_coverage"
                ]
            )

            eligible_delta = (
                after[
                    "holdout_eligible_adjusted_inverse_coverage"
                ]

                - before[
                    "holdout_eligible_adjusted_inverse_coverage"
                ]
            )

            paired_records.append({
                "repeat": repeat,

                "from_size": small,

                "to_size": large,

                "all_coverage_delta": all_delta,

                "all_coverage_absolute_delta": (
                    abs(all_delta)
                ),

                "eligible_coverage_delta": (
                    eligible_delta
                ),

                "eligible_coverage_absolute_delta": (
                    abs(eligible_delta)
                ),

                "id_jaccard": jaccard(
                    before["selected_ids"].split("|"),
                    after["selected_ids"].split("|"),
                ),

                "material_jaccard": jaccard(
                    before[
                        "selected_material_groups"
                    ].split("|"),

                    after[
                        "selected_material_groups"
                    ].split("|"),
                ),
            })

        print(
            f"[{repeat:02d}/{REPEAT}] "
            f"200="
            f"{repeat_results[200]['holdout_all_adjusted_inverse_coverage']:.6f} | "
            f"300="
            f"{repeat_results[300]['holdout_all_adjusted_inverse_coverage']:.6f} | "
            f"400="
            f"{repeat_results[400]['holdout_all_adjusted_inverse_coverage']:.6f}"
        )

    # 13. 표본 크기별 종합 평가

    size_summaries = []

    print("\n[표본 크기별 검증 결과]")

    for size in TRAIN_SIZES:

        records = [
            row
            for row in experiment_records
            if row["train_size"] == size
        ]

        all_scores = np.array([
            row[
                "holdout_all_adjusted_inverse_coverage"
            ]
            for row in records
        ])

        eligible_scores = np.array([
            row[
                "holdout_eligible_adjusted_inverse_coverage"
            ]
            for row in records
        ])

        summary = {
            "train_size": size,

            "repeat_count": len(records),

            "mean_holdout_all_coverage": float(
                np.mean(all_scores)
            ),

            "std_holdout_all_coverage": float(
                np.std(all_scores)
            ),

            "mean_holdout_eligible_coverage": float(
                np.mean(eligible_scores)
            ),

            "std_holdout_eligible_coverage": float(
                np.std(eligible_scores)
            ),

            "mean_pairwise_diversity": float(
                np.mean([
                    row["pairwise_diversity"]
                    for row in records
                ])
            ),

            "mean_material_count": float(
                np.mean([
                    row["material_count"]
                    for row in records
                ])
            ),

            "mean_era_count": float(
                np.mean([
                    row["era_count"]
                    for row in records
                ])
            ),

            "mean_full_id_jaccard": float(
                np.mean([
                    row["full_id_jaccard"]
                    for row in records
                ])
            ),

            "mean_full_material_jaccard": float(
                np.mean([
                    row["full_material_jaccard"]
                    for row in records
                ])
            ),

            "service_pass_ratio": float(
                np.mean([
                    row["service_eligible"]
                    for row in records
                ])
            ),
        }

        size_summaries.append(summary)

        print(
            f"{size}건 | "
            f"ALL={summary['mean_holdout_all_coverage']:.6f} | "
            f"ELIGIBLE="
            f"{summary['mean_holdout_eligible_coverage']:.6f} | "
            f"서비스 충족률="
            f"{summary['service_pass_ratio']:.2%}"
        )

    # 14. 표본 확대에 따른 변화량

    change_summaries = []

    for small, large in zip(
        TRAIN_SIZES[:-1],
        TRAIN_SIZES[1:],
    ):

        records = [
            row
            for row in paired_records
            if row["from_size"] == small
            and row["to_size"] == large
        ]

        all_abs = [
            row["all_coverage_absolute_delta"]
            for row in records
        ]

        eligible_abs = [
            row["eligible_coverage_absolute_delta"]
            for row in records
        ]

        change_summaries.append({
            "from_size": small,

            "to_size": large,

            "repeat_count": len(records),

            "median_all_delta": float(
                np.median([
                    row["all_coverage_delta"]
                    for row in records
                ])
            ),

            "median_eligible_delta": float(
                np.median([
                    row["eligible_coverage_delta"]
                    for row in records
                ])
            ),

            "median_all_absolute_delta": float(
                np.median(all_abs)
            ),

            "median_eligible_absolute_delta": float(
                np.median(eligible_abs)
            ),

            "p90_all_absolute_delta": float(
                np.percentile(all_abs, 90)
            ),

            "p90_eligible_absolute_delta": float(
                np.percentile(eligible_abs, 90)
            ),

            "median_id_jaccard": float(
                np.median([
                    row["id_jaccard"]
                    for row in records
                ])
            ),

            "median_material_jaccard": float(
                np.median([
                    row["material_jaccard"]
                    for row in records
                ])
            ),
        })

    # 15. 초기 표본 안정성 판단

    final_change = change_summaries[-1]

    latest_size = size_summaries[-1]

    criteria = STABILITY_CRITERIA

    stability_checks = {
        "all_median_change_passed": (
            final_change["median_all_absolute_delta"]
            <= criteria["maximum_median_absolute_change"]
        ),

        "eligible_median_change_passed": (
            final_change["median_eligible_absolute_delta"]
            <= criteria["maximum_median_absolute_change"]
        ),

        "all_p90_change_passed": (
            final_change["p90_all_absolute_delta"]
            <= criteria["maximum_p90_absolute_change"]
        ),

        "eligible_p90_change_passed": (
            final_change["p90_eligible_absolute_delta"]
            <= criteria["maximum_p90_absolute_change"]
        ),

        "material_stability_passed": (
            final_change["median_material_jaccard"]
            >= criteria["minimum_median_material_jaccard"]
        ),

        "service_eligibility_passed": (
            latest_size["service_pass_ratio"]
            >= criteria["minimum_service_pass_ratio"]
        ),
    }

    pilot_stability_passed = all(
        stability_checks.values()
    )

    if pilot_stability_passed:

        recommendation = "PILOT_STABLE"

    else:

        recommendation = "EXPANSION_RECOMMENDED"

    # 실험 무결성 검증과
    # 표본 안정성 여부는 구분한다.

    validation = {
        "expected_experiment_count": (
            REPEAT * len(TRAIN_SIZES)
        ),

        "actual_experiment_count": (
            len(experiment_records)
        ),

        "expected_split_count": REPEAT,

        "actual_split_count": len(split_records),

        "expected_paired_count": (
            REPEAT * (len(TRAIN_SIZES) - 1)
        ),

        "actual_paired_count": (
            len(paired_records)
        ),

        "all_selection_experiments_passed": all(
            row["passed"]
            for row in experiment_records
        ),

        "full_selection_replay_passed": True,
    }

    validation["passed"] = (
        validation["expected_experiment_count"]
        == validation["actual_experiment_count"]

        and validation["expected_split_count"]
        == validation["actual_split_count"]

        and validation["expected_paired_count"]
        == validation["actual_paired_count"]

        and validation["all_selection_experiments_passed"]
    )

    require(
        validation["passed"],
        "표본 안정성 실험 무결성 검증 실패"
    )

    print("\n[표본 크기 확대에 따른 변화]")

    for key, value in final_change.items():

        if isinstance(value, float):

            print(f"{key}: {value:.6f}")

        else:

            print(f"{key}: {value}")

    print("\n[표본 안정성 판단]")

    for key, value in stability_checks.items():

        print(f"{key}: {value}")

    print(
        f"pilot_stability_passed: "
        f"{pilot_stability_passed}"
    )

    print(
        f"recommendation: {recommendation}"
    )

    # 16. 결과 파일 저장

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "pilot_stability_experiments_500.csv": (
            experiment_records
        ),

        "pilot_stability_splits_500.csv": (
            split_records
        ),

        "pilot_stability_paired_500.csv": (
            paired_records
        ),

        "pilot_stability_by_size_500.csv": (
            size_summaries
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

        "pilot_selection_decision_sha256": (
            decision_hash
        ),

        "target_count": len(rows),

        "selected_k": K,

        "selected_configuration": configuration,

        "train_sizes": TRAIN_SIZES,

        "holdout_size": HOLDOUT_SIZE,

        "repeat_count": REPEAT,

        "random_seed": SEED,

        "sampling_policy": (
            "material-stratified nested subsampling "
            "with the same holdout within each repeat"
        ),

        "evaluation_weight_policy": (
            "INVERSE within each holdout scope"
        ),

        "adjustment_baseline": baseline_value,

        "high_similarity_threshold": threshold,

        "adjustment_reference_policy": (
            "fixed full-pilot reference for comparability"
        ),

        "stability_criteria": STABILITY_CRITERIA,

        "size_summaries": size_summaries,

        "change_summaries": change_summaries,

        "stability_checks": stability_checks,

        "pilot_stability_passed": (
            pilot_stability_passed
        ),

        "recommendation": recommendation,

        "sample_size_validation_completed": True,

        "population_sufficiency_proven": False,

        "independent_external_validation": False,

        "validation": validation,

        "output_sha256": output_hashes,

        "overall_passed": validation["passed"],
    }

    path = (
        RESULT_DIR
        / "pilot_stability_summary_500.json"
    )

    with path.open(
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

    print("\n[최종 실험 검증]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print("\n[파일 저장 완료]")

    for filename in outputs:

        print(filename)

    print(path.name)

    print("\n표본 안정성 실험 무결성: PASS")
    print(f"초기 표본 안정성 판단: {recommendation}")
    print("=" * 65)


if __name__ == "__main__":
    main()