import json
import random

from collections import Counter, defaultdict

import numpy as np

from analyze_pilot_keywords_v2 import (
    read_json,
    save_csv,
    sha256,
)

from select_pilot_representatives_v2 import (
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

from select_pilot_weighted_representatives_v2 import (
    SCOPES,
    WEIGHT_POLICIES,
    build_name_weights,
    evaluate_common_weighted_coverage,
    validate_baseline_replay,
    compare_selected_sets,
)


# 1. 제약 조건 설정

CONSTRAINTS = {
    "C0": {
        "max_material": None,
        "max_era": None,
    },

    "C1": {
        "max_material": 2,
        "max_era": None,
    },

    "C2": {
        "max_material": 2,
        "max_era": 2,
    },

    "C3": {
        "max_material": 1,
        "max_era": 2,
    },
}

MAX_SEARCH_NODES = 50000

UNKNOWN_ERA = "__UNKNOWN_ERA__"


# 2. 기존 가중치 실험 결과 검증

def load_weighted_baseline(metadata, rows, candidate_indices):

    path = (
        RESULT_DIR
        / "facility_location_weighted_summary_500.json"
    )

    baseline = read_json(path)

    require(
        baseline["overall_passed"],
        "기존 가중치 실험 검증 실패"
    )

    for key, value in metadata.items():

        require(
            baseline[key] == value,
            f"기존 실험 데이터 불일치: {key}"
        )

    require(
        baseline["target_count"] == len(rows)
        and baseline["candidate_count"]
        == len(candidate_indices),
        "기존 실험 건수 불일치"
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

    require(
        baseline["weight_policies"] == WEIGHT_POLICIES,
        "가중치 정책 불일치"
    )

    for filename, digest in baseline["output_sha256"].items():

        require(
            sha256(RESULT_DIR / filename) == digest,
            f"이전 실험 파일 변경 감지: {filename}"
        )

    experiments = {
        row["experiment_id"]: row
        for row in baseline["experiments"]
        if row["similarity_mode"] == "ADJUSTED"
    }

    expected_ids = {
        f"{scope}_ADJUSTED_{policy}"
        for scope in SCOPES
        for policy in WEIGHT_POLICIES
    }

    require(
        set(experiments) == expected_ids,
        "기존 ADJUSTED 실험 구성 불일치"
    )

    print("기존 가중치 실험 무결성 검증: PASS")

    return (
        baseline,
        experiments,
        sha256(path),
    )


# 3. 재질 및 시대 분류 그룹

def build_constraint_groups(rows):

    material_groups = []
    era_groups = []

    for row in rows:

        # 재질 상위 분류는 표본 추출 시 사용한
        # 층화 코드를 그대로 사용한다.

        material_group = row["_sampling"]["stratum_code"]

        require(
            bool(material_group),
            f"재질 분류 코드 누락: {row['id']}"
        )

        # 시대미상 및 시대 정보가 없는 유물은
        # 하나의 미상 그룹으로 관리한다.

        if (
            row.get("era")
            and "era" in row.get("context_fields", [])
        ):

            era_group = row["era"]

        else:

            era_group = UNKNOWN_ERA

        material_groups.append(material_group)
        era_groups.append(era_group)

    return material_groups, era_groups


# 4. 현재 제약 조건을 충족하는 후보 조회

def available_candidates(
    selected,
    candidate_indices,
    rows,
    material_groups,
    era_groups,
    constraint,
):

    selected_set = set(selected)

    used_names = {
        rows[index]["normalized_name"]
        for index in selected
    }

    material_counts = Counter(
        material_groups[index]
        for index in selected
    )

    era_counts = Counter(
        era_groups[index]
        for index in selected
    )

    max_material = constraint["max_material"]
    max_era = constraint["max_era"]

    available = []

    for index in candidate_indices:

        if index in selected_set:
            continue

        if rows[index]["normalized_name"] in used_names:
            continue

        material = material_groups[index]
        era = era_groups[index]

        if (
            max_material is not None
            and material_counts[material] >= max_material
        ):
            continue

        if (
            max_era is not None
            and era_counts[era] >= max_era
        ):
            continue

        available.append(index)

    return available


# 5. 제약 조건 검증

def validate_constraints(
    selected,
    material_groups,
    era_groups,
    constraint,
):

    material_counts = Counter(
        material_groups[index]
        for index in selected
    )

    era_counts = Counter(
        era_groups[index]
        for index in selected
    )

    max_material_count = max(
        material_counts.values(),
        default=0,
    )

    max_era_count = max(
        era_counts.values(),
        default=0,
    )

    material_passed = (
        constraint["max_material"] is None
        or max_material_count
        <= constraint["max_material"]
    )

    era_passed = (
        constraint["max_era"] is None
        or max_era_count
        <= constraint["max_era"]
    )

    validation = {
        "material_group_count": len(material_counts),

        "era_group_count": len(era_counts),

        "maximum_material_frequency": (
            max_material_count
        ),

        "maximum_era_frequency": (
            max_era_count
        ),

        "unknown_era_count": (
            era_counts.get(UNKNOWN_ERA, 0)
        ),

        "material_constraint_passed": (
            material_passed
        ),

        "era_constraint_passed": era_passed,

        "material_counts": dict(material_counts),

        "era_counts": dict(era_counts),
    }

    validation["passed"] = (
        material_passed and era_passed
    )

    require(
        validation["passed"],
        "재질 또는 시대 제약 조건 위반"
    )

    return validation


# 6. 제약 기반 Greedy Facility Location

def constrained_facility_location(
    similarity,
    candidate_indices,
    rows,
    weights,
    material_groups,
    era_groups,
    constraint,
    k,
):

    # 제약이 없는 경우 기존 알고리즘을 그대로 재사용

    if (
        constraint["max_material"] is None
        and constraint["max_era"] is None
    ):

        selected, steps = greedy_facility_location(
            similarity,
            candidate_indices,
            rows,
            weights,
            k,
        )

        return selected, steps, {
            "search_nodes": None,
            "backtracking_used": False,
        }

    candidates = sorted(
        candidate_indices,
        key=lambda index: rows[index]["id"],
    )

    search_nodes = 0
    backtracking_used = False

    def search(selected, current_best, steps):

        nonlocal search_nodes
        nonlocal backtracking_used

        search_nodes += 1

        require(
            search_nodes <= MAX_SEARCH_NODES,
            "제약 조건 탐색 한도 초과"
        )

        if len(selected) == k:

            return selected, steps

        available = available_candidates(
            selected,
            candidates,
            rows,
            material_groups,
            era_groups,
            constraint,
        )

        remaining = k - len(selected)

        available_names = {
            rows[index]["normalized_name"]
            for index in available
        }

        # 남은 선택 횟수보다 고유 후보가 적으면
        # 해당 경로에서는 선정 완료가 불가능하다.

        if len(available_names) < remaining:

            return None

        candidate_matrix = similarity[:, available]

        improvements = np.maximum(
            candidate_matrix - current_best[:, None],
            0.0,
        )

        gains = weights @ improvements

        ranked_positions = sorted(
            range(len(available)),
            key=lambda position: (
                -float(gains[position]),
                rows[available[position]]["id"],
            ),
        )

        previous_objective = float(
            np.dot(weights, current_best)
        )

        # 한계효용이 가장 높은 후보부터 시도

        for position in ranked_positions:

            index = available[position]

            updated_best = np.maximum(
                current_best,
                similarity[:, index],
            )

            objective = float(
                np.dot(weights, updated_best)
            )

            marginal_gain = (
                objective - previous_objective
            )

            require(
                marginal_gain >= -TOLERANCE,
                "목적함수 감소 감지"
            )

            require(
                np.isclose(
                    marginal_gain,
                    float(gains[position]),
                    atol=TOLERANCE,
                    rtol=0,
                ),
                "제약 기반 한계효용 계산 불일치"
            )

            step = {
                "selection_order": len(selected) + 1,

                "artifact_id": rows[index]["id"],

                "name": rows[index]["name"],

                "objective_value": objective,

                "marginal_gain": marginal_gain,
            }

            result = search(
                selected + [index],
                updated_best,
                steps + [step],
            )

            if result is not None:

                return result

            # 이후 8개 선정이 불가능하다면
            # 이전 선택으로 돌아가 차순위 후보 탐색

            backtracking_used = True

        return None

    result = search(
        [],
        np.zeros(
            len(rows),
            dtype=np.float64,
        ),
        [],
    )

    require(
        result is not None,
        "제약 조건을 충족하는 대표 유물 집합 선정 실패"
    )

    selected, steps = result

    require(
        np.isclose(
            steps[-1]["objective_value"],
            facility_objective(
                similarity,
                selected,
                weights,
            ),
            atol=TOLERANCE,
            rtol=0,
        ),
        "최종 목적함수 재계산 불일치"
    )

    return selected, steps, {
        "search_nodes": search_nodes,
        "backtracking_used": backtracking_used,
    }


# 7. 동일한 제약 기반 무작위 선정

def generate_constrained_random_selections(
    rows,
    candidate_indices,
    material_groups,
    era_groups,
    constraint,
    k,
    repeat,
    seed,
):

    # C0는 STEP 12-A, B와 동일한 무작위 집합 사용

    if (
        constraint["max_material"] is None
        and constraint["max_era"] is None
    ):

        selections = generate_random_selections(
            rows,
            candidate_indices,
            k,
            repeat,
            seed,
        )

        return selections, repeat

    rng = random.Random(seed)

    candidates = sorted(
        candidate_indices,
        key=lambda index: rows[index]["id"],
    )

    selections = []
    attempts = 0

    max_attempts = repeat * 50

    while (
        len(selections) < repeat
        and attempts < max_attempts
    ):

        attempts += 1

        selected = []

        for _ in range(k):

            available = available_candidates(
                selected,
                candidates,
                rows,
                material_groups,
                era_groups,
                constraint,
            )

            if not available:

                break

            groups = defaultdict(list)

            for index in available:

                name = rows[index]["normalized_name"]

                groups[name].append(index)

            # 먼저 가능한 고유 유물명을 균등하게 선택하고
            # 해당 이름의 유물 중 한 건을 선택한다.

            selected_name = rng.choice(
                sorted(groups)
            )

            selected_index = rng.choice(
                groups[selected_name]
            )

            selected.append(selected_index)

        if len(selected) != k:

            # 불완전한 무작위 집합은 제외하고 다시 추출

            continue

        validate_selection(
            selected,
            rows,
            candidate_indices,
            k,
        )

        validate_constraints(
            selected,
            material_groups,
            era_groups,
            constraint,
        )

        selections.append(selected)

    require(
        len(selections) == repeat,
        "제약 기반 무작위 선정 횟수 부족"
    )

    return selections, attempts


# 8. 전체 실험 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 다양성 제약 기반 대표 유물 선정")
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
        weighted_baseline,
        baseline_experiments,
        baseline_hash,
    ) = load_weighted_baseline(
        metadata,
        rows,
        candidate_indices,
    )

    require(
        np.isclose(
            baseline_value,
            weighted_baseline["adjustment_baseline"],
            atol=TOLERANCE,
            rtol=0,
        ),
        "보정 유사도 기준 불일치"
    )

    require(
        np.isclose(
            threshold,
            weighted_baseline["high_similarity_threshold"],
            atol=TOLERANCE,
            rtol=0,
        ),
        "상위 유사도 기준 불일치"
    )

    material_groups, era_groups = (
        build_constraint_groups(rows)
    )

    index_by_id = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    print(f"선정 모델: {metadata['model_id']}")
    print(f"전체 분석 대상: {len(rows)}")
    print(f"참가 후보: {len(candidate_indices)}")
    print(f"대표 유물 선정 개수: {K}")
    print(f"월드컵 선택 횟수: {K - 1}")

    print("\n[참가 후보 분류 그룹]")

    print(
        "재질 그룹 수:",
        len({
            material_groups[index]
            for index in candidate_indices
        })
    )

    print(
        "시대 그룹 수:",
        len({
            era_groups[index]
            for index in candidate_indices
        })
    )

    # 9. 가중치 생성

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
                "가중치 검증 실패"
            )

            weight_map[
                (scope, policy)
            ] = weights

    # 10. 제약 조건별 무작위 비교 집합

    random_sets = {}
    random_generation = []

    print("\n[제약 조건별 무작위 집합 생성]")

    for constraint_id, constraint in CONSTRAINTS.items():

        selections, attempts = (
            generate_constrained_random_selections(
                rows,
                candidate_indices,
                material_groups,
                era_groups,
                constraint,
                K,
                RANDOM_REPEAT,
                SEED,
            )
        )

        random_sets[constraint_id] = selections

        random_generation.append({
            "constraint_id": constraint_id,

            "requested_count": RANDOM_REPEAT,

            "actual_count": len(selections),

            "attempt_count": attempts,

            "failed_attempt_count": (
                attempts - len(selections)
            ),

            "passed": (
                len(selections) == RANDOM_REPEAT
            ),
        })

        print(
            f"{constraint_id}: "
            f"{len(selections)}/{RANDOM_REPEAT} | "
            f"시도={attempts} | PASS"
        )

    comparison_records = []
    selected_records = []
    step_records = []
    random_records = []
    experiment_results = []
    replay_records = []

    # 11. 전체 제약 실험

    for scope in SCOPES:

        for policy in WEIGHT_POLICIES:

            weights = weight_map[
                (scope, policy)
            ]

            baseline_id = (
                f"{scope}_ADJUSTED_{policy}"
            )

            baseline_result = (
                baseline_experiments[baseline_id]
            )

            baseline_selected = [
                index_by_id[artifact_id]
                for artifact_id
                in baseline_result["selected_ids"]
            ]

            baseline_objective = facility_objective(
                adjusted,
                baseline_selected,
                weights,
            )

            require(
                np.isclose(
                    baseline_objective,
                    baseline_result["objective_value"],
                    atol=TOLERANCE,
                    rtol=0,
                ),
                "기준 집합 목적함수 재현 실패"
            )

            for constraint_id, constraint in CONSTRAINTS.items():

                experiment_id = (
                    f"{scope}_ADJUSTED_"
                    f"{policy}_{constraint_id}"
                )

                print("\n" + "-" * 65)
                print(f"[{experiment_id}]")
                print("-" * 65)

                selected, steps, search_stats = (
                    constrained_facility_location(
                        adjusted,
                        candidate_indices,
                        rows,
                        weights,
                        material_groups,
                        era_groups,
                        constraint,
                        K,
                    )
                )

                selection_validation = (
                    validate_selection(
                        selected,
                        rows,
                        candidate_indices,
                        K,
                    )
                )

                constraint_validation = (
                    validate_constraints(
                        selected,
                        material_groups,
                        era_groups,
                        constraint,
                    )
                )

                objective = facility_objective(
                    adjusted,
                    selected,
                    weights,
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
                        random_sets[constraint_id],
                        rows,
                        matrix,
                        adjusted,
                        candidate_indices,
                        threshold,
                        adjusted,
                        weights,
                    )
                )

                # 제약 없는 C0에서는 이전 실험과
                # 선정 결과 및 목적함수가 동일해야 한다.

                if constraint_id == "C0":

                    replay = validate_baseline_replay(
                        selected,
                        rows,
                        objective,
                        baseline_result,
                        random_stats,
                    )

                    replay_records.append({
                        "experiment_id": experiment_id,
                        **replay,
                    })

                    print("기존 가중치 실험 재현: PASS")

                random_win_ratio = float(
                    np.mean([
                        objective
                        > row["objective_value"]
                        + TOLERANCE
                        for row in random_rows
                    ])
                )

                objective_delta = (
                    objective - baseline_objective
                )

                objective_retention = (
                    objective / baseline_objective
                    if baseline_objective > 0
                    else None
                )

                comparison = {
                    "experiment_id": experiment_id,

                    "demand_scope": scope,

                    "similarity_mode": "ADJUSTED",

                    "weight_policy": policy,

                    "constraint_id": constraint_id,

                    "max_material_constraint": (
                        constraint["max_material"]
                    ),

                    "max_era_constraint": (
                        constraint["max_era"]
                    ),

                    "selected_k": K,

                    "demand_count": int(
                        np.count_nonzero(weights)
                    ),

                    "candidate_count": len(
                        candidate_indices
                    ),

                    "objective_value": objective,

                    "baseline_objective": (
                        baseline_objective
                    ),

                    "objective_delta": (
                        objective_delta
                    ),

                    "objective_retention": (
                        objective_retention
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

                    "delta_pairwise_diversity": (
                        metrics["pairwise_diversity"]
                        - baseline_result["pairwise_diversity"]
                    ),

                    "delta_material_count": (
                        metrics["material_count"]
                        - baseline_result["material_count"]
                    ),

                    "delta_era_count": (
                        metrics["era_count"]
                        - baseline_result["era_count"]
                    ),

                    "material_group_count": (
                        constraint_validation[
                            "material_group_count"
                        ]
                    ),

                    "era_group_count": (
                        constraint_validation[
                            "era_group_count"
                        ]
                    ),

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

                    "random_win_ratio": (
                        random_win_ratio
                    ),

                    "random_mean_pairwise_diversity": (
                        random_stats[
                            "mean_pairwise_diversity"
                        ]
                    ),

                    "random_improvement": (
                        objective
                        - random_stats["objective_mean"]
                    ),

                    "search_nodes": (
                        search_stats["search_nodes"]
                    ),

                    "backtracking_used": (
                        search_stats["backtracking_used"]
                    ),

                    "passed": (
                        selection_validation["passed"]
                        and constraint_validation["passed"]
                    ),
                }

                comparison_records.append(comparison)

                for order, index in enumerate(
                    selected,
                    start=1,
                ):

                    row = rows[index]

                    selected_records.append({
                        "experiment_id": experiment_id,
                        "constraint_id": constraint_id,
                        "selection_order": order,
                        "row_index": index,
                        "artifact_id": row["id"],
                        "name": row["name"],
                        "normalized_name": row["normalized_name"],
                        "era": row["era"],
                        "material": row["material"],
                        "purpose": row["purpose"],
                        "museum": row["museum"],
                        "material_group": material_groups[index],
                        "era_group": era_groups[index],
                        "final_status": "ELIGIBLE",
                    })

                    print(
                        f"{order:>2}. {row['name']} | "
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
                        "constraint_id": constraint_id,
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

                    "constraint": constraint,

                    "random_baseline": random_stats,

                    "selection_validation": (
                        selection_validation
                    ),

                    "constraint_validation": (
                        constraint_validation
                    ),

                    "selected_ids": [
                        rows[index]["id"]
                        for index in selected
                    ],
                })

                print("\n[제약 적용 결과]")

                print(
                    f"목적함수: {objective:.6f}"
                )

                print(
                    "기존 목적함수 대비 변화: "
                    f"{objective_delta:+.6f}"
                )

                print(
                    "목적함수 유지율: "
                    f"{objective_retention:.2%}"
                )

                print(
                    "전체 유물 대표성: "
                    f"{metrics['raw_all_coverage']:.6f}"
                )

                print(
                    "참가 가능 유물 대표성: "
                    f"{metrics['raw_eligible_coverage']:.6f}"
                )

                print(
                    "의미적 다양성: "
                    f"{metrics['pairwise_diversity']:.6f}"
                )

                print(
                    "의미적 다양성 변화: "
                    f"{comparison['delta_pairwise_diversity']:+.6f}"
                )

                print(
                    f"재질 종류: {metrics['material_count']}"
                )

                print(
                    f"시대 종류: {metrics['era_count']}"
                )

                print(
                    "동일 재질 최대 선정 수: "
                    f"{constraint_validation['maximum_material_frequency']}"
                )

                print(
                    "동일 시대 최대 선정 수: "
                    f"{constraint_validation['maximum_era_frequency']}"
                )

                print(
                    f"무작위 선정 승률: "
                    f"{random_win_ratio:.2%}"
                )

                print("대표 유물 제약 조건 검증: PASS")

    # 12. 최종 검증

    expected_experiments = (
        len(SCOPES)
        * len(WEIGHT_POLICIES)
        * len(CONSTRAINTS)
    )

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

        "actual_step_count": (
            len(step_records)
        ),

        "expected_random_count": (
            expected_experiments * RANDOM_REPEAT
        ),

        "actual_random_count": (
            len(random_records)
        ),

        "baseline_replay_count": len(
            replay_records
        ),

        "baseline_replay_passed": (
            len(replay_records)
            == len(SCOPES) * len(WEIGHT_POLICIES)

            and all(
                row["passed"]
                for row in replay_records
            )
        ),

        "random_generation_passed": all(
            row["passed"]
            for row in random_generation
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

        and validation["expected_random_count"]
        == validation["actual_random_count"]

        and validation["baseline_replay_passed"]

        and validation["random_generation_passed"]

        and validation["all_experiments_passed"]
    )

    require(
        validation["passed"],
        "전체 다양성 제약 실험 검증 실패"
    )

    # 13. 결과 저장

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "facility_location_constrained_comparison_500.csv": (
            comparison_records
        ),

        "facility_location_constrained_selected_500.csv": (
            selected_records
        ),

        "facility_location_constrained_steps_500.csv": (
            step_records
        ),

        "facility_location_constrained_random_500.csv": (
            random_records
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

        "weighted_baseline_summary_sha256": (
            baseline_hash
        ),

        "target_count": len(rows),

        "candidate_count": len(candidate_indices),

        "selected_k": K,

        "worldcup_match_count": K - 1,

        "similarity_mode": "ADJUSTED",

        "adjustment_baseline": baseline_value,

        "high_similarity_threshold": threshold,

        "weight_policies": WEIGHT_POLICIES,

        "constraints": CONSTRAINTS,

        "material_group_policy": (
            "original material sampling stratum code"
        ),

        "era_group_policy": (
            "informative era label; "
            "non-informative eras share one unknown group"
        ),

        "selection_algorithm": (
            "Greedy Facility Location with constraints "
            "and backtracking on infeasible completion"
        ),

        "max_search_nodes": MAX_SEARCH_NODES,

        "random_seed": SEED,

        "random_repeat": RANDOM_REPEAT,

        "random_sampling_policy": (
            "sequential uniform sampling of available "
            "unique names, then one artifact per name; "
            "discard incomplete sets; reuse the same "
            "random sets within each constraint"
        ),

        "random_generation": random_generation,

        "baseline_replay": replay_records,

        "experiments": experiment_results,

        "validation": validation,

        "output_sha256": output_hashes,

        "overall_passed": validation["passed"],
    }

    summary_path = (
        RESULT_DIR
        / "facility_location_constrained_summary_500.json"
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
    print("제약 조건별 대표 유물 선정 종합 비교")
    print("=" * 65)

    for row in comparison_records:

        print(
            f"{row['experiment_id']:<37} | "
            f"ALL={row['raw_all_coverage']:.6f} | "
            f"ELIGIBLE="
            f"{row['raw_eligible_coverage']:.6f} | "
            f"Diversity="
            f"{row['pairwise_diversity']:.6f} | "
            f"Material={row['material_count']} | "
            f"Era={row['era_count']}"
        )

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[파일 저장 완료]")

    for filename in outputs:
        print(filename)

    print(summary_path.name)

    print("최종 다양성 제약 기반 대표 유물 선정 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()