import json
import random

from collections import defaultdict
from pathlib import Path

import numpy as np

from analyze_pilot_keywords_v2 import (
    load_data,
    read_json,
    read_csv,
    save_csv,
    sha256,
)

from calculate_pilot_similarity_v2 import (
    validate_similarity,
)

from prepare_pilot_evaluation_v2 import (
    validate_index,
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

SIMILARITY_RESULT_DIR = (
    BASE_DIR / "results/v2/similarity"
)

RESULT_DIR = (
    BASE_DIR / "results/v2/representatives"
)

TARGET = 500
K = 8
SEED = 42
RANDOM_REPEAT = 500
TOLERANCE = 1e-10

EXPERIMENTS = [
    ("ALL_RAW", "ALL", "RAW"),
    ("ALL_ADJUSTED", "ALL", "ADJUSTED"),
    ("ELIGIBLE_RAW", "ELIGIBLE", "RAW"),
    ("ELIGIBLE_ADJUSTED", "ELIGIBLE", "ADJUSTED"),
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 데이터 및 유사도 행렬 로드

def load_similarity_data():

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash,
    ) = load_data()

    summary_path = (
        SIMILARITY_RESULT_DIR
        / "similarity_summary_500.json"
    )

    summary = read_json(summary_path)

    require(
        summary["overall_passed"],
        "유사도 행렬 검증 실패"
    )

    require(
        summary["run_id"] == run_id,
        "실행 ID 불일치"
    )

    require(
        summary["target_count"] == len(rows) == TARGET,
        "분석 유물 수 불일치"
    )

    require(
        summary["source_data_sha256"] == source_hash,
        "분석 데이터 변경 감지"
    )

    require(
        summary["candidate_audit_sha256"] == audit_hash,
        "참가 후보 판정 결과 변경 감지"
    )

    selection_path = (
        BASE_DIR
        / "results/v2/model_evaluation"
        / "model_selection_500.json"
    )

    require(
        sha256(selection_path)
        == summary["model_selection_sha256"],
        "선정 모델 변경 감지"
    )

    run_dir = (
        BASE_DIR / "data/processed/v2" / run_id
    )

    audit_path = (
        run_dir
        / "worldcup_candidates"
        / "candidate_audit.csv"
    )

    require(
        sha256(audit_path) == audit_hash,
        "참가 후보 검증 파일 불일치"
    )

    audit_rows = read_csv(audit_path)

    require(
        [row["artifact_id"] for row in audit_rows]
        == [row["id"] for row in rows],
        "참가 후보 데이터 순서 불일치"
    )

    eligible_ids = {
        row["artifact_id"]
        for row in audit_rows
        if row["final_status"] == "ELIGIBLE"
    }

    require(
        len(eligible_ids)
        == len(eligible)
        == summary["candidate_count"],
        "참가 가능 유물 수 불일치"
    )

    candidate_indices = [
        index
        for index, row in enumerate(rows)
        if row["id"] in eligible_ids
    ]

    unique_names = {
        rows[index]["normalized_name"]
        for index in candidate_indices
    }

    require(
        len(unique_names) >= K,
        "고유 참가 가능 유물명 부족"
    )

    matrix_path = (
        BASE_DIR / summary["similarity_matrix_path"]
    )

    index_path = (
        BASE_DIR / summary["artifact_index_path"]
    )

    require(
        sha256(matrix_path)
        == summary["similarity_matrix_sha256"],
        "유사도 행렬 파일 변경 감지"
    )

    validate_index(
        index_path,
        rows,
        eligible_ids,
        summary["artifact_index_sha256"],
    )

    matrix = np.load(
        matrix_path,
        allow_pickle=False,
    )

    require(
        matrix.dtype == np.float64,
        "유사도 행렬 자료형 불일치"
    )

    validation = validate_similarity(
        matrix,
        len(rows),
    )

    require(
        validation["passed"],
        "유사도 행렬 무결성 검증 실패"
    )

    metadata = {
        "run_id": run_id,
        "model_id": summary["model_id"],
        "source_data_sha256": source_hash,
        "candidate_audit_sha256": audit_hash,
        "similarity_summary_sha256": sha256(summary_path),
        "similarity_matrix_sha256": sha256(matrix_path),
        "artifact_index_sha256": sha256(index_path),
    }

    return (
        rows,
        matrix,
        candidate_indices,
        metadata,
    )


# 3. 유사도 보정 행렬 생성

def prepare_similarity_matrices(matrix):

    pair_indices = np.triu_indices(
        matrix.shape[0],
        k=1,
    )

    all_pairs = matrix[pair_indices]

    baseline = float(
        np.median(all_pairs)
    )

    high_similarity_threshold = float(
        np.percentile(all_pairs, 95)
    )

    require(
        baseline < 1.0,
        "유사도 보정 기준 설정 불가"
    )

    # Facility Location에서 사용할 비음수 유사도

    raw = np.clip(
        matrix,
        0.0,
        1.0,
    )

    adjusted = np.clip(
        (matrix - baseline) / (1.0 - baseline),
        0.0,
        1.0,
    )

    require(
        bool(np.isfinite(adjusted).all()),
        "보정 유사도 유한성 검증 실패"
    )

    require(
        bool(
            np.allclose(
                np.diag(adjusted),
                1.0,
                atol=TOLERANCE,
                rtol=0,
            )
        ),
        "보정 유사도 대각선 검증 실패"
    )

    return (
        raw,
        adjusted,
        baseline,
        high_similarity_threshold,
    )


# 4. 분석 대상 범위별 균등 가중치

def build_uniform_weights(
    document_count,
    candidate_indices,
    scope,
):

    weights = np.zeros(
        document_count,
        dtype=np.float64,
    )

    if scope == "ALL":

        weights[:] = 1.0 / document_count

    elif scope == "ELIGIBLE":

        weights[candidate_indices] = (
            1.0 / len(candidate_indices)
        )

    else:

        raise ValueError(
            f"지원하지 않는 분석 범위: {scope}"
        )

    require(
        bool(np.isfinite(weights).all())
        and bool(np.all(weights >= 0))
        and np.isclose(weights.sum(), 1.0),
        "분석 가중치 검증 실패"
    )

    return weights


# 5. Facility Location 목적함수

def facility_objective(
    similarity,
    selected_indices,
    weights,
):

    if not selected_indices:
        return 0.0

    best_similarity = similarity[
        :, selected_indices
    ].max(axis=1)

    return float(
        np.dot(weights, best_similarity)
    )


# 6. Greedy Facility Location

def greedy_facility_location(
    similarity,
    candidate_indices,
    rows,
    weights,
    k,
):

    candidates = sorted(
        candidate_indices,
        key=lambda index: rows[index]["id"],
    )

    candidate_matrix = similarity[:, candidates]

    selected = []
    used_names = set()
    steps = []

    current_best = np.zeros(
        len(rows),
        dtype=np.float64,
    )

    previous_objective = 0.0

    for step in range(1, k + 1):

        # 후보 하나를 추가했을 때 각 유물이 얻는 개선량

        improvements = np.maximum(
            candidate_matrix - current_best[:, None],
            0.0,
        )

        # 각 후보의 전체 한계효용

        gains = weights @ improvements

        # 이미 선정된 이름과 동일한 후보 제거

        for position, candidate_index in enumerate(
            candidates
        ):

            name = rows[candidate_index]["normalized_name"]

            if name in used_names:
                gains[position] = -np.inf

        best_gain = float(
            np.max(gains)
        )

        require(
            np.isfinite(best_gain),
            "선정 가능한 후보 부족"
        )

        # 후보가 ID 순으로 정렬되어 있으므로
        # 한계효용 동점 시 ID가 작은 후보를 선택

        best_positions = np.flatnonzero(
            np.isclose(
                gains,
                best_gain,
                atol=1e-12,
                rtol=0,
            )
        )

        best_position = int(best_positions[0])

        selected_index = candidates[best_position]

        selected.append(selected_index)

        used_names.add(
            rows[selected_index]["normalized_name"]
        )

        current_best = np.maximum(
            current_best,
            similarity[:, selected_index],
        )

        current_objective = float(
            np.dot(weights, current_best)
        )

        marginal_gain = (
            current_objective - previous_objective
        )

        require(
            marginal_gain >= -TOLERANCE,
            "목적함수 감소 감지"
        )

        require(
            abs(
                marginal_gain
                - float(gains[best_position])
            ) <= TOLERANCE,
            "한계효용 계산 불일치"
        )

        steps.append({
            "selection_order": step,
            "artifact_id": rows[selected_index]["id"],
            "name": rows[selected_index]["name"],
            "objective_value": current_objective,
            "marginal_gain": marginal_gain,
        })

        previous_objective = current_objective

    require(
        np.isclose(
            previous_objective,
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

    return selected, steps


# 7. 무작위 대표 유물 선정

def generate_random_selections(
    rows,
    candidate_indices,
    k,
    repeat,
    seed,
):

    groups = defaultdict(list)

    for index in candidate_indices:

        groups[
            rows[index]["normalized_name"]
        ].append(index)

    names = sorted(groups)

    require(
        len(names) >= k,
        "무작위 선정에 필요한 고유 유물명 부족"
    )

    # 데이터 원본 순서에 따른 난수 결과 변경 방지

    for name in names:

        groups[name].sort(
            key=lambda index: rows[index]["id"]
        )

    rng = random.Random(seed)

    selections = []

    for _ in range(repeat):

        selected_names = rng.sample(
            names,
            k,
        )

        selected = [
            rng.choice(groups[name])
            for name in selected_names
        ]

        selections.append(selected)

    return selections


# 8. 대표 유물 집합 무결성 검증

def validate_selection(
    selected,
    rows,
    candidate_indices,
    k,
):

    candidate_set = set(candidate_indices)

    selected_ids = [
        rows[index]["id"]
        for index in selected
    ]

    selected_names = [
        rows[index]["normalized_name"]
        for index in selected
    ]

    validation = {
        "selected_count": len(selected),
        "unique_id_count": len(set(selected_ids)),
        "unique_name_count": len(set(selected_names)),
        "eligibility_passed": all(
            index in candidate_set
            for index in selected
        ),
        "match_count": len(selected) - 1,
    }

    validation["passed"] = (
        validation["selected_count"] == k
        and validation["unique_id_count"] == k
        and validation["unique_name_count"] == k
        and validation["eligibility_passed"]
        and validation["match_count"] == k - 1
    )

    require(
        validation["passed"],
        "대표 유물 집합 검증 실패"
    )

    return validation


# 9. 대표성과 다양성 지표 계산

def evaluate_selection(
    selected,
    rows,
    matrix,
    adjusted,
    candidate_indices,
    threshold,
):

    # 각각의 유물이 대표 유물 중
    # 가장 유사한 유물과 갖는 유사도

    best_raw = matrix[:, selected].max(axis=1)

    best_adjusted = adjusted[
        :, selected
    ].max(axis=1)

    candidate_best_raw = best_raw[
        candidate_indices
    ]

    candidate_best_adjusted = best_adjusted[
        candidate_indices
    ]

    # 선정된 대표 유물들끼리의 유사도

    selected_matrix = matrix[
        np.ix_(selected, selected)
    ]

    pair_indices = np.triu_indices(
        len(selected),
        k=1,
    )

    selected_pairs = selected_matrix[
        pair_indices
    ]

    require(
        len(selected_pairs)
        == len(selected) * (len(selected) - 1) // 2,
        "대표 유물 쌍 수 불일치"
    )

    selected_rows = [
        rows[index]
        for index in selected
    ]

    # 시대미상, 기타 등은 전처리 단계에서
    # 유효 문맥으로 인정한 경우에만 다양성에 반영

    known_eras = {
        row["era"]
        for row in selected_rows
        if row["era"]
        and "era" in row.get("context_fields", [])
    }

    known_materials = {
        row["material"]
        for row in selected_rows
        if row["material"]
        and "material" in row.get("context_fields", [])
    }

    known_purposes = {
        row["purpose"]
        for row in selected_rows
        if row["purpose"]
        and "purpose" in row.get("context_fields", [])
    }

    material_counts = defaultdict(int)

    for row in selected_rows:
        material_counts[row["material"]] += 1

    return {
        "raw_all_coverage": float(
            np.mean(best_raw)
        ),

        "raw_eligible_coverage": float(
            np.mean(candidate_best_raw)
        ),

        "adjusted_all_coverage": float(
            np.mean(best_adjusted)
        ),

        "adjusted_eligible_coverage": float(
            np.mean(candidate_best_adjusted)
        ),

        "high_similarity_all_ratio": float(
            np.mean(best_raw >= threshold)
        ),

        "high_similarity_eligible_ratio": float(
            np.mean(candidate_best_raw >= threshold)
        ),

        "minimum_all_coverage": float(
            np.min(best_raw)
        ),

        "minimum_eligible_coverage": float(
            np.min(candidate_best_raw)
        ),

        "pairwise_diversity": float(
            np.mean(1.0 - selected_pairs)
        ),

        "maximum_pairwise_similarity": float(
            np.max(selected_pairs)
        ),

        "material_count": len(known_materials),

        "era_count": len(known_eras),

        "purpose_count": len(known_purposes),

        "max_same_material_count": max(
            material_counts.values()
        ),
    }


# 10. 무작위 선정 성능 비교

def evaluate_random_baseline(
    selections,
    rows,
    matrix,
    adjusted,
    candidate_indices,
    threshold,
    similarity,
    weights,
):

    records = []

    for repeat, selected in enumerate(
        selections,
        start=1,
    ):

        validate_selection(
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

        metrics = evaluate_selection(
            selected,
            rows,
            matrix,
            adjusted,
            candidate_indices,
            threshold,
        )

        records.append({
            "repeat": repeat,
            "selected_ids": "|".join(
                rows[index]["id"]
                for index in selected
            ),
            "objective_value": objective,
            **metrics,
        })

    objectives = np.array(
        [
            row["objective_value"]
            for row in records
        ],
        dtype=np.float64,
    )

    statistics = {
        "repeat_count": len(records),

        "objective_mean": float(
            np.mean(objectives)
        ),

        "objective_std": float(
            np.std(objectives)
        ),

        "objective_min": float(
            np.min(objectives)
        ),

        "objective_max": float(
            np.max(objectives)
        ),

        "objective_percentile_95": float(
            np.percentile(objectives, 95)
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
    }

    return records, statistics


# 11. 전체 실험 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 Facility Location 대표 유물 선정")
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
        baseline,
        threshold,
    ) = prepare_similarity_matrices(matrix)

    print(f"선정 모델: {metadata['model_id']}")
    print(f"전체 분석 유물: {len(rows)}")
    print(f"참가 가능 유물: {len(candidate_indices)}")
    print(f"대표 유물 선정 개수: {K}")
    print(f"필요 월드컵 선택 횟수: {K - 1}")
    print(f"유사도 보정 중앙값: {baseline:.6f}")
    print(f"상위 5% 유사도 기준: {threshold:.6f}")
    print(f"무작위 반복 실험: {RANDOM_REPEAT}")
    print("입력 데이터 검증: PASS")

    random_selections = generate_random_selections(
        rows,
        candidate_indices,
        K,
        RANDOM_REPEAT,
        SEED,
    )

    comparison_records = []
    selected_records = []
    step_records = []
    random_records = []
    experiment_results = []

    for experiment_id, scope, mode in EXPERIMENTS:

        print("\n" + "-" * 65)
        print(f"[{experiment_id}]")
        print("-" * 65)

        weights = build_uniform_weights(
            len(rows),
            candidate_indices,
            scope,
        )

        similarity = (
            raw if mode == "RAW" else adjusted
        )

        selected, steps = greedy_facility_location(
            similarity,
            candidate_indices,
            rows,
            weights,
            K,
        )

        selection_validation = validate_selection(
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

        metrics = evaluate_selection(
            selected,
            rows,
            matrix,
            adjusted,
            candidate_indices,
            threshold,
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

        improvement = (
            objective
            - random_stats["objective_mean"]
        )

        random_win_ratio = float(
            np.mean([
                objective
                > row["objective_value"] + TOLERANCE
                for row in random_rows
            ])
        )

        comparison = {
            "experiment_id": experiment_id,
            "demand_scope": scope,
            "similarity_mode": mode,
            "selected_k": K,

            "demand_count": int(
                np.count_nonzero(weights)
            ),

            "candidate_count": len(candidate_indices),

            "objective_value": objective,

            **metrics,

            "random_objective_mean": (
                random_stats["objective_mean"]
            ),

            "random_objective_percentile_95": (
                random_stats["objective_percentile_95"]
            ),

            "random_objective_max": (
                random_stats["objective_max"]
            ),

            "random_improvement": improvement,

            "random_win_ratio": random_win_ratio,

            "random_mean_pairwise_diversity": (
                random_stats["mean_pairwise_diversity"]
            ),

            "passed": selection_validation["passed"],
        }

        comparison_records.append(comparison)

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
            })

            print(
                f"{order:>2}. {row['name']} | "
                f"{row['era']} | "
                f"{row['material']} | "
                f"gain={steps[order - 1]['marginal_gain']:.6f}"
            )

        for step in steps:

            step_records.append({
                "experiment_id": experiment_id,
                **step,
            })

        for record in random_rows:

            random_records.append({
                "experiment_id": experiment_id,
                **record,
            })

        experiment_results.append({
            **comparison,
            "weight_sum": float(weights.sum()),
            "random_baseline": random_stats,
            "selection_validation": selection_validation,
            "selected_ids": [
                rows[index]["id"]
                for index in selected
            ],
        })

        print("\n[대표성 및 다양성]")

        for key, value in metrics.items():

            if isinstance(value, float):
                print(f"{key}: {value:.6f}")

            else:
                print(f"{key}: {value}")

        print("\n[무작위 선정 비교]")
        print(f"목적함수: {objective:.6f}")

        print(
            "무작위 평균: "
            f"{random_stats['objective_mean']:.6f}"
        )

        print(
            "무작위 상위 5% 기준: "
            f"{random_stats['objective_percentile_95']:.6f}"
        )

        print(f"평균 대비 개선량: {improvement:.6f}")
        print(f"무작위 선정 승률: {random_win_ratio:.2%}")
        print("대표 유물 선정 검증: PASS")

    # 12. 최종 검증

    validation = {
        "expected_experiment_count": len(EXPERIMENTS),

        "actual_experiment_count": (
            len(comparison_records)
        ),

        "expected_selected_count": (
            len(EXPERIMENTS) * K
        ),

        "actual_selected_count": len(selected_records),

        "expected_step_count": (
            len(EXPERIMENTS) * K
        ),

        "actual_step_count": len(step_records),

        "expected_random_count": (
            len(EXPERIMENTS) * RANDOM_REPEAT
        ),

        "actual_random_count": len(random_records),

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

        and validation["all_experiments_passed"]
    )

    require(
        validation["passed"],
        "전체 대표 유물 선정 실험 검증 실패"
    )

    # 13. 결과 저장

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {
        "facility_location_baseline_comparison_500.csv": (
            comparison_records
        ),

        "facility_location_baseline_selected_500.csv": (
            selected_records
        ),

        "facility_location_baseline_steps_500.csv": (
            step_records
        ),

        "facility_location_baseline_random_500.csv": (
            random_records
        ),
    }

    output_hashes = {}

    for filename, records in outputs.items():

        output_path = RESULT_DIR / filename

        save_csv(
            output_path,
            records,
            list(records[0].keys()),
        )

        output_hashes[filename] = sha256(
            output_path
        )

    summary = {
        **metadata,

        "target_count": len(rows),

        "candidate_count": len(candidate_indices),

        "candidate_unique_name_count": len({
            rows[index]["normalized_name"]
            for index in candidate_indices
        }),

        "selected_k": K,

        "worldcup_match_count": K - 1,

        "random_seed": SEED,

        "random_repeat": RANDOM_REPEAT,

        "selection_algorithm": "Greedy Facility Location",

        "candidate_scope": "ELIGIBLE",

        "candidate_name_policy": (
            "unique normalized names"
        ),

        "demand_weight_policy": "UNIFORM",

        "raw_policy": "clip cosine similarity to [0, 1]",

        "adjustment_baseline": baseline,

        "adjustment_method": (
            "clip((similarity - baseline)"
            " / (1 - baseline), 0, 1)"
        ),

        "high_similarity_threshold": threshold,

        "high_similarity_threshold_policy": (
            "95th percentile of ALL unique artifact pairs"
        ),

        "random_sampling_policy": (
            "uniform unique-name sampling without replacement,"
            " one uniformly sampled artifact per name;"
            " identical random sets across experiments"
        ),

        "experiments": experiment_results,

        "validation": validation,

        "output_sha256": output_hashes,

        "overall_passed": validation["passed"],
    }

    summary_path = (
        RESULT_DIR
        / "facility_location_baseline_summary_500.json"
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
    print("대표 유물 선정 실험 비교")
    print("=" * 65)

    for row in comparison_records:

        print(
            f"{row['experiment_id']:<20} "
            f"objective={row['objective_value']:.6f} | "
            f"coverage={row['raw_all_coverage']:.6f} | "
            f"diversity={row['pairwise_diversity']:.6f} | "
            f"material={row['material_count']} | "
            f"era={row['era_count']}"
        )

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[파일 저장 완료]")

    for filename in outputs:
        print(filename)

    print(summary_path.name)

    print("\n최종 대표 유물 선정 실험 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()