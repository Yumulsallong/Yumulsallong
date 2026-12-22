import csv
import json
import hashlib

from pathlib import Path

from analyze_pilot_keywords_v2 import (
    read_csv,
    sha256
)

from select_pilot_representatives_v2 import (
    load_similarity_data,
    prepare_similarity_matrices,
    facility_objective,
    evaluate_selection,
    validate_selection
)

from select_pilot_weighted_representatives_v2 import (
    build_name_weights
)

from select_pilot_constrained_representatives_v2 import (
    build_constraint_groups,
    validate_constraints
)

from evaluate_pilot_representatives_v2 import (
    check_service_requirements
)

from prepare_pilot_final_review_v2 import (
    validate_previous_results,
    build_review_records,
    FIXED_FIELDS,
    CSV_FIELDS,
    REVIEW_PATH,
    DECISION_PATH,
    STABILITY_PATH
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "v2"
    / "final_review"
)

CONFIG_DIR = BASE_DIR / "config" / "v2"

TARGET = 500
K = 8

SHORTLIST_SIZE = 3

TOLERANCE = 1e-6

RANKING_PATH = (
    RESULT_DIR
    / "replacement_ranking_500.csv"
)

SUMMARY_PATH = (
    RESULT_DIR
    / "replacement_selection_summary_500.json"
)

REPLACEMENT_REVIEW_PATH = (
    CONFIG_DIR
    / "worldcup_replacement_review_500.csv"
)

CHECK_FIELDS = [
    "identity_check",
    "image_check",
    "visual_check",
    "usage_check"
]

REPLACEMENT_CSV_FIELDS = [
    "replacement_rank"
] + CSV_FIELDS


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 수동 검토 결과 검증

def validate_manual_review(
    run_id,
    rows,
    decision
):

    require(
        REVIEW_PATH.exists(),
        "최종 수동 검토 파일이 존재하지 않습니다."
    )

    expected_records = build_review_records(
        run_id,
        rows,
        decision
    )

    actual_records = read_csv(REVIEW_PATH)

    require(
        len(actual_records) == K,
        "수동 검토 대상 개수 불일치"
    )

    actual_map = {
        record["artifact_id"]: record
        for record in actual_records
    }

    require(
        len(actual_map) == K,
        "수동 검토 파일에 중복 ID 존재"
    )

    approved = []
    rejected = []
    pending = []

    for expected in expected_records:

        artifact_id = expected["artifact_id"]

        require(
            artifact_id in actual_map,
            f"수동 검토 대상 누락: {artifact_id}"
        )

        actual = actual_map[artifact_id]

        # 원본 유물 정보 변경 여부 검증
        for field in FIXED_FIELDS:

            require(
                str(actual[field]) == str(expected[field]),
                f"원본 필드 변경: {artifact_id} / {field}"
            )

        decision_value = actual["decision"].strip().upper()

        checks = [
            actual[field].strip().upper()
            for field in CHECK_FIELDS
        ]

        require(
            all(
                check in {"PASS", "FAIL", "U"}
                for check in checks
            ),
            f"잘못된 검토 값: {artifact_id}"
        )

        require(
            decision_value in {
                "APPROVE",
                "REJECT",
                "REVIEW"
            },
            f"잘못된 최종 판정: {artifact_id}"
        )

        require(
            bool(actual["reason"].strip()),
            f"판정 근거 누락: {artifact_id}"
        )

        if decision_value == "APPROVE":

            require(
                all(check == "PASS" for check in checks),
                f"승인 판정과 개별 검토 결과 불일치: {artifact_id}"
            )

            require(
                bool(actual["display_name"].strip()),
                f"표시명 누락: {artifact_id}"
            )

            require(
                bool(actual["source_page"].strip()),
                f"출처 페이지 누락: {artifact_id}"
            )

            approved.append(actual)

        elif decision_value == "REJECT":

            require(
                "FAIL" in checks,
                f"제외 판정에 FAIL 사유가 없음: {artifact_id}"
            )

            rejected.append(actual)

        else:
            pending.append(actual)

    require(
        len(pending) == 0,
        "아직 검토가 완료되지 않은 기존 선정 유물이 있습니다."
    )

    require(
        len(approved) == K - 1,
        "승인 유물이 7개가 아닙니다."
    )

    require(
        len(rejected) == 1,
        "이번 대체 선정은 제외 유물 1개를 대상으로 합니다."
    )

    return approved, rejected[0]


# 3. 선정 구성 확인

def validate_configuration(decision):

    configuration = decision["selected_configuration"]

    require(
        decision["model_id"] == "E_C",
        "선정 모델이 E_C가 아닙니다."
    )

    require(
        configuration["demand_scope"] == "ALL",
        "수요 집합 설정 불일치"
    )

    require(
        configuration["similarity_mode"] == "ADJUSTED",
        "유사도 보정 방식 불일치"
    )

    require(
        configuration["weight_policy"] == "INVERSE",
        "가중치 설정 불일치"
    )

    require(
        configuration["constraint_id"] == "C3",
        "다양성 제약 설정 불일치"
    )

    constraint = configuration["constraint"]

    require(
        constraint["max_material"] == 1
        and constraint["max_era"] == 2,
        "기존 다양성 제약 조건 불일치"
    )

    return configuration, constraint


# 4. 대체 후보 평가

def rank_replacement_candidates(
    rows,
    matrix,
    adjusted,
    candidate_indices,
    original_selection,
    approved_indices,
    rejected_index,
    weights,
    eligible_weights,
    material_groups,
    era_groups,
    constraint,
    threshold
):

    candidate_index_set = {
        int(index)
        for index in candidate_indices
    }

    approved_index_set = set(approved_indices)

    require(
        approved_index_set.issubset(candidate_index_set),
        "승인 유물 중 참가 불가능 유물이 존재합니다."
    )

    # 제외 유물과 같은 재질을 가진 후보만 탐색
    target_material_group = material_groups[
        rejected_index
    ]

    target_material = rows[rejected_index]["material"]

    approved_names = {
        rows[index]["normalized_name"]
        for index in approved_indices
    }

    base_objective = float(
        facility_objective(
            adjusted,
            approved_indices,
            weights
        )
    )

    original_objective = float(
        facility_objective(
            adjusted,
            original_selection,
            weights
        )
    )

    original_eligible_objective = float(
        facility_objective(
            adjusted,
            original_selection,
            eligible_weights
        )
    )

    records = []

    exclusion_counts = {
        "original_approved": 0,
        "rejected_artifact": 0,
        "different_material": 0,
        "duplicate_name": 0,
        "selection_validation_failed": 0,
        "constraint_validation_failed": 0,
        "service_requirement_failed": 0
    }

    for candidate_index in candidate_indices:

        candidate_index = int(candidate_index)

        candidate = rows[candidate_index]

        if candidate_index in approved_index_set:

            exclusion_counts["original_approved"] += 1
            continue

        if candidate_index == rejected_index:

            exclusion_counts["rejected_artifact"] += 1
            continue

        if (
            material_groups[candidate_index]
            != target_material_group
        ):

            exclusion_counts["different_material"] += 1
            continue

        if candidate["normalized_name"] in approved_names:

            exclusion_counts["duplicate_name"] += 1
            continue

        # 기존 선정 순서 중 제외된 유물이 있던 자리에 삽입
        trial_selection = [
            candidate_index
            if index == rejected_index
            else index
            for index in original_selection
        ]

        selection_validation = validate_selection(
            trial_selection,
            rows,
            candidate_indices,
            K
        )

        if not selection_validation["passed"]:

            exclusion_counts[
                "selection_validation_failed"
            ] += 1

            continue

        try:

            constraint_validation = validate_constraints(
                trial_selection,
                material_groups,
                era_groups,
                constraint
            )

        except ValueError as error:

            if str(error) != "재질 또는 시대 제약 조건 위반":
                raise

            exclusion_counts[
                "constraint_validation_failed"
            ] += 1

            continue

        if not constraint_validation["passed"]:

            exclusion_counts[
                "constraint_validation_failed"
            ] += 1

            continue

        metrics = evaluate_selection(
            trial_selection,
            rows,
            matrix,
            adjusted,
            candidate_indices,
            threshold
        )

        service_validation = check_service_requirements(
            metrics,
            constraint_validation
        )

        if not service_validation["passed"]:

            exclusion_counts[
                "service_requirement_failed"
            ] += 1

            continue

        objective = float(
            facility_objective(
                adjusted,
                trial_selection,
                weights
            )
        )

        eligible_objective = float(
            facility_objective(
                adjusted,
                trial_selection,
                eligible_weights
            )
        )

        marginal_gain = objective - base_objective

        require(
            marginal_gain >= -TOLERANCE,
            "대표 유물 추가 후 목적함수 감소 발생"
        )

        record = {
            "row_index": candidate_index,
            "artifact_id": candidate["id"],
            "name": candidate["name"],
            "normalized_name": candidate["normalized_name"],
            "era": candidate.get("era", "") or "",
            "material": candidate.get("material", "") or "",
            "purpose": candidate.get("purpose", "") or "",
            "museum": candidate.get("museum", "") or "",

            "base_objective": base_objective,
            "objective_value": objective,
            "marginal_gain": marginal_gain,

            "original_objective": original_objective,

            "objective_delta_from_original":
                objective - original_objective,

            "objective_retention":
                objective / original_objective
                if original_objective > 0
                else 0.0,

            "adjusted_all_inverse_coverage":
                objective,

            "adjusted_eligible_inverse_coverage":
                eligible_objective,

            "eligible_coverage_delta_from_original":
                eligible_objective
                - original_eligible_objective,

            "raw_all_coverage":
                float(metrics["raw_all_coverage"]),

            "raw_eligible_coverage":
                float(metrics["raw_eligible_coverage"]),

            "pairwise_diversity":
                float(metrics["pairwise_diversity"]),

            "material_count":
                int(metrics["material_count"]),

            "era_count":
                int(metrics["era_count"]),

            "passed": True
        }

        records.append(record)

    # 증가량 내림차순 / 동점이면 유물 ID 오름차순
    records.sort(
        key=lambda record: (
            -record["marginal_gain"],
            record["artifact_id"]
        )
    )

    ranked = [
        {
            "replacement_rank": rank,
            **record
        }
        for rank, record in enumerate(
            records,
            start=1
        )
    ]

    require(
        len(ranked)
        + sum(exclusion_counts.values())
        == len(candidate_indices),
        "대체 후보 평가 건수 불일치"
    )

    require(
        bool(ranked),
        "기존 재질 및 시대 제약을 충족하는 대체 후보가 없습니다. "
        "자동으로 제약 조건을 완화하지 않습니다."
    )

    return ranked, {
        "target_material": target_material,
        "target_material_group": str(
            target_material_group
        ),
        "base_objective": base_objective,
        "original_objective": original_objective,
        "original_eligible_objective":
            original_eligible_objective,
        "exclusion_counts": exclusion_counts
    }


# 5. 고유 유물명 기준 상위 후보 구성

def create_shortlist(ranked):

    shortlist = []
    used_names = set()

    for record in ranked:

        name = record["normalized_name"]

        if name in used_names:
            continue

        used_names.add(name)

        shortlist.append(record)

        if len(shortlist) == SHORTLIST_SIZE:
            break

    return shortlist


# 6. 대체 유물 수동 검토 파일 구성

def build_replacement_review_records(
    run_id,
    rows,
    rejected_record,
    shortlist
):

    review_records = []

    for candidate in shortlist:

        artifact = rows[
            candidate["row_index"]
        ]

        artifact_id = artifact["id"]

        record = {
            "replacement_rank":
                str(candidate["replacement_rank"]),

            "run_id": run_id,

            "selection_order":
                str(rejected_record["selection_order"]),

            "artifact_id": artifact_id,
            "original_name": artifact["name"],
            "era": artifact.get("era", "") or "",
            "material": artifact.get("material", "") or "",
            "purpose": artifact.get("purpose", "") or "",
            "museum": artifact.get("museum", "") or "",

            "description":
                artifact.get("description", "") or "",

            "display_name": artifact["name"],

            "identity_check": "U",
            "image_check": "U",
            "visual_check": "U",
            "usage_check": "U",

            "source_page":
                "https://emuseum.go.kr/detail?relicId="
                + artifact_id,

            "decision": "REVIEW",

            "reason":
                "대체 유물의 정보 및 이미지와 이용 조건 확인 필요"
        }

        review_records.append(record)

    return review_records


# 7. CSV 저장

def save_csv(path, records, fields):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)


def save_replacement_review(records):

    fixed_fields = [
        "replacement_rank"
    ] + FIXED_FIELDS

    if REPLACEMENT_REVIEW_PATH.exists():

        existing = read_csv(
            REPLACEMENT_REVIEW_PATH
        )

        require(
            len(existing) == len(records),
            "기존 대체 검토 대상 개수 불일치"
        )

        for old, new in zip(
            existing,
            records
        ):

            for field in fixed_fields:

                require(
                    str(old[field]) == str(new[field]),
                    f"기존 대체 검토 대상 변경: {field}"
                )

        print("기존 대체 유물 수동 검토 파일 유지")

        return

    save_csv(
        REPLACEMENT_REVIEW_PATH,
        records,
        REPLACEMENT_CSV_FIELDS
    )


# 8. 검토 대상 메타데이터 해시

def calculate_review_metadata_hash(records):

    fixed_fields = [
        "replacement_rank"
    ] + FIXED_FIELDS

    fixed_records = [
        {
            field: str(record[field])
            for field in fixed_fields
        }
        for record in records
    ]

    data = json.dumps(
        fixed_records,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        data.encode("utf-8")
    ).hexdigest()


# 9. 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 수동 검토 기반 대체 유물 선정")
    print("=" * 65)

    (
        rows,
        matrix,
        candidate_indices,
        metadata
    ) = load_similarity_data()

    run_id = metadata["run_id"]

    require(
        len(rows) == TARGET,
        "전체 표본 건수 불일치"
    )

    decision, stability = validate_previous_results(
        run_id,
        rows,
        metadata["source_data_sha256"],
        metadata["candidate_audit_sha256"]
    )

    # 기존 선정 결과와 유사도 행렬 연결 검증
    for field in [
        "model_id",
        "similarity_matrix_sha256",
        "artifact_index_sha256",
        "similarity_summary_sha256"
    ]:

        require(
            decision[field] == metadata[field],
            f"기존 선정 결과와 유사도 데이터 불일치: {field}"
        )

    print("기존 선정 및 표본 안정성 검증: PASS")

    configuration, constraint = (
        validate_configuration(decision)
    )

    approved, rejected = validate_manual_review(
        run_id,
        rows,
        decision
    )

    print("수동 검토 결과 무결성 검증: PASS")

    row_map = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    require(
        len(row_map) == TARGET,
        "전체 유물 ID 중복"
    )

    original_selection = [
        row_map[artifact_id]
        for artifact_id in decision["selected_ids"]
    ]

    approved_indices = [
        row_map[record["artifact_id"]]
        for record in approved
    ]

    rejected_index = row_map[
        rejected["artifact_id"]
    ]

    require(
        set(approved_indices)
        | {rejected_index}
        == set(original_selection),
        "기존 선정 유물과 수동 검토 대상 불일치"
    )

    print()
    print("[기존 수동 검토 결과]")
    print(f"승인: {len(approved_indices)}건")
    print(f'제외: {rejected["original_name"]}')
    print(f'대체 대상 재질: {rejected["material"]}')

    # 기존 유사도 보정 방식 재사용
    (
        raw,
        adjusted,
        baseline,
        threshold
    ) = prepare_similarity_matrices(matrix)

    # 기존 전체 유물 역빈도 가중치 재사용
    (
        weights,
        _,
        _
    ) = build_name_weights(
        rows,
        candidate_indices,
        "ALL",
        "INVERSE"
    )

    # 참가 후보 대표성 비교를 위한 별도 가중치
    (
        eligible_weights,
        _,
        _
    ) = build_name_weights(
        rows,
        candidate_indices,
        "ELIGIBLE",
        "INVERSE"
    )

    material_groups, era_groups = (
        build_constraint_groups(rows)
    )

    initial_objective = float(
        facility_objective(
            adjusted,
            original_selection,
            weights
        )
    )

    expected_objective = float(
        decision["selected_metrics"][
            "adjusted_all_inverse_coverage"
        ]
    )

    require(
        abs(
            initial_objective
            - expected_objective
        ) <= TOLERANCE,
        "기존 대표 유물 목적함수 재현 실패"
    )

    print("기존 대표 유물 목적함수 재현: PASS")

    ranked, ranking_info = rank_replacement_candidates(
        rows,
        raw,
        adjusted,
        candidate_indices,
        original_selection,
        approved_indices,
        rejected_index,
        weights,
        eligible_weights,
        material_groups,
        era_groups,
        constraint,
        threshold
    )

    shortlist = create_shortlist(ranked)

    replacement_review = (
        build_replacement_review_records(
            run_id,
            rows,
            rejected,
            shortlist
        )
    )

    primary = ranked[0]

    proposed_selection = [
        primary["row_index"]
        if index == rejected_index
        else index
        for index in original_selection
    ]

    selection_validation = validate_selection(
        proposed_selection,
        rows,
        candidate_indices,
        K
    )

    constraint_validation = validate_constraints(
        proposed_selection,
        material_groups,
        era_groups,
        constraint
    )

    proposed_metrics = evaluate_selection(
        proposed_selection,
        rows,
        raw,
        adjusted,
        candidate_indices,
        threshold
    )

    service_validation = check_service_requirements(
        proposed_metrics,
        constraint_validation
    )

    approved_preserved = set(
        approved_indices
    ).issubset(proposed_selection)

    rejected_removed = (
        rejected_index not in proposed_selection
    )

    same_material_preserved = (
        material_groups[primary["row_index"]]
        == material_groups[rejected_index]
    )

    ranking_order_passed = all(
        ranked[index]["marginal_gain"]
        >= ranked[index + 1]["marginal_gain"]
        for index in range(len(ranked) - 1)
    )

    validation = {
        "previous_results_passed": True,
        "manual_review_passed": True,
        "original_objective_replay_passed": True,
        "approved_preserved": approved_preserved,
        "rejected_removed": rejected_removed,
        "same_material_preserved": same_material_preserved,
        "ranking_order_passed": ranking_order_passed,

        "selected_count_passed":
            len(proposed_selection) == K,

        "selection_validation_passed":
            bool(selection_validation["passed"]),

        "constraint_validation_passed":
            bool(constraint_validation["passed"]),

        "service_requirement_passed":
            bool(service_validation["passed"]),

        "shortlist_unique_name_passed":
            len({
                record["normalized_name"]
                for record in shortlist
            }) == len(shortlist)
    }

    validation["passed"] = all(
        validation.values()
    )

    require(
        validation["passed"],
        "대체 유물 선정 최종 검증 실패"
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_replacement_review(
        replacement_review
    )

    save_csv(
        RANKING_PATH,
        ranked,
        list(ranked[0].keys())
    )

    summary = {
        **metadata,

        "target_count": TARGET,
        "candidate_count": len(candidate_indices),
        "selected_k": K,

        "worldcup_match_count": K - 1,

        "selected_configuration": configuration,

        "selection_decision_sha256":
            sha256(DECISION_PATH),

        "stability_summary_sha256":
            sha256(STABILITY_PATH),

        "original_review_sha256":
            sha256(REVIEW_PATH),

        "adjustment_baseline": float(baseline),

        "high_similarity_threshold":
            float(threshold),

        "approved_count": len(approved_indices),

        "approved_ids": [
            rows[index]["id"]
            for index in approved_indices
        ],

        "rejected_artifact": {
            "artifact_id": rejected["artifact_id"],
            "name": rejected["original_name"],
            "material": rejected["material"],
            "reason": rejected["reason"]
        },

        "replacement_policy":
            "Fixed approved artifacts; same material replacement; "
            "maximum marginal facility location gain",

        "original_selected_ids":
            decision["selected_ids"],

        "feasible_replacement_count":
            len(ranked),

        "shortlist_count":
            len(shortlist),

        "ranking_information":
            ranking_info,

        "primary_replacement":
            primary,

        "shortlist":
            shortlist,

        "proposed_selected_ids": [
            rows[index]["id"]
            for index in proposed_selection
        ],

        "proposed_selected_artifacts": [
            {
                "selection_order": order,
                "artifact_id": rows[index]["id"],
                "name": rows[index]["name"],
                "era": rows[index].get("era", ""),
                "material": rows[index]["material"]
            }
            for order, index in enumerate(
                proposed_selection,
                start=1
            )
        ],

        "replacement_review_metadata_sha256":
            calculate_review_metadata_hash(
                replacement_review
            ),

        "validation":
            validation,

        "pilot_stability_passed":
            stability["pilot_stability_passed"],

        "replacement_review_completed": False,
        "human_review_completed": False,
        "image_validation_completed": False,
        "production_finalized": False,

        "selection_status":
            "REPLACEMENT_REVIEW_PENDING",

        "output_sha256": {
            RANKING_PATH.name:
                sha256(RANKING_PATH)
        },

        "overall_passed": True
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )

    print()
    print("[대체 후보 탐색 결과]")
    print(f"전체 참가 가능 후보: {len(candidate_indices)}")
    print(f"조건 충족 대체 후보: {len(ranked)}")
    print(f"고유 유물명 검토 후보: {len(shortlist)}")

    print()
    print("[대체 후보 제외 사유]")

    for key, value in ranking_info[
        "exclusion_counts"
    ].items():

        print(f"{key}: {value}")

    print()
    print("[상위 대체 후보]")

    for candidate in shortlist:

        print(
            f'{candidate["replacement_rank"]}위 | '
            f'{candidate["name"]} | '
            f'{candidate["era"] or "(미상)"} | '
            f'{candidate["museum"]} | '
            f'증가량={candidate["marginal_gain"]:.6f}'
        )

    print()
    print("[대표성 비교]")

    print(
        "기존 대표 유물 8개: "
        f'{ranking_info["original_objective"]:.6f}'
    )

    print(
        "승인 유물 7개: "
        f'{ranking_info["base_objective"]:.6f}'
    )

    print(
        "대체 유물 포함 8개: "
        f'{primary["objective_value"]:.6f}'
    )

    print(
        "기존 대비 대표성 유지율: "
        f'{primary["objective_retention"] * 100:.2f}%'
    )

    print()
    print("[대체 후보 반영 예정 유물]")

    for order, index in enumerate(
        proposed_selection,
        start=1
    ):

        artifact = rows[index]

        status = (
            "REPLACEMENT_PENDING"
            if index == primary["row_index"]
            else "APPROVED"
        )

        print(
            f'{order}. {artifact["name"]} | '
            f'{artifact["material"]} | '
            f"{status}"
        )

    print()
    print("[최종 검증]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print()
    print("=" * 65)
    print("[파일 저장 완료]")
    print(RANKING_PATH.name)
    print(SUMMARY_PATH.name)
    print(REPLACEMENT_REVIEW_PATH.name)

    print()
    print("대체 유물 선정: PASS")
    print("대체 유물 이미지 및 수동 검토: PENDING")
    print("최종 월드컵 참가 유물 확정: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    main()