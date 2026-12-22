import json

from pathlib import Path
from urllib.parse import urlsplit, parse_qsl

from analyze_pilot_keywords_v2 import (
    read_json,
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
    REVIEW_PATH,
    DECISION_PATH,
    STABILITY_PATH
)

from select_pilot_replacement_v2 import (
    validate_manual_review,
    validate_configuration,
    calculate_review_metadata_hash,
    save_csv,
    CHECK_FIELDS,
    RANKING_PATH,
    REPLACEMENT_REVIEW_PATH,
    SUMMARY_PATH as REPLACEMENT_SUMMARY_PATH
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "v2"
    / "final_review"
)

TARGET = 500
K = 8

TOLERANCE = 1e-6

FINAL_CSV_PATH = (
    RESULT_DIR
    / "final_worldcup_artifacts_500.csv"
)

FINAL_SUMMARY_PATH = (
    RESULT_DIR
    / "final_worldcup_summary_500.json"
)

FINAL_FIELDS = [
    "run_id",
    "selection_order",
    "artifact_id",
    "original_name",
    "display_name",
    "normalized_name",
    "era",
    "material",
    "purpose",
    "museum",
    "source_page",
    "selection_origin",
    "replacement_rank",
    "identity_check",
    "image_check",
    "visual_check",
    "usage_check",
    "decision",
    "review_reason"
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 기존 대체 선정 결과 검증

def validate_replacement_summary(
    metadata,
    decision
):

    summary = read_json(
        REPLACEMENT_SUMMARY_PATH
    )

    require(
        summary["overall_passed"],
        "대체 유물 선정 검증 실패"
    )

    require(
        summary["validation"]["passed"],
        "대체 유물 선정 결과 무결성 검증 실패"
    )

    for field in [
        "run_id",
        "model_id",
        "source_data_sha256",
        "candidate_audit_sha256",
        "similarity_matrix_sha256",
        "artifact_index_sha256",
        "similarity_summary_sha256"
    ]:

        require(
            summary[field] == metadata[field],
            f"대체 선정 데이터 불일치: {field}"
        )

    require(
        summary["selected_configuration"]
        == decision["selected_configuration"],
        "기존 유물 선정 방식 불일치"
    )

    require(
        summary["selection_decision_sha256"]
        == sha256(DECISION_PATH),
        "기존 대표 유물 선정 결과 변경"
    )

    require(
        summary["stability_summary_sha256"]
        == sha256(STABILITY_PATH),
        "표본 안정성 검증 결과 변경"
    )

    require(
        summary["original_review_sha256"]
        == sha256(REVIEW_PATH),
        "최초 수동 검토 파일 변경"
    )

    require(
        summary["output_sha256"][RANKING_PATH.name]
        == sha256(RANKING_PATH),
        "대체 후보 순위 파일 변경"
    )

    require(
        summary["original_selected_ids"]
        == decision["selected_ids"],
        "최초 선정 유물 목록 불일치"
    )

    require(
        summary["selected_k"] == K,
        "월드컵 참가 유물 개수 불일치"
    )

    return summary


# 3. 출처 페이지 검증

def validate_source_page(record):

    source_page = record["source_page"].strip()

    parsed = urlsplit(source_page)

    require(
        parsed.scheme in {"http", "https"}
        and bool(parsed.hostname),
        "유효한 출처 페이지가 아닙니다."
    )

    require(
        not parsed.username
        and not parsed.password,
        "인증 정보가 포함된 URL은 사용할 수 없습니다."
    )

    sensitive_keys = {
        "servicekey",
        "service_key",
        "apikey",
        "api_key",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "password"
    }

    query_keys = {
        key.lower()
        for key, _ in parse_qsl(
            parsed.query,
            keep_blank_values=True
        )
    }

    require(
        not query_keys.intersection(
            sensitive_keys
        ),
        "인증키가 포함된 URL은 저장할 수 없습니다."
    )


# 4. 대체 후보 수동 검토 검증

def validate_replacement_review(summary):

    records = read_csv(
        REPLACEMENT_REVIEW_PATH
    )

    require(
        len(records) == summary["shortlist_count"],
        "대체 유물 검토 대상 개수 불일치"
    )

    require(
        calculate_review_metadata_hash(records)
        == summary["replacement_review_metadata_sha256"],
        "대체 검토 대상의 원본 정보 변경"
    )

    expected_candidates = {
        candidate["artifact_id"]:
            int(candidate["replacement_rank"])
        for candidate in summary["shortlist"]
    }

    actual_candidates = {
        record["artifact_id"]:
            int(record["replacement_rank"])
        for record in records
    }

    require(
        len(actual_candidates) == len(records),
        "대체 검토 대상 ID 중복"
    )

    require(
        actual_candidates == expected_candidates,
        "대체 후보 목록 또는 순위 불일치"
    )

    approved = []
    rejected = []
    pending = []

    for record in records:

        artifact_id = record["artifact_id"]

        decision_value = (
            record["decision"].strip().upper()
        )

        checks = [
            record[field].strip().upper()
            for field in CHECK_FIELDS
        ]

        require(
            all(
                value in {"PASS", "FAIL", "U"}
                for value in checks
            ),
            f"잘못된 검토 항목: {artifact_id}"
        )

        require(
            decision_value in {
                "APPROVE",
                "REJECT",
                "REVIEW"
            },
            f"잘못된 최종 판정: {artifact_id}"
        )

        if decision_value == "APPROVE":

            require(
                all(
                    value == "PASS"
                    for value in checks
                ),
                f"승인 유물의 세부 검토 미충족: {artifact_id}"
            )

            require(
                bool(record["display_name"].strip()),
                f"표시명 누락: {artifact_id}"
            )

            reason = record["reason"].strip()

            require(
                bool(reason),
                f"승인 근거 누락: {artifact_id}"
            )

            require(
                reason
                != "대체 유물의 정보 및 이미지와 이용 조건 확인 필요",
                f"초기 검토 사유가 수정되지 않음: {artifact_id}"
            )

            validate_source_page(record)

            approved.append(record)

        elif decision_value == "REJECT":

            require(
                "FAIL" in checks,
                f"제외 근거가 불명확함: {artifact_id}"
            )

            require(
                bool(record["reason"].strip()),
                f"제외 사유 누락: {artifact_id}"
            )

            rejected.append(record)

        else:

            pending.append(record)

    require(
        len(approved) == 1,
        "대체 후보 중 정확히 1개만 APPROVE로 설정해야 합니다."
    )

    return approved[0], rejected, pending


# 5. 최종 유물 목록 생성

def build_final_selection(
    rows,
    decision,
    original_approved,
    original_rejected,
    replacement
):

    row_map = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    require(
        len(row_map) == len(rows),
        "전체 유물 ID 중복"
    )

    approved_map = {
        record["artifact_id"]: record
        for record in original_approved
    }

    rejected_id = original_rejected["artifact_id"]
    replacement_id = replacement["artifact_id"]

    require(
        replacement_id in row_map,
        "대체 유물 원본 데이터 누락"
    )

    require(
        replacement_id not in decision["selected_ids"],
        "대체 유물과 기존 선정 유물 ID 중복"
    )

    require(
        int(replacement["selection_order"])
        == int(original_rejected["selection_order"]),
        "대체 유물 삽입 순서 불일치"
    )

    final_records = []
    final_indices = []

    for order, original_id in enumerate(
        decision["selected_ids"],
        start=1
    ):

        if original_id == rejected_id:

            review_record = replacement

            selection_origin = (
                "MANUAL_APPROVED_REPLACEMENT"
            )

            replacement_rank = int(
                replacement["replacement_rank"]
            )

        else:

            require(
                original_id in approved_map,
                "기존 승인 유물 목록 불일치"
            )

            review_record = approved_map[
                original_id
            ]

            selection_origin = (
                "ORIGINAL_APPROVED"
            )

            replacement_rank = ""

        artifact_id = review_record[
            "artifact_id"
        ]

        index = row_map[artifact_id]
        artifact = rows[index]

        validate_source_page(
            review_record
        )

        final_indices.append(index)

        final_records.append({
            "run_id": decision["run_id"],
            "selection_order": order,
            "artifact_id": artifact_id,

            "original_name": artifact["name"],

            "display_name":
                review_record["display_name"].strip(),

            "normalized_name":
                artifact["normalized_name"],

            "era": artifact.get("era", "") or "",
            "material": artifact.get("material", "") or "",
            "purpose": artifact.get("purpose", "") or "",
            "museum": artifact.get("museum", "") or "",

            "source_page":
                review_record["source_page"].strip(),

            "selection_origin":
                selection_origin,

            "replacement_rank":
                replacement_rank,

            "identity_check": "PASS",
            "image_check": "PASS",
            "visual_check": "PASS",
            "usage_check": "PASS",

            "decision": "APPROVE",

            "review_reason":
                review_record["reason"].strip()
        })

    return final_indices, final_records


# 6. 최종 대표성 계산

def calculate_final_metrics(
    rows,
    matrix,
    candidate_indices,
    original_indices,
    final_indices
):

    (
        raw,
        adjusted,
        baseline,
        threshold
    ) = prepare_similarity_matrices(matrix)

    all_weights, _, _ = build_name_weights(
        rows,
        candidate_indices,
        "ALL",
        "INVERSE"
    )

    eligible_weights, _, _ = build_name_weights(
        rows,
        candidate_indices,
        "ELIGIBLE",
        "INVERSE"
    )

    def calculate(indices):

        metrics = evaluate_selection(
            indices,
            rows,
            raw,
            adjusted,
            candidate_indices,
            threshold
        )

        return {
            "adjusted_all_inverse_coverage":
                float(
                    facility_objective(
                        adjusted,
                        indices,
                        all_weights
                    )
                ),

            "adjusted_eligible_inverse_coverage":
                float(
                    facility_objective(
                        adjusted,
                        indices,
                        eligible_weights
                    )
                ),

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

            "purpose_count":
                int(metrics["purpose_count"])
        }

    original_metrics = calculate(
        original_indices
    )

    final_metrics = calculate(
        final_indices
    )

    return (
        original_metrics,
        final_metrics,
        float(baseline),
        float(threshold)
    )


# 7. 대체 후보 성능 재현 검증

def validate_replacement_performance(
    replacement,
    final_metrics,
    original_metrics
):

    ranking = read_csv(
        RANKING_PATH
    )

    matching = [
        record
        for record in ranking
        if record["artifact_id"]
        == replacement["artifact_id"]
    ]

    require(
        len(matching) == 1,
        "승인된 대체 유물을 순위 파일에서 확인할 수 없습니다."
    )

    candidate = matching[0]

    require(
        int(candidate["replacement_rank"])
        == int(replacement["replacement_rank"]),
        "대체 유물 순위 불일치"
    )

    expected_objective = float(
        candidate["objective_value"]
    )

    actual_objective = final_metrics[
        "adjusted_all_inverse_coverage"
    ]

    require(
        abs(
            expected_objective
            - actual_objective
        ) <= TOLERANCE,
        "대체 유물 최종 목적함수 재현 실패"
    )

    require(
        abs(
            float(candidate["original_objective"])
            - original_metrics[
                "adjusted_all_inverse_coverage"
            ]
        ) <= TOLERANCE,
        "기존 목적함수 재현 실패"
    )

    return candidate


# 8. 메인 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 최종 월드컵 참가 유물 확정")
    print("=" * 65)

    (
        rows,
        matrix,
        candidate_indices,
        metadata
    ) = load_similarity_data()

    require(
        len(rows) == TARGET,
        "전체 표본 건수 불일치"
    )

    run_id = metadata["run_id"]

    decision, stability = validate_previous_results(
        run_id,
        rows,
        metadata["source_data_sha256"],
        metadata["candidate_audit_sha256"]
    )

    configuration, constraint = (
        validate_configuration(decision)
    )

    replacement_summary = (
        validate_replacement_summary(
            metadata,
            decision
        )
    )

    print("기존 선정 및 대체 후보 결과: PASS")

    original_approved, original_rejected = (
        validate_manual_review(
            run_id,
            rows,
            decision
        )
    )

    replacement, rejected, pending = (
        validate_replacement_review(
            replacement_summary
        )
    )

    print("최종 수동 검토 결과: PASS")

    print()
    print("[수동 검토 결과]")
    print(
        f"기존 승인 유물: "
        f"{len(original_approved)}건"
    )
    print(
        f'최초 제외 유물: '
        f'{original_rejected["original_name"]}'
    )
    print(
        f'최종 대체 유물: '
        f'{replacement["original_name"]}'
    )
    print(
        f'대체 후보 순위: '
        f'{replacement["replacement_rank"]}'
    )
    print(f"사용하지 않는 예비 후보: {len(pending)}건")

    final_indices, final_records = (
        build_final_selection(
            rows,
            decision,
            original_approved,
            original_rejected,
            replacement
        )
    )

    row_map = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    original_indices = [
        row_map[artifact_id]
        for artifact_id in decision["selected_ids"]
    ]

    final_ids = [
        record["artifact_id"]
        for record in final_records
    ]

    approved_ids = {
        record["artifact_id"]
        for record in original_approved
    }

    rejected_id = original_rejected[
        "artifact_id"
    ]

    material_groups, era_groups = (
        build_constraint_groups(rows)
    )

    selection_validation = validate_selection(
        final_indices,
        rows,
        candidate_indices,
        K
    )

    constraint_validation = validate_constraints(
        final_indices,
        material_groups,
        era_groups,
        constraint
    )

    (
        original_metrics,
        final_metrics,
        baseline,
        threshold
    ) = calculate_final_metrics(
        rows,
        matrix,
        candidate_indices,
        original_indices,
        final_indices
    )

    service_validation = check_service_requirements(
        final_metrics,
        constraint_validation
    )

    candidate_performance = (
        validate_replacement_performance(
            replacement,
            final_metrics,
            original_metrics
        )
    )

    original_objective = original_metrics[
        "adjusted_all_inverse_coverage"
    ]

    final_objective = final_metrics[
        "adjusted_all_inverse_coverage"
    ]

    require(
        original_objective > 0,
        "기존 목적함수 값이 유효하지 않습니다."
    )

    objective_retention = (
        final_objective / original_objective
    )

    objective_delta = (
        final_objective - original_objective
    )

    replacement_rank = int(
        candidate_performance["replacement_rank"]
    )

    validation = {
        "previous_results_passed": True,
        "manual_review_passed": True,
        "replacement_performance_replay_passed": True,

        "selected_count_passed":
            len(final_records) == K,

        "unique_id_passed":
            len(set(final_ids)) == K,

        "unique_name_passed":
            len({
                record["normalized_name"]
                for record in final_records
            }) == K,

        "unique_display_name_passed":
            len({
                record["display_name"].casefold()
                for record in final_records
            }) == K,

        "original_approved_preserved":
            approved_ids.issubset(final_ids),

        "rejected_removed":
            rejected_id not in final_ids,

        "same_material_preserved":
            material_groups[
                row_map[replacement["artifact_id"]]
            ]
            == material_groups[
                row_map[rejected_id]
            ],

        "all_artifacts_approved":
            all(
                record["decision"] == "APPROVE"
                for record in final_records
            ),

        "all_review_checks_passed":
            all(
                record[field] == "PASS"
                for record in final_records
                for field in CHECK_FIELDS
            ),

        "selection_validation_passed":
            bool(selection_validation["passed"]),

        "constraint_validation_passed":
            bool(constraint_validation["passed"]),

        "service_requirement_passed":
            bool(service_validation["passed"])
    }

    validation["passed"] = all(
        validation.values()
    )

    require(
        validation["passed"],
        "최종 월드컵 참가 유물 확정 검증 실패"
    )

    print()
    print("[최종 대표성 비교]")

    print(
        f"기존 대표성: "
        f"{original_objective:.6f}"
    )

    print(
        f"최종 대표성: "
        f"{final_objective:.6f}"
    )

    print(
        f"대표성 변화량: "
        f"{objective_delta:+.6f}"
    )

    print(
        f"대표성 유지율: "
        f"{objective_retention * 100:.2f}%"
    )

    print(
        f'최종 다양성: '
        f'{final_metrics["pairwise_diversity"]:.6f}'
    )

    print()
    print("[최종 월드컵 참가 유물]")

    for record in final_records:

        print(
            f'{record["selection_order"]}. '
            f'{record["display_name"]} | '
            f'{record["era"] or "(미상)"} | '
            f'{record["material"]}'
        )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        FINAL_CSV_PATH,
        final_records,
        FINAL_FIELDS
    )

    final_summary = {
        **metadata,

        "target_count": TARGET,
        "candidate_count": len(candidate_indices),

        "selected_k": K,
        "worldcup_match_count": K - 1,

        "selected_configuration":
            configuration,

        "selection_policy":
            "Algorithmic candidate selection "
            "with final human approval",

        "original_selection_decision_sha256":
            sha256(DECISION_PATH),

        "replacement_selection_summary_sha256":
            sha256(REPLACEMENT_SUMMARY_PATH),

        "original_review_sha256":
            sha256(REVIEW_PATH),

        "replacement_review_sha256":
            sha256(REPLACEMENT_REVIEW_PATH),

        "stability_summary_sha256":
            sha256(STABILITY_PATH),

        "adjustment_baseline": baseline,

        "high_similarity_threshold": threshold,

        "original_selected_ids":
            decision["selected_ids"],

        "final_selected_ids":
            final_ids,

        "original_approved_count":
            len(original_approved),

        "replacement_count": 1,

        "rejected_original_artifact": {
            "artifact_id":
                original_rejected["artifact_id"],

            "name":
                original_rejected["original_name"],

            "reason":
                original_rejected["reason"]
        },

        "selected_replacement": {
            "artifact_id":
                replacement["artifact_id"],

            "name":
                replacement["original_name"],

            "replacement_rank":
                replacement_rank,

            "algorithm_top_rank_selected":
                replacement_rank == 1,

            "manual_override":
                replacement_rank != 1,

            "reason":
                replacement["reason"]
        },

        "unused_replacement_review_count":
            len(pending),

        "rejected_replacement_count":
            len(rejected),

        "unused_replacement_candidates": [
            {
                "artifact_id": record["artifact_id"],
                "name": record["original_name"],
                "rank": int(record["replacement_rank"]),
                "decision": "REVIEW"
            }
            for record in pending
        ],

        "original_metrics":
            original_metrics,

        "final_metrics":
            final_metrics,

        "objective_delta":
            objective_delta,

        "objective_retention":
            objective_retention,

        "objective_retention_pct":
            objective_retention * 100,

        "selection_validation":
            selection_validation,

        "constraint_validation":
            constraint_validation,

        "service_validation":
            service_validation,

        "selected_artifacts":
            final_records,

        "pilot_stability_passed":
            stability["pilot_stability_passed"],

        "population_sufficiency_proven": False,

        "final_combination_stability_tested": False,

        "human_review_completed": True,

        "image_validation_completed": True,

        "image_validation_method":
            "Human review recorded in CSV",

        "image_assets_verified": False,

        "service_dataset_generated": False,

        "production_finalized": False,

        "selection_status":
            "PILOT_FINALIZED",

        "validation":
            validation,

        "output_sha256": {
            FINAL_CSV_PATH.name:
                sha256(FINAL_CSV_PATH)
        },

        "overall_passed": True
    }

    with FINAL_SUMMARY_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_summary,
            file,
            ensure_ascii=False,
            indent=2
        )

    print()
    print("[최종 무결성 검증]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print()
    print("=" * 65)

    print(f"최종 참가 유물: {K}개")
    print(
        f'재질 다양성: '
        f'{final_metrics["material_count"]}종'
    )
    print(
        f'확인된 시대 다양성: '
        f'{final_metrics["era_count"]}종'
    )
    print(f"월드컵 경기 횟수: {K - 1}회")

    print()
    print("[파일 저장 완료]")
    print(FINAL_CSV_PATH.name)
    print(FINAL_SUMMARY_PATH.name)

    print()
    print("최종 대표 유물 확정: PASS")
    print("서비스용 데이터 생성: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    main()