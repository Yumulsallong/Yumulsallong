import json

from pathlib import Path

from analyze_pilot_keywords_v2 import (
    read_json,
    read_csv,
    sha256
)

from finalize_pilot_worldcup_v2 import (
    FINAL_CSV_PATH,
    FINAL_SUMMARY_PATH,
    FINAL_FIELDS,
    validate_source_page
)

from prepare_pilot_final_review_v2 import (
    REVIEW_PATH,
    DECISION_PATH,
    STABILITY_PATH
)

from select_pilot_replacement_v2 import (
    REPLACEMENT_REVIEW_PATH,
    SUMMARY_PATH as REPLACEMENT_SUMMARY_PATH,
    save_csv
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = (
    BASE_DIR
    / "results"
    / "v2"
    / "service"
)

TARGET = 500
K = 8

SOURCE = "EMUSEUM"

SERVICE_CSV_PATH = (
    RESULT_DIR
    / "worldcup_candidates_500.csv"
)

SERVICE_JSON_PATH = (
    RESULT_DIR
    / "worldcup_dataset_500.json"
)

EXPORT_SUMMARY_PATH = (
    RESULT_DIR
    / "worldcup_export_summary_500.json"
)

SERVICE_FIELDS = [
    "dataset_version",
    "selection_order",
    "source",
    "source_artifact_id",
    "display_name",
    "original_name",
    "era",
    "material",
    "purpose",
    "museum",
    "source_page",
    "image_status"
]

CHECK_FIELDS = [
    "identity_check",
    "image_check",
    "visual_check",
    "usage_check"
]


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 최종 선정 결과 검증

def load_final_selection():

    require(
        FINAL_CSV_PATH.exists(),
        "최종 참가 유물 CSV 파일이 존재하지 않습니다."
    )

    require(
        FINAL_SUMMARY_PATH.exists(),
        "최종 선정 검증 결과가 존재하지 않습니다."
    )

    summary = read_json(
        FINAL_SUMMARY_PATH
    )

    records = read_csv(
        FINAL_CSV_PATH
    )

    require(
        summary["overall_passed"],
        "최종 선정 검증 실패"
    )

    require(
        summary["validation"]["passed"],
        "최종 선정 데이터 무결성 검증 실패"
    )

    require(
        summary["selection_status"]
        == "PILOT_FINALIZED",
        "최종 참가 유물 선정 미완료"
    )

    require(
        summary["target_count"] == TARGET,
        "전체 분석 대상 건수 불일치"
    )

    require(
        summary["selected_k"] == K,
        "최종 참가 유물 개수 불일치"
    )

    require(
        summary["human_review_completed"],
        "최종 수동 검토 미완료"
    )

    require(
        summary["image_validation_completed"],
        "최종 이미지 수동 검토 미완료"
    )

    require(
        summary["output_sha256"][FINAL_CSV_PATH.name]
        == sha256(FINAL_CSV_PATH),
        "최종 선정 CSV 해시 불일치"
    )

    # 기존 실험 및 수동 검토 결과 변경 여부 확인
    source_files = {
        "original_selection_decision_sha256":
            DECISION_PATH,

        "replacement_selection_summary_sha256":
            REPLACEMENT_SUMMARY_PATH,

        "original_review_sha256":
            REVIEW_PATH,

        "replacement_review_sha256":
            REPLACEMENT_REVIEW_PATH,

        "stability_summary_sha256":
            STABILITY_PATH
    }

    for field, path in source_files.items():

        require(
            summary[field] == sha256(path),
            f"기존 검증 데이터 변경: {path.name}"
        )

    require(
        len(records) == K,
        "최종 유물 CSV 건수 불일치"
    )

    # CSV 데이터와 최종 선정 JSON의 내용 비교
    expected = summary["selected_artifacts"]

    require(
        len(expected) == K,
        "최종 선정 JSON 건수 불일치"
    )

    for actual, original in zip(
        records,
        expected
    ):

        for field in FINAL_FIELDS:

            require(
                str(actual[field])
                == str(original[field]),
                f"CSV와 JSON의 유물 정보 불일치: {field}"
            )

    artifact_ids = [
        record["artifact_id"]
        for record in records
    ]

    require(
        artifact_ids == summary["final_selected_ids"],
        "최종 참가 유물 ID 또는 순서 불일치"
    )

    require(
        len(set(artifact_ids)) == K,
        "최종 참가 유물 ID 중복"
    )

    require(
        [
            int(record["selection_order"])
            for record in records
        ] == list(range(1, K + 1)),
        "선정 순서 불일치"
    )

    for record in records:

        require(
            record["run_id"] == summary["run_id"],
            "분석 실행 ID 불일치"
        )

        require(
            record["decision"] == "APPROVE",
            "승인되지 않은 유물 포함"
        )

        require(
            all(
                record[field] == "PASS"
                for field in CHECK_FIELDS
            ),
            "수동 검토 기준 미충족 유물 포함"
        )

        validate_source_page(record)

    return summary, records


# 3. 서비스 데이터 버전 생성

def create_dataset_version():

    final_hash = sha256(
        FINAL_CSV_PATH
    )

    return (
        f"worldcup-v2-{TARGET}-"
        f"{final_hash[:12]}"
    )


# 4. 월드컵 라운드 구조 생성

def build_rounds(candidate_count):

    require(
        candidate_count >= 2,
        "참가 유물은 최소 2개 이상이어야 합니다."
    )

    require(
        candidate_count
        & (candidate_count - 1) == 0,
        "참가 유물 개수는 2의 거듭제곱이어야 합니다."
    )

    rounds = []

    current_count = candidate_count

    while current_count > 1:

        match_count = current_count // 2

        rounds.append({
            "round_size": current_count,
            "match_count": match_count,
            "advancing_count": match_count
        })

        current_count = match_count

    return rounds


# 5. 서비스용 유물 데이터 구성

def build_service_records(
    final_records,
    dataset_version
):

    service_records = []

    for record in final_records:

        service_records.append({
            "dataset_version":
                dataset_version,

            "selection_order":
                int(record["selection_order"]),

            "source":
                SOURCE,

            "source_artifact_id":
                record["artifact_id"],

            "display_name":
                record["display_name"],

            "original_name":
                record["original_name"],

            "era":
                record["era"],

            "material":
                record["material"],

            "purpose":
                record["purpose"],

            "museum":
                record["museum"],

            "source_page":
                record["source_page"],

            "image_status":
                "PENDING_DB_IMAGE_CHECK"
        })

    return service_records


# 6. 서비스용 데이터 무결성 검증

def validate_service_records(
    final_records,
    service_records,
    rounds
):

    source_ids = [
        record["source_artifact_id"]
        for record in service_records
    ]

    final_ids = [
        record["artifact_id"]
        for record in final_records
    ]

    match_count = sum(
        record["match_count"]
        for record in rounds
    )

    validation = {
        "candidate_count_passed":
            len(service_records) == K,

        "unique_source_id_passed":
            len(set(source_ids)) == K,

        "source_id_order_passed":
            source_ids == final_ids,

        "display_name_passed":
            all(
                bool(record["display_name"].strip())
                for record in service_records
            ),

        "unique_display_name_passed":
            len({
                record["display_name"].casefold()
                for record in service_records
            }) == K,

        "material_diversity_passed":
            len({
                record["material"]
                for record in service_records
            }) == K,

        "dataset_version_passed":
            len({
                record["dataset_version"]
                for record in service_records
            }) == 1,

        "source_page_passed":
            all(
                bool(record["source_page"].strip())
                for record in service_records
            ),

        "round_count_passed":
            len(rounds) == 3,

        "match_count_passed":
            match_count == K - 1,

        "round_structure_passed":
            [
                record["round_size"]
                for record in rounds
            ] == [8, 4, 2]
    }

    validation["passed"] = all(
        validation.values()
    )

    require(
        validation["passed"],
        "서비스용 데이터 무결성 검증 실패"
    )

    return validation


# 7. JSON 저장

def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )


# 8. 저장 파일 재검증

def validate_saved_files(
    service_records,
    dataset
):

    saved_csv = read_csv(
        SERVICE_CSV_PATH
    )

    saved_json = read_json(
        SERVICE_JSON_PATH
    )

    require(
        len(saved_csv) == K,
        "저장된 서비스 CSV 건수 불일치"
    )

    for actual, expected in zip(
        saved_csv,
        service_records
    ):

        for field in SERVICE_FIELDS:

            require(
                str(actual[field])
                == str(expected[field]),
                f"저장된 CSV 데이터 불일치: {field}"
            )

    require(
        saved_json == dataset,
        "저장된 JSON 데이터 불일치"
    )

    return True


# 9. 메인 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 월드컵 서비스용 데이터 생성")
    print("=" * 65)

    final_summary, final_records = (
        load_final_selection()
    )

    print("최종 선정 결과 무결성 검증: PASS")
    print("기존 수동 검토 결과 검증: PASS")

    dataset_version = (
        create_dataset_version()
    )

    rounds = build_rounds(K)

    service_records = (
        build_service_records(
            final_records,
            dataset_version
        )
    )

    validation = validate_service_records(
        final_records,
        service_records,
        rounds
    )

    match_count = sum(
        record["match_count"]
        for record in rounds
    )

    dataset = {
        "dataset_version": dataset_version,

        "source": SOURCE,

        "run_id": final_summary["run_id"],

        "analysis_target_count": TARGET,

        "candidate_count": K,

        "round_count": len(rounds),

        "match_count": match_count,

        "rounds": rounds,

        "initial_order_policy":
            "SHUFFLE_AT_SESSION_START",

        "artifact_id_policy":
            "MAP_EXTERNAL_SOURCE_ID_TO_DATABASE_ARTIFACT_ID",

        "image_policy":
            "RESOLVE_FROM_DATABASE_ARTIFACT_IMAGE",

        "human_review_completed": True,

        "image_assets_verified": False,

        "database_mapping_completed": False,

        "deployment_status":
            "PENDING_DATABASE_MAPPING",

        "candidates":
            service_records
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        SERVICE_CSV_PATH,
        service_records,
        SERVICE_FIELDS
    )

    save_json(
        SERVICE_JSON_PATH,
        dataset
    )

    saved_files_passed = (
        validate_saved_files(
            service_records,
            dataset
        )
    )

    validation["saved_files_passed"] = (
        saved_files_passed
    )

    validation["passed"] = all(
        validation.values()
    )

    require(
        validation["passed"],
        "최종 저장 파일 검증 실패"
    )

    summary = {
        "run_id":
            final_summary["run_id"],

        "dataset_version":
            dataset_version,

        "target_count": TARGET,

        "candidate_count": K,

        "model_id":
            final_summary["model_id"],

        "selected_configuration":
            final_summary["selected_configuration"],

        "source_final_csv_sha256":
            sha256(FINAL_CSV_PATH),

        "source_final_summary_sha256":
            sha256(FINAL_SUMMARY_PATH),

        "final_metrics":
            final_summary["final_metrics"],

        "objective_retention_pct":
            final_summary["objective_retention_pct"],

        "round_count":
            len(rounds),

        "match_count":
            match_count,

        "rounds":
            rounds,

        "human_review_completed":
            True,

        "service_dataset_generated":
            True,

        "database_mapping_completed":
            False,

        "database_insert_completed":
            False,

        "image_assets_verified":
            False,

        "production_finalized":
            False,

        "population_sufficiency_proven":
            False,

        "validation":
            validation,

        "output_sha256": {
            SERVICE_CSV_PATH.name:
                sha256(SERVICE_CSV_PATH),

            SERVICE_JSON_PATH.name:
                sha256(SERVICE_JSON_PATH)
        },

        "overall_passed":
            True
    }

    save_json(
        EXPORT_SUMMARY_PATH,
        summary
    )

    print()
    print("[데이터셋 정보]")
    print(f"데이터 버전: {dataset_version}")
    print(f"분석 대상: {TARGET}건")
    print(f"최종 참가 유물: {K}개")
    print(f"선정 모델: {final_summary['model_id']}")
    print(f"라운드: {len(rounds)}개")
    print(f"전체 경기 횟수: {match_count}회")

    print()
    print("[월드컵 라운드 구성]")

    for record in rounds:

        print(
            f'{record["round_size"]}강: '
            f'{record["match_count"]}경기 / '
            f'{record["advancing_count"]}개 진출'
        )

    print()
    print("[최종 서비스 참가 유물]")

    for record in service_records:

        print(
            f'{record["selection_order"]}. '
            f'{record["display_name"]} | '
            f'{record["material"]} | '
            f'{record["source_artifact_id"]}'
        )

    print()
    print("[최종 무결성 검증]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print()
    print("=" * 65)
    print("[파일 저장 완료]")
    print(SERVICE_CSV_PATH.name)
    print(SERVICE_JSON_PATH.name)
    print(EXPORT_SUMMARY_PATH.name)

    print()
    print("서비스용 데이터 생성: PASS")
    print("MySQL 유물 ID 매핑: PENDING")
    print("DB 이미지 연동 검증: PENDING")
    print("서비스 배포 준비: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    main()