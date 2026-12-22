import csv
import json

from pathlib import Path

from analyze_pilot_keywords_v2 import (
    load_data,
    read_json,
    read_csv,
    sha256
)


BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "results" / "v2"

REPRESENTATIVE_DIR = RESULT_DIR / "representatives"
STABILITY_DIR = RESULT_DIR / "stability"
FINAL_REVIEW_DIR = RESULT_DIR / "final_review"

CONFIG_DIR = BASE_DIR / "config" / "v2"

TARGET = 500
WORLD_CUP_K = 8

DECISION_PATH = (
    REPRESENTATIVE_DIR
    / "pilot_selection_decision_500.json"
)

SELECTED_PATH = (
    REPRESENTATIVE_DIR
    / "pilot_selected_representatives_500.csv"
)

STABILITY_PATH = (
    STABILITY_DIR
    / "pilot_stability_summary_500.json"
)

REVIEW_PATH = (
    CONFIG_DIR
    / "worldcup_final_review_500.csv"
)

SUMMARY_PATH = (
    FINAL_REVIEW_DIR
    / "final_review_preparation_500.json"
)


# 1. 검토 파일 필드 정의

FIXED_FIELDS = [
    "run_id",
    "selection_order",
    "artifact_id",
    "original_name",
    "era",
    "material",
    "purpose",
    "museum",
    "description"
]

REVIEW_FIELDS = [
    "display_name",
    "identity_check",
    "image_check",
    "visual_check",
    "usage_check",
    "source_page",
    "decision",
    "reason"
]

CSV_FIELDS = FIXED_FIELDS + REVIEW_FIELDS


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 기존 실험 결과 무결성 검증

def validate_previous_results(
    run_id,
    rows,
    source_hash,
    audit_hash
):

    decision = read_json(DECISION_PATH)
    stability = read_json(STABILITY_PATH)

    require(
        decision["overall_passed"],
        "대표 유물 선정 결과 검증 실패"
    )

    require(
        stability["overall_passed"],
        "표본 안정성 실험 무결성 검증 실패"
    )

    require(
        stability["pilot_stability_passed"],
        "표본 안정성 기준 미충족"
    )

    require(
        stability["recommendation"] == "PILOT_STABLE",
        "초기 표본 안정성 확인 필요"
    )

    require(
        decision["run_id"]
        == stability["run_id"]
        == run_id,
        "실험 run_id 불일치"
    )

    require(
        len(rows) == TARGET,
        "전체 표본 건수 불일치"
    )

    require(
        decision["target_count"]
        == stability["target_count"]
        == TARGET,
        "실험 대상 건수 불일치"
    )

    require(
        decision["selected_k"]
        == stability["selected_k"]
        == WORLD_CUP_K,
        "대표 유물 선정 개수 불일치"
    )

    require(
        decision["source_data_sha256"]
        == stability["source_data_sha256"]
        == source_hash,
        "원본 전처리 데이터 해시 불일치"
    )

    require(
        decision["candidate_audit_sha256"]
        == stability["candidate_audit_sha256"]
        == audit_hash,
        "참가 후보 판정 데이터 해시 불일치"
    )

    require(
        stability["pilot_selection_decision_sha256"]
        == sha256(DECISION_PATH),
        "선정 결과와 안정성 검증 대상 불일치"
    )

    require(
        decision["output_sha256"][SELECTED_PATH.name]
        == sha256(SELECTED_PATH),
        "대표 유물 선정 파일 해시 불일치"
    )

    return decision, stability


# 3. 대표 유물 데이터 구성

def build_review_records(
    run_id,
    rows,
    decision
):

    selected = read_csv(SELECTED_PATH)

    require(
        len(selected) == WORLD_CUP_K,
        "선정 유물 개수 불일치"
    )

    selected = sorted(
        selected,
        key=lambda item: int(item["selection_order"])
    )

    selected_ids = [
        item["artifact_id"]
        for item in selected
    ]

    require(
        selected_ids == decision["selected_ids"],
        "최종 선정 유물 ID 또는 순서 불일치"
    )

    require(
        len(set(selected_ids)) == WORLD_CUP_K,
        "동일 유물 ID 중복"
    )

    row_map = {
        row["id"]: (index, row)
        for index, row in enumerate(rows)
    }

    records = []
    normalized_names = set()

    for expected_order, item in enumerate(
        selected,
        start=1
    ):

        artifact_id = item["artifact_id"]

        require(
            artifact_id in row_map,
            f"원본 유물 확인 실패: {artifact_id}"
        )

        index, artifact = row_map[artifact_id]

        require(
            int(item["selection_order"]) == expected_order,
            "선정 순서 불일치"
        )

        require(
            int(item["row_index"]) == index,
            "유물 인덱스 불일치"
        )

        require(
            item["final_status"] == "ELIGIBLE",
            f"참가 불가능 유물 포함: {artifact_id}"
        )

        require(
            artifact["normalized_name"]
            == item["normalized_name"],
            "정규화 유물명 불일치"
        )

        require(
            artifact["normalized_name"]
            not in normalized_names,
            "동일 유물명 중복"
        )

        normalized_names.add(
            artifact["normalized_name"]
        )

        record = {
            "run_id": run_id,
            "selection_order": str(expected_order),
            "artifact_id": artifact_id,
            "original_name": artifact["name"],
            "era": artifact.get("era", "") or "",
            "material": artifact.get("material", "") or "",
            "purpose": artifact.get("purpose", "") or "",
            "museum": artifact.get("museum", "") or "",
            "description": artifact.get("description", "") or "",

            # 사용자 검토 입력 필드
            "display_name": "",
            "identity_check": "",
            "image_check": "",
            "visual_check": "",
            "usage_check": "",
            "source_page": "",
            "decision": "",
            "reason": ""
        }

        records.append(record)

    return records


# 4. 기존 수동 검토 내용 보호

def save_review_file(records):

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if REVIEW_PATH.exists():

        with REVIEW_PATH.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            require(
                reader.fieldnames == CSV_FIELDS,
                "기존 검토 파일 헤더 불일치"
            )

            existing = list(reader)

        require(
            len(existing) == len(records),
            "기존 검토 파일 유물 개수 불일치"
        )

        for old, new in zip(existing, records):

            for field in FIXED_FIELDS:

                require(
                    old[field] == new[field],
                    f"기존 검토 파일 불일치: {field}"
                )

        print("기존 수동 검토 파일 유지")

        return False

    with REVIEW_PATH.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS
        )

        writer.writeheader()
        writer.writerows(records)

    return True


# 5. 검증 결과 저장

def save_summary(
    run_id,
    records,
    decision,
    stability,
    source_hash,
    audit_hash
):

    FINAL_REVIEW_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = {
        "run_id": run_id,
        "target_count": TARGET,
        "selected_k": WORLD_CUP_K,
        "worldcup_match_count": WORLD_CUP_K - 1,

        "model_id": decision["model_id"],

        "selected_experiment_id":
            decision["selected_experiment_id"],

        "source_data_sha256": source_hash,
        "candidate_audit_sha256": audit_hash,

        "selection_decision_sha256":
            sha256(DECISION_PATH),

        "selected_representatives_sha256":
            sha256(SELECTED_PATH),

        "stability_summary_sha256":
            sha256(STABILITY_PATH),

        "pilot_stability_passed":
            stability["pilot_stability_passed"],

        "review_target_count": len(records),

        "selected_artifacts": [
            {
                "selection_order":
                    int(record["selection_order"]),

                "artifact_id":
                    record["artifact_id"],

                "name":
                    record["original_name"],

                "material":
                    record["material"],

                "era":
                    record["era"],

                "museum":
                    record["museum"]
            }
            for record in records
        ],

        "review_file":
            str(REVIEW_PATH.relative_to(BASE_DIR)),

        "manual_review_validated": False,
        "image_validation_completed": False,
        "population_sufficiency_proven": False,
        "production_finalized": False,

        "validation": {
            "previous_results_passed": True,

            "selected_count_passed":
                len(records) == WORLD_CUP_K,

            "unique_id_passed":
                len({
                    record["artifact_id"]
                    for record in records
                }) == WORLD_CUP_K,

            "passed": True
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


# 6. 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 최종 월드컵 참가 유물 검토 준비")
    print("=" * 65)

    (
        run_id,
        rows,
        _,
        source_hash,
        audit_hash
    ) = load_data()

    decision, stability = validate_previous_results(
        run_id,
        rows,
        source_hash,
        audit_hash
    )

    print("기존 대표 유물 선정 결과: PASS")
    print("초기 표본 안정성 검증: PASS")

    records = build_review_records(
        run_id,
        rows,
        decision
    )

    save_review_file(records)

    save_summary(
        run_id,
        records,
        decision,
        stability,
        source_hash,
        audit_hash
    )

    print()
    print("[최종 검토 대상 유물]")

    for record in records:

        print(
            f'{record["selection_order"]}. '
            f'{record["original_name"]} | '
            f'{record["era"] or "(미상)"} | '
            f'{record["material"]}'
        )

        print(
            f'   소장기관: {record["museum"]}'
        )

        print(
            f'   유물 ID: {record["artifact_id"]}'
        )

    print()
    print("=" * 65)
    print(f"검토 대상: {len(records)}건")
    print(f"월드컵 참가 유물: {WORLD_CUP_K}개")
    print(f"월드컵 선택 횟수: {WORLD_CUP_K - 1}회")

    print()
    print("[파일 저장 완료]")
    print(REVIEW_PATH.name)
    print(SUMMARY_PATH.name)

    print()
    print("최종 검토 파일 구조 검증: PASS")
    print("최종 수동 검토: PENDING")
    print("최종 이미지 검증: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    main()