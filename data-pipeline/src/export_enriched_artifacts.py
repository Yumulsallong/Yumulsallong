import argparse
import json
import sqlite3

from collect_details import (
    RAW_DIR,
    RESULT_DIR,
    CACHE_FILE,
    load_artifacts,
    get_cached_detail,
    merge_artifact,
    filter_fields,
    analyze_details,
    export_jsonl
)


# 상세 정보와 기존 목록 정보 병합
def enrich_artifacts(artifacts):

    if not CACHE_FILE.exists():
        raise FileNotFoundError("상세 정보 SQLite 파일이 없습니다.")

    connection = sqlite3.connect(
        CACHE_FILE.as_uri() + "?mode=ro",
        uri=True
    )

    enriched = []
    available_count = 0
    unavailable_ids = []

    try:

        for artifact in artifacts:

            artifact_id = artifact["id"]

            detail = get_cached_detail(
                connection, artifact_id
            )

            if detail is not None:

                if detail.get("id") != artifact_id:
                    raise RuntimeError(
                        f"상세 정보 ID 불일치: {artifact_id}"
                    )

                merged = merge_artifact(artifact, detail)

                merged["detail_status"] = "AVAILABLE"

                available_count += 1

            else:

                merged = filter_fields(artifact)

                merged["detail_status"] = "UNAVAILABLE"

                unavailable_ids.append(artifact_id)

            # 상세 설명 결측값 처리
            if not merged.get("desc"):
                merged["desc"] = ""

            enriched.append(merged)

    finally:
        connection.close()

    return enriched, available_count, unavailable_ids


# 최종 데이터셋 검증
def validate_dataset(original, enriched, target):

    original_ids = {item["id"] for item in original}
    enriched_ids = {item["id"] for item in enriched}

    original_by_id = {
        item["id"]: item
        for item in original
    }

    sampling_mismatch_count = sum(
        item.get("_sampling")
        != original_by_id.get(item["id"], {}).get("_sampling")
        for item in enriched
    )

    image_field_count = sum(
        any(
            "img" in key.lower()
            or "image" in key.lower()
            for key in item
        )
        for item in enriched
    )

    result = {
        "target_count": target,
        "original_count": len(original),
        "enriched_count": len(enriched),
        "unique_id_count": len(enriched_ids),
        "duplicate_id_count": len(enriched) - len(enriched_ids),
        "missing_id_count": len(original_ids - enriched_ids),
        "extra_id_count": len(enriched_ids - original_ids),
        "sampling_mismatch_count": sampling_mismatch_count,
        "image_field_count": image_field_count
    }

    result["passed"] = (
        len(original) == target
        and len(enriched) == target
        and len(original_ids) == target
        and len(enriched_ids) == target
        and original_ids == enriched_ids
        and sampling_mismatch_count == 0
        and image_field_count == 0
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        choices=[1000, 2000, 4000],
        default=1000
    )

    args = parser.parse_args()

    target = args.target

    original = load_artifacts(target)

    enriched, available_count, unavailable_ids = (
        enrich_artifacts(original)
    )

    validation = validate_dataset(
        original, enriched, target
    )

    summary = {
        "validation": validation,
        "detail_available_count": available_count,
        "detail_unavailable_count": len(unavailable_ids),
        "detail_coverage_ratio": round(
            available_count / target * 100, 4
        ),
        "unavailable_ids": unavailable_ids,
        "detail_complete": len(unavailable_ids) == 0,
        "field_quality": analyze_details(enriched)
    }

    print("=" * 65)
    print("유물살롱 최종 분석용 데이터셋 생성")
    print("=" * 65)

    print(f"원본 데이터: {len(original):,}건")
    print(f"최종 데이터: {len(enriched):,}건")

    print(f"상세 정보 확보: {available_count:,}건")
    print(f"상세 정보 미확보: {len(unavailable_ids):,}건")

    print(
        f"상세 정보 확보율: "
        f"{summary['detail_coverage_ratio']}%"
    )

    print("\n[상세 정보 미확보 ID]")

    for artifact_id in unavailable_ids:
        print(artifact_id)

    print("\n[최종 데이터 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    if not validation["passed"]:
        raise RuntimeError("최종 데이터셋 검증 실패")

    output_file = (
        RAW_DIR / f"artifacts_{target}_enriched.jsonl"
    )

    report_file = (
        RESULT_DIR / f"enriched_validation_{target}.json"
    )

    export_jsonl(enriched, output_file)

    with report_file.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print(f"파일 저장 완료: {output_file.name}")
    print(f"검증 결과 저장: {report_file.name}")
    print("최종 데이터셋 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()