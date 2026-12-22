
import argparse
import csv
import hashlib
import json

from collections import Counter
from pathlib import Path


# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data/raw/v2/collection"
RESULT_DIR = BASE_DIR / "results/v2/collection"
CODE_DIR = BASE_DIR / "results/v2/distribution"

TARGET = 500


# 2. 분류별 설정
AXES = {
    "era": (
        "nationalityCode",
        "nationalityName2",
        "PS06001",
        10,
        23,
        (
            "nationalityCode",
            "nationalityCode2"
        )
    ),
    "material": (
        "materialCode",
        "materialName1",
        "PS08",
        7,
        18,
        (
            "materialCode",
            "materialCode1",
            "materialCode2"
        )
    ),
    "purpose": (
        "purposeCode",
        "purposeName1",
        "PS09",
        7,
        14,
        (
            "purposeCode",
            "purposeCode1",
            "purposeCode2",
            "purposeCode3",
            "purposeCode4"
        )
    )
}


# 3. 공통 함수
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_jsonl(path):

    return [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


def text(value):

    return (
        value.strip()
        if isinstance(value, str)
        else ""
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_json(path, data):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    tmp.replace(path)


# 4. 검증된 분류 코드표 불러오기
def load_code_tables(directory):

    summary = read_json(
        directory / "distribution_summary.json"
    )

    if not summary["validation"]["overall_passed"]:

        raise ValueError(
            "분류 코드 조사 검증 실패"
        )

    tables = {}

    hashes = {}

    for axis, (
        _, _, prefix, size, expected, _
    ) in AXES.items():

        path = (
            directory / f"{axis}_distribution.csv"
        )

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            rows = list(csv.DictReader(file))

        table = {
            text(row["code"]): text(row["name"])
            for row in rows
        }

        if (
            len(rows) != expected
            or len(table) != expected
            or any(
                row["status"] != "SUCCESS"
                for row in rows
            )
            or any(
                len(code) != size
                or not code.startswith(prefix)
                or not name
                for code, name in table.items()
            )
        ):

            raise ValueError(
                f"{axis} 분류 코드표 오류"
            )

        tables[axis] = table

        hashes[axis] = sha256(path)

    return tables, hashes


# 5. 분류 코드 및 명칭 보완
def resolve_axis(
    original,
    detail,
    axis,
    table
):

    (
        code_field,
        name_field,
        prefix,
        size,
        _,
        detail_fields
    ) = AXES[axis]

    raw = text(original.get(code_field))

    list_key = (
        raw[:size]
        if raw[:size] in table
        else ""
    )

    # 상세 정보에서 유효한 분류 코드 탐색
    detail_code = next(
        (
            text(detail.get(field))
            for field in detail_fields
            if text(detail.get(field))[:size] in table
        ),
        ""
    )

    detail_key = detail_code[:size]

    # 기존 목록과 상세 정보의 분류 불일치 확인
    conflict = bool(
        list_key
        and detail_key
        and list_key != detail_key
    )

    # 기존에 구체적인 코드가 존재하면 보존
    if not raw or raw == prefix:

        chosen = detail_code or raw

        code_source = (
            "DETAIL"
            if detail_code
            else ("LIST" if raw else "MISSING")
        )

    else:

        chosen = raw
        code_source = "LIST"

    key = chosen[:size]

    # 분류 코드표 기반 명칭 표준화
    if key in table:

        label = table[key]

        label_source = "CODE_TABLE"

    elif text(original.get(name_field)):

        label = text(original.get(name_field))

        label_source = "LIST_NAME"

    elif (
        not conflict
        and (
            not raw
            or raw == prefix
            or not detail_code
            or raw[:size] == detail_key
        )
        and text(detail.get(name_field))
    ):

        label = text(detail.get(name_field))

        label_source = "DETAIL_NAME"

    else:

        label = ""

        label_source = "MISSING"

    return (
        chosen,
        label,
        code_source,
        label_source,
        conflict
    )


# 6. 기존 수집 데이터 불러오기
def load_inputs(raw_dir, result_dir):

    pilot = read_json(
        result_dir / "pilot_validation_500.json"
    )

    details = read_json(
        result_dir
        / "detail_collection_summary_500.json"
    )

    run_id = pilot["run_id"]

    if (
        not pilot["validation"]["passed"]
        or details["status"] != "COMPLETE"
        or not details["overall_passed"]
        or details["resolved_count"] != TARGET
        or details["run_id"] != run_id
        or details["source_data_sha256"]
        != pilot["data_sha256"]
        or not run_id.isalnum()
    ):

        raise ValueError(
            "원본 또는 상세 수집 검증 실패"
        )

    directory = raw_dir / run_id

    source = (
        directory / "artifacts_500.jsonl"
    )

    detail_path = (
        directory / "artifact_details_500.jsonl"
    )

    # 파일 변경 여부 검증
    if (
        sha256(source) != pilot["data_sha256"]
        or sha256(detail_path)
        != details["output_sha256"]
    ):

        raise ValueError(
            "검증 이후 데이터 파일 변경"
        )

    records = read_jsonl(source)

    entries = read_jsonl(detail_path)

    ids = [
        text(row.get("id"))
        for row in records
    ]

    detail_ids = [
        text(row.get("artifact_id"))
        for row in entries
    ]

    # 원본 및 상세 정보의 ID 일치 검증
    if (
        len(ids) != TARGET
        or not all(ids)
        or len(set(ids)) != TARGET
        or detail_ids != ids
        or any(
            row["detail_status"] not in {
                "AVAILABLE",
                "NO_DETAIL",
                "CONFLICT"
            }
            or (
                row["detail_status"] == "AVAILABLE"
                and (
                    not isinstance(
                        row["detail"], dict
                    )
                    or row["detail"].get("id")
                    != row["artifact_id"]
                )
            )
            or (
                row["detail_status"] != "AVAILABLE"
                and row["detail"] is not None
            )
            for row in entries
        )
    ):

        raise ValueError(
            "유물 ID 또는 상세 응답 무결성 오류"
        )

    return (
        directory,
        records,
        entries,
        pilot,
        details
    )


# 7. 유물 정보 결합
def enrich(original, entry, tables):

    detail = entry["detail"] or {}

    # 기존 원본 레코드 복사
    merged = dict(original)

    sources = {}

    conflicts = []

    # 유물명/소장기관/설명/키워드 결합
    for field in (
        "nameKr",
        "name",
        "museumName2",
        "desc",
        "indexWord"
    ):

        before = text(original.get(field))

        after = text(detail.get(field))

        # 설명과 키워드는 상세 정보 우선
        choices = (
            [
                ("DETAIL", after),
                ("LIST", before)
            ]
            if field in ("desc", "indexWord")
            else [
                ("LIST", before),
                ("DETAIL", after)
            ]
        )

        source, value = next(
            (
                (s, v)
                for s, v in choices
                if v
            ),
            ("MISSING", "")
        )

        merged[field] = value

        sources[field] = source

    # 시대, 재질, 용도 명칭 표준화
    for axis, table in tables.items():

        code_field, name_field, *_ = AXES[axis]

        (
            code,
            label,
            code_source,
            label_source,
            conflict
        ) = resolve_axis(
            original,
            detail,
            axis,
            table
        )

        merged[code_field] = code

        merged[name_field] = label

        sources[code_field] = code_source

        sources[name_field] = label_source

        if conflict:

            conflicts.append(axis)

    merged["detail_status"] = entry["detail_status"]

    # 결합 출처 메타데이터
    merged["_enrichment"] = {
        "field_sources": sources,
        "classification_conflicts": conflicts,
        "detail_differences": entry.get(
            "code_differences", []
        )
    }

    return merged


# 8. 전체 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_DIR
    )

    parser.add_argument(
        "--code-dir",
        type=Path,
        default=CODE_DIR
    )

    args = parser.parse_args()

    (
        directory,
        original,
        entries,
        pilot,
        details
    ) = load_inputs(
        args.raw_dir,
        args.result_dir
    )

    tables, table_hashes = load_code_tables(
        args.code_dir
    )

    output = (
        directory / "artifacts_500_enriched.jsonl"
    )

    report_path = (
        args.result_dir / "enriched_validation_500.json"
    )

    enriched = [
        enrich(row, entry, tables)
        for row, entry in zip(original, entries)
    ]

    # 9. 최종 결합 데이터 무결성 검증
    validation = {
        "original_count": len(original),
        "enriched_count": len(enriched),
        "unique_id_count": len({
            row["id"]
            for row in enriched
        }),
        "same_id_order": (
            [row["id"] for row in original]
            == [row["id"] for row in enriched]
        ),
        "same_sampling_metadata": all(
            a["_sampling"] == b["_sampling"]
            for a, b in zip(original, enriched)
        ),
        "same_material_code": all(
            a["materialCode"] == b["materialCode"]
            for a, b in zip(original, enriched)
        ),
        "material_stratum_mismatch_count": sum(
            text(row.get("materialCode"))[:7]
            != row["_sampling"]["stratum_code"]
            for row in enriched
        ),
        "image_field_count": sum(
            any(
                token in key.lower()
                for token in (
                    "img",
                    "image",
                    "servicekey"
                )
            )
            for row in enriched
            for key in row
        ),
        "missing_name_count": sum(
            not (
                text(row.get("nameKr"))
                or text(row.get("name"))
            )
            for row in enriched
        )
    }

    validation["passed"] = (
        validation["original_count"] == TARGET
        and validation["enriched_count"] == TARGET
        and validation["unique_id_count"] == TARGET
        and validation["same_id_order"]
        and validation["same_sampling_metadata"]
        and validation["same_material_code"]
        and validation[
            "material_stratum_mismatch_count"
        ] == 0
        and validation["image_field_count"] == 0
        and validation["missing_name_count"] == 0
    )

    # 10. 필드별 품질 분석
    fields = [
        "nameKr",
        "nationalityCode",
        "nationalityName2",
        "materialCode",
        "materialName1",
        "purposeCode",
        "purposeName1",
        "museumName2",
        "desc",
        "indexWord"
    ]

    quality = {}

    print("=" * 65)
    print("유물살롱 V2 초기 표본 결합 및 분류 명칭 보완")
    print("=" * 65)

    for field in fields:

        before = sum(
            bool(text(row.get(field)))
            for row in original
        )

        detail_count = sum(
            bool(
                text(
                    (entry["detail"] or {}).get(field)
                )
            )
            for entry in entries
        )

        after = sum(
            bool(text(row.get(field)))
            for row in enriched
        )

        sources = Counter(
            row["_enrichment"]["field_sources"].get(
                field, "MISSING"
            )
            for row in enriched
        )

        quality[field] = {
            "list_valid": before,
            "detail_valid": detail_count,
            "enriched_valid": after,
            "missing": TARGET - after,
            "coverage_pct": round(
                after / TARGET * 100, 4
            ),
            "sources": dict(sources)
        }

        print(
            f"{field}: "
            f"{before} -> {after}건 "
            f"(상세 {detail_count}, "
            f"충족률 {after / TARGET * 100:.2f}%)"
        )

    # 분류 정보 불일치 현황
    conflict_counts = Counter(
        axis
        for row in enriched
        for axis in row["_enrichment"][
            "classification_conflicts"
        ]
    )

    # 분류 코드표에서 확인되지 않는 코드 집계
    unmapped_counts = {}

    for axis, table in tables.items():

        code_field, _, prefix, size, _, _ = AXES[axis]

        unmapped_counts[axis] = sum(
            bool(code)
            and code != prefix
            and code[:size] not in table
            for code in (
                text(row.get(code_field))
                for row in enriched
            )
        )

    # 11. 검증 통과 시 최종 데이터 저장
    if validation["passed"]:

        tmp = output.with_suffix(".tmp")

        with tmp.open(
            "w",
            encoding="utf-8"
        ) as file:

            for row in enriched:

                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False
                    ) + "\n"
                )

        tmp.replace(output)

    summary = {
        "run_id": pilot["run_id"],
        "source_data_sha256": pilot["data_sha256"],
        "detail_data_sha256": details["output_sha256"],
        "code_table_sha256": table_hashes,
        "detail_status_counts": dict(
            Counter(
                row["detail_status"]
                for row in enriched
            )
        ),
        "field_quality": quality,
        "classification_conflicts": dict(
            conflict_counts
        ),
        "unmapped_classification_counts": (
            unmapped_counts
        ),
        "known_era_count": sum(
            text(row.get("nationalityCode"))[:10]
            in tables["era"]
            and text(row.get("nationalityName2"))
            not in ("", "시대미상")
            for row in enriched
        ),
        "output_sha256": (
            sha256(output)
            if validation["passed"]
            else None
        ),
        "validation": validation
    }

    save_json(
        report_path,
        summary
    )

    print("\n[무결성 검증]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print()

    print(
        "최종 결합 검증:",
        "PASS" if validation["passed"] else "FAIL"
    )

    print("=" * 65)

    return 0 if validation["passed"] else 1


if __name__ == "__main__":

    raise SystemExit(main())
