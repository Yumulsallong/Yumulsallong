
import argparse
import csv
import hashlib
import html
import json
import re
import unicodedata

from collections import Counter
from pathlib import Path


# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data/raw/v2/collection"

PROCESSED_DIR = BASE_DIR / "data/processed/v2"

INPUT_RESULT_DIR = (
    BASE_DIR / "results/v2/collection"
)

RESULT_DIR = (
    BASE_DIR / "results/v2/preprocessing"
)

TARGET = 500


# 2. 결측값 및 일반적인 분류명 정의
PLACEHOLDERS = {
    "-",
    "—",
    "미상",
    "없음",
    "정보없음",
    "정보 없음",
    "내용없음",
    "내용 없음",
    "null",
    "none",
    "n/a"
}

DESCRIPTION_PLACEHOLDERS = (
    PLACEHOLDERS
    | {
        "특징",
        "상세설명",
        "상세 설명"
    }
)

GENERIC_ERA = {
    "시대미상",
    "미상",
    "국적미상",
    "기타"
}

GENERIC_MATERIAL = {
    "기타"
}

GENERIC_PURPOSE = {
    "기타",
    "기타자료"
}


# 3. 공통 파일 처리 함수
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# 4. 유니코드 정규화
def unicode_text(value):

    if not isinstance(value, str):

        return ""

    value = unicodedata.normalize(
        "NFKC",
        html.unescape(value)
    )

    value = (
        value.replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    result = []

    for ch in value:

        category = unicodedata.category(ch)

        if ch in "\n\t":

            result.append(ch)

        elif category == "Cf":

            # 불필요한 형식 제어문자 제외
            continue

        elif category == "Cc":

            result.append(" ")

        else:

            result.append(ch)

    return "".join(result)


# 5. 텍스트 공백 정리
def clean_text(value):

    value = unicode_text(value)

    return " ".join(value.split())


# 6. 일반 메타데이터의 결측값 처리
def clean_metadata(value):

    value = clean_text(value)

    if value.casefold() in PLACEHOLDERS:

        return ""

    return value


# 7. 참고문헌 문단 판별
def is_reference_block(block):

    return bool(
        re.search(
            r"(?<!\d)(?:18|19|20)\d{2}\s*[,\.]",
            block
        )
        and "『" in block
        and "』" in block
        and re.search(
            r"학술조사보고|발굴조사보고|"
            r"조사보고서|연구총서|보고서",
            block
        )
        and len(block) <= 400
    )


# 8. 상세 설명 정규화
def clean_description(value):

    raw = unicode_text(value)

    full = " ".join(raw.split())

    if not full:

        return "", "", ""

    # 단독으로 사용된 의미 없는 문구 제외
    if full.casefold() in DESCRIPTION_PLACEHOLDERS:

        return "", "", "PLACEHOLDER"

    # 빈 줄 기준으로 문단 구분
    parts = [
        part.strip()
        for part in re.split(
            r"\n[ \t]*\n+",
            raw
        )
        if part.strip()
    ]

    removed = False

    # 명확하게 구분된 마지막 참고문헌만 제외
    while (
        len(parts) > 1
        and is_reference_block(parts[-1])
    ):

        parts.pop()

        removed = True

    analysis = " ".join(
        "\n\n".join(parts).split()
    )

    reason = (
        "TRAILING_REFERENCE"
        if removed else ""
    )

    return full, analysis, reason


# 9. 개별 유물 전처리
def preprocess(row):

    # 원본 유물명 보존
    name = (
        row.get("nameKr")
        or row.get("name")
        or ""
    ).strip()

    if not clean_text(name):

        name = (
            row.get("name") or ""
        ).strip()

    normalized_name = (
        clean_text(name).casefold()
    )

    era = clean_metadata(
        row.get("nationalityName2")
    )

    material = clean_metadata(
        row.get("materialName1")
    )

    purpose = clean_metadata(
        row.get("purposeName1")
    )

    museum = clean_metadata(
        row.get("museumName2")
    )

    keywords = clean_metadata(
        row.get("indexWord")
    )

    (
        description,
        desc_analysis,
        cleanup
    ) = clean_description(
        row.get("desc")
    )

    # 일반적인 분류명은 분석용 텍스트에서 제외
    context = {
        "era": (
            era if era not in GENERIC_ERA
            else ""
        ),
        "material": (
            material
            if material not in GENERIC_MATERIAL
            else ""
        ),
        "purpose": (
            purpose
            if purpose not in GENERIC_PURPOSE
            else ""
        )
    }

    # 분석용 텍스트 A
    text_a = normalized_name

    # 분석용 텍스트 B
    text_b = " ".join(
        part
        for part in [
            text_a,
            *context.values()
        ]
        if part
    )

    # 분석용 텍스트 C
    text_c = " ".join(
        part
        for part in [
            text_b,
            desc_analysis
        ]
        if part
    )

    return {
        "id": row["id"],
        "name": name,
        "normalized_name": normalized_name,
        "era": era,
        "material": material,
        "purpose": purpose,
        "era_code": row.get("nationalityCode", ""),
        "material_code": row.get("materialCode", ""),
        "purpose_code": row.get("purposeCode", ""),
        "museum": museum,
        "description": description,
        "description_for_analysis": desc_analysis,
        "keywords": keywords,
        "detail_status": row["detail_status"],
        "analysis_eligible": bool(normalized_name),
        "text_a": text_a,
        "text_b": text_b,
        "text_c": text_c,
        "context_fields": [
            key for key, value in context.items()
            if value
        ],
        "description_cleanup": cleanup,
        "_sampling": row["_sampling"],
        "_enrichment": row["_enrichment"]
    }


# 10. CSV 저장
def save_csv(path, rows, fields):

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

        writer.writerows(rows)


# 11. 전체 전처리 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR
    )

    parser.add_argument(
        "--input-result-dir",
        type=Path,
        default=INPUT_RESULT_DIR
    )

    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DIR
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_DIR
    )

    args = parser.parse_args()

    # 11-1. 검증된 결합 데이터 확인
    source = read_json(
        args.input_result_dir
        / "enriched_validation_500.json"
    )

    run_id = source["run_id"]

    if (
        not source["validation"]["passed"]
        or not run_id.isalnum()
    ):

        raise ValueError(
            "결합 데이터 검증 실패"
        )

    input_path = (
        args.raw_dir
        / run_id
        / "artifacts_500_enriched.jsonl"
    )

    if sha256(input_path) != source["output_sha256"]:

        raise ValueError(
            "검증 이후 결합 데이터 변경"
        )

    # 11-2. 데이터 전처리
    original = [
        json.loads(line)
        for line in input_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    rows = [
        preprocess(row)
        for row in original
    ]

    # 12. 데이터 무결성 검증
    validation = {
        "original_count": len(original),
        "processed_count": len(rows),
        "unique_id_count": len({
            row["id"]
            for row in rows
            if row["id"]
        }),
        "same_id_order": (
            [row["id"] for row in original]
            == [row["id"] for row in rows]
        ),
        "same_sampling_metadata": all(
            a["_sampling"] == b["_sampling"]
            for a, b in zip(original, rows)
        ),
        "same_enrichment_metadata": all(
            a["_enrichment"] == b["_enrichment"]
            for a, b in zip(original, rows)
        ),
        "same_material_code": all(
            a["materialCode"] == b["material_code"]
            for a, b in zip(original, rows)
        ),
        "stratum_mismatch_count": sum(
            row["material_code"][:7]
            != row["_sampling"]["stratum_code"]
            for row in rows
        ),
        "analysis_eligible_count": sum(
            row["analysis_eligible"]
            for row in rows
        )
    }

    validation["passed"] = (
        len(original) == TARGET
        and len(rows) == TARGET
        and validation["unique_id_count"] == TARGET
        and validation["same_id_order"]
        and validation["same_sampling_metadata"]
        and validation["same_enrichment_metadata"]
        and validation["same_material_code"]
        and validation["stratum_mismatch_count"] == 0
        and validation["analysis_eligible_count"] == TARGET
    )

    # 13. 중복 유물명 분석
    name_counts = Counter(
        row["normalized_name"]
        for row in rows
        if row["normalized_name"]
    )

    groups = [
        {
            "normalized_name": name,
            "count": count
        }
        for name, count in name_counts.most_common()
        if count > 1
    ]

    # 14. 상세 설명 정제 내역
    cleanup_rows = [
        {
            "artifact_id": row["id"],
            "name": row["name"],
            "cleanup_reason": row["description_cleanup"],
            "full_length": len(row["description"]),
            "analysis_length": len(
                row["description_for_analysis"]
            )
        }
        for row in rows
        if row["description_cleanup"]
    ]

    # 15. 필드 품질 및 텍스트 길이 분석
    fields = [
        "name",
        "normalized_name",
        "era",
        "material",
        "purpose",
        "museum",
        "description",
        "description_for_analysis",
        "keywords",
        "text_a",
        "text_b",
        "text_c"
    ]

    quality = {}

    for field in fields:

        lengths = [
            len(row[field])
            for row in rows
        ]

        valid = sum(
            n > 0 for n in lengths
        )

        quality[field] = {
            "valid_count": valid,
            "missing_count": len(rows) - valid,
            "coverage_pct": (
                round(valid / len(rows) * 100, 4)
                if rows else 0
            ),
            "average_length": (
                round(sum(lengths) / len(rows), 2)
                if rows else 0
            ),
            "max_length": max(lengths, default=0)
        }

    # 16. 전처리 결과 저장
    args.result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dir = (
        args.processed_dir / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output = (
        output_dir / "artifacts_500_processed.jsonl"
    )

    if validation["passed"]:

        tmp = output.with_suffix(".tmp")

        with tmp.open(
            "w",
            encoding="utf-8"
        ) as file:

            for row in rows:

                file.write(
                    json.dumps(
                        row,
                        ensure_ascii=False
                    ) + "\n"
                )

        tmp.replace(output)

    save_csv(
        args.result_dir
        / "duplicate_name_groups_500.csv",
        groups,
        [
            "normalized_name",
            "count"
        ]
    )

    save_csv(
        args.result_dir
        / "description_cleanup_500.csv",
        cleanup_rows,
        [
            "artifact_id",
            "name",
            "cleanup_reason",
            "full_length",
            "analysis_length"
        ]
    )

    summary = {
        "run_id": run_id,
        "source_data_sha256": source["output_sha256"],
        "output_sha256": (
            sha256(output)
            if validation["passed"]
            else None
        ),
        "validation": validation,
        "field_quality": quality,
        "name_quality": {
            "unique_normalized_names": len(name_counts),
            "duplicate_name_groups": len(groups),
            "duplicate_name_excess_count": (
                sum(name_counts.values())
                - len(name_counts)
            )
        },
        "description_cleanup_counts": dict(
            Counter(
                row["description_cleanup"]
                for row in rows
                if row["description_cleanup"]
            )
        ),
        "context_coverage": {
            field: sum(
                field in row["context_fields"]
                for row in rows
            )
            for field in (
                "era",
                "material",
                "purpose"
            )
        },
        "text_definition": {
            "text_a": "normalized_name",
            "text_b": (
                "text_a + informative era/material/purpose"
            ),
            "text_c": (
                "text_b + description_for_analysis"
            )
        }
    }

    summary_path = (
        args.result_dir
        / "preprocessing_summary_500.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("=" * 65)
    print("유물살롱 V2 초기 표본 텍스트 전처리")
    print("=" * 65)

    print("\n[데이터 무결성 검증]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print("\n[필드 품질 및 텍스트 길이]")

    for field, q in quality.items():

        print(
            f"{field}: "
            f"{q['valid_count']}/{TARGET}, "
            f"평균 길이 {q['average_length']}, "
            f"최대 길이 {q['max_length']}"
        )

    print("\n[유물명 및 상세 설명 정규화]")

    print(summary["name_quality"])
    print(summary["description_cleanup_counts"])
    print(summary["context_coverage"])

    print()

    print(
        "최종 전처리 검증:",
        "PASS" if validation["passed"] else "FAIL"
    )

    print("=" * 65)

    return 0 if validation["passed"] else 1


if __name__ == "__main__":

    raise SystemExit(main())
