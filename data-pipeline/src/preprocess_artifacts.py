import argparse
import html
import json
import re
import unicodedata

from collections import Counter
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

EMPTY_VALUES = {
    "", "-", "--", "none", "null", "nan", "n/a"
}

GENERIC_LABELS = {
    "시대미상", "국적미상", "미상", "기타", "기타자료"
}

HTML_TAG_PATTERN = re.compile(
    r"</?(?:br|p|div|span|b|strong|i|em|ul|ol|li|"
    r"table|tr|td|th|sup|sub)\b[^>]*>",
    re.IGNORECASE
)


# JSONL 데이터 불러오기
def load_jsonl(path):

    with path.open("r", encoding="utf-8") as file:

        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


# 텍스트 정규화
def normalize_text(value):

    if value is None:
        return ""

    text = str(value)

    # HTML 엔티티 변환
    text = html.unescape(text)

    # 유니코드 정규화
    text = unicodedata.normalize("NFKC", text)

    # 일반적인 HTML 태그 제거
    text = HTML_TAG_PATTERN.sub(" ", text)

    # 보이지 않는 일부 문자 제거
    text = text.replace("\u200b", "")
    text = text.replace("\ufeff", "")

    # 줄바꿈 및 중복 공백 정리
    text = " ".join(text.split()).strip()

    if text.casefold() in EMPTY_VALUES:
        return ""

    return text


# 여러 필드 중 첫 번째 유효한 값 반환
def first_value(item, *keys):

    for key in keys:

        value = normalize_text(item.get(key))

        if value:
            return value

    return ""


# 분류 코드 매핑 정보 불러오기
def load_code_map(filename):

    path = RESULT_DIR / filename

    df = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str
    )

    if "status" in df.columns:
        df = df[df["status"] == "SUCCESS"]

    return dict(zip(df["code"], df["name"]))


# 코드 기반 상위 분류명 확인
def resolve_code(code, code_map):

    if not code:
        return ""

    for parent_code in sorted(code_map, key=len, reverse=True):

        if code.startswith(parent_code):
            return code_map[parent_code]

    return ""


# 분류 정보 복원
def resolve_metadata(item, code_maps):

    era_code = first_value(
        item,
        "nationalityCode2",
        "nationalityCode"
    )

    material_code = first_value(
        item,
        "materialCode",
        "materialCode1"
    )

    purpose_code = first_value(
        item,
        "purposeCode",
        "purposeCode1"
    )

    era = (
        resolve_code(era_code, code_maps["era"])
        or first_value(item, "nationalityName2")
    )

    material = (
        resolve_code(material_code, code_maps["material"])
        or first_value(item, "materialName1")
    )

    purpose = (
        resolve_code(purpose_code, code_maps["purpose"])
        or first_value(item, "purposeName1")
    )

    return {
        "era": normalize_text(era),
        "material": normalize_text(material),
        "purpose": normalize_text(purpose),
        "era_code": era_code,
        "material_code": material_code,
        "purpose_code": purpose_code
    }


# 분석용 메타데이터 정제
def clean_metadata_for_text(value):

    if value in GENERIC_LABELS:
        return ""

    return value


# 여러 텍스트 필드 결합
def combine_text(*values):

    return " ".join(
        value for value in values
        if value
    )


# 단일 유물 데이터 전처리
def preprocess_artifact(item, code_maps):

    artifact_id = first_value(item, "id")

    name = first_value(
        item,
        "nameKr",
        "name",
        "nameCn"
    )

    metadata = resolve_metadata(item, code_maps)

    description = first_value(item, "desc")

    museum = first_value(
        item,
        "museumName2",
        "museumName"
    )

    keywords = first_value(item, "indexWord")

    era = clean_metadata_for_text(metadata["era"])
    material = clean_metadata_for_text(metadata["material"])
    purpose = clean_metadata_for_text(metadata["purpose"])

    # 실험 A: 유물명
    text_a = name

    # 실험 B: 유물명 + 메타데이터
    text_b = combine_text(
        name,
        era,
        material,
        purpose
    )

    # 실험 C: 유물명 + 메타데이터 + 상세 설명
    text_c = combine_text(
        text_b,
        description
    )

    return {
        "id": artifact_id,
        "name": name,
        "normalized_name": name.casefold(),
        "era": metadata["era"],
        "material": metadata["material"],
        "purpose": metadata["purpose"],
        "era_code": metadata["era_code"],
        "material_code": metadata["material_code"],
        "purpose_code": metadata["purpose_code"],
        "museum": museum,
        "description": description,
        "keywords": keywords,
        "detail_status": item.get("detail_status", "UNKNOWN"),
        "analysis_eligible": bool(name),
        "text_a": text_a,
        "text_b": text_b,
        "text_c": text_c,
        "_sampling": item.get("_sampling", {})
    }


# 동일 유물명 그룹 분석
def analyze_duplicate_names(artifacts):

    names = [
        item["normalized_name"]
        for item in artifacts
        if item["normalized_name"]
    ]

    counts = Counter(names)

    duplicate_groups = [
        {
            "normalized_name": name,
            "count": count
        }
        for name, count in counts.most_common()
        if count > 1
    ]

    df = pd.DataFrame(
        duplicate_groups,
        columns=["normalized_name", "count"]
    )

    summary = {
        "valid_name_count": len(names),
        "unique_name_count": len(counts),
        "duplicate_name_group_count": len(duplicate_groups),
        "duplicate_name_count": len(names) - len(counts),
        "records_in_duplicate_groups": sum(
            count for count in counts.values()
            if count > 1
        ),
        "duplicate_name_ratio": round(
            (len(names) - len(counts)) / len(names) * 100,
            4
        ) if names else 0
    }

    return summary, df


# 필드별 결측률 분석
def analyze_missing_values(artifacts):

    fields = [
        "name",
        "era",
        "material",
        "purpose",
        "museum",
        "description",
        "keywords",
        "text_a",
        "text_b",
        "text_c"
    ]

    total = len(artifacts)

    result = {}

    for field in fields:

        valid_count = sum(
            bool(item.get(field))
            for item in artifacts
        )

        missing_count = total - valid_count

        result[field] = {
            "valid_count": valid_count,
            "missing_count": missing_count,
            "coverage_ratio": round(
                valid_count / total * 100, 4
            ) if total else 0
        }

    return result


# 분석용 텍스트 길이 분석
def analyze_text_lengths(artifacts):

    result = {}

    for field in ["text_a", "text_b", "text_c"]:

        # 모든 실험에서 동일한 분석 대상 사용
        lengths = [
            len(item[field])
            for item in artifacts
            if item["analysis_eligible"]
        ]

        result[field] = {
            "min_length": min(lengths) if lengths else 0,
            "max_length": max(lengths) if lengths else 0,
            "average_length": round(
                sum(lengths) / len(lengths), 2
            ) if lengths else 0
        }

    return result


# 원본 데이터와 전처리 데이터 무결성 검증
def validate_processed_data(original, processed, target):

    original_ids = [
        item["id"] for item in original
    ]

    processed_ids = [
        item["id"] for item in processed
    ]

    same_sampling = all(
        before.get("_sampling", {})
        == after.get("_sampling", {})
        for before, after in zip(original, processed)
    )

    material_mismatch_count = sum(
        bool(item["material_code"])
        and bool(item["_sampling"].get("stratum_code"))
        and not item["material_code"].startswith(
            item["_sampling"]["stratum_code"]
        )
        for item in processed
    )

    eligible_count = sum(
        item["analysis_eligible"]
        for item in processed
    )

    result = {
        "target_count": target,
        "input_count": len(original),
        "output_count": len(processed),
        "unique_id_count": len(set(processed_ids)),
        "duplicate_id_count": (
            len(processed_ids) - len(set(processed_ids))
        ),
        "missing_id_count": sum(not value for value in processed_ids),
        "same_id_order": original_ids == processed_ids,
        "same_sampling_metadata": same_sampling,
        "material_mismatch_count": material_mismatch_count,
        "analysis_eligible_count": eligible_count,
        "analysis_ineligible_count": (
            len(processed) - eligible_count
        )
    }

    result["passed"] = (
        len(original) == target
        and len(processed) == target
        and len(set(processed_ids)) == target
        and all(processed_ids)
        and original_ids == processed_ids
        and same_sampling
        and material_mismatch_count == 0
    )

    return result


# JSONL 파일 저장
def save_jsonl(artifacts, path):

    temp_path = path.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:

        for item in artifacts:

            file.write(
                json.dumps(item, ensure_ascii=False) + "\n"
            )

    temp_path.replace(path)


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

    input_file = (
        RAW_DIR / f"artifacts_{target}_enriched.jsonl"
    )

    output_file = (
        PROCESSED_DIR / f"artifacts_{target}_processed.jsonl"
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    original = load_jsonl(input_file)

    code_maps = {
        "era": load_code_map("era_distribution.csv"),
        "material": load_code_map("material_distribution.csv"),
        "purpose": load_code_map("purpose_distribution.csv")
    }

    # 1. 데이터 전처리
    processed = [
        preprocess_artifact(item, code_maps)
        for item in original
    ]

    # 2. 중복 유물명 분석
    duplicate_summary, duplicate_df = (
        analyze_duplicate_names(processed)
    )

    # 3. 결측률 분석
    missing_summary = analyze_missing_values(processed)

    # 4. 분석용 텍스트 길이 분석
    text_summary = analyze_text_lengths(processed)

    # 5. 데이터 무결성 검증
    validation = validate_processed_data(
        original,
        processed,
        target
    )

    summary = {
        "validation": validation,
        "duplicate_names": duplicate_summary,
        "field_quality": missing_summary,
        "text_lengths": text_summary
    }

    print("=" * 65)
    print("유물살롱 데이터 전처리")
    print("=" * 65)

    print("\n[데이터 무결성 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[유물명 중복 분석]")

    for key, value in duplicate_summary.items():
        print(f"{key}: {value}")

    print("\n[필드별 데이터 품질]")

    for field, stats in missing_summary.items():

        print(
            f"{field}: "
            f"유효={stats['valid_count']}, "
            f"누락={stats['missing_count']}, "
            f"충족률={stats['coverage_ratio']}%"
        )

    print("\n[분석용 텍스트 길이]")

    for field, stats in text_summary.items():

        print(
            f"{field}: "
            f"최소={stats['min_length']}, "
            f"최대={stats['max_length']}, "
            f"평균={stats['average_length']}"
        )

    print("\n[상위 10개 중복 유물명]")

    print(duplicate_df.head(10).to_string(index=False))

    # 검증 결과는 실패 시에도 원인 확인을 위해 저장
    summary_file = (
        RESULT_DIR / f"preprocessing_summary_{target}.json"
    )

    with summary_file.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )

    if not validation["passed"]:

        raise RuntimeError("전처리 데이터 무결성 검증 실패")

    # 6. 전처리 데이터 저장
    save_jsonl(processed, output_file)

    duplicate_df.to_csv(
        RESULT_DIR / f"duplicate_name_groups_{target}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print(f"파일 저장 완료: {output_file.name}")
    print("최종 전처리 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()