import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
RESULT_DIR = BASE_DIR / "results"

NATIONALITY_CODE = "PS06001"

MISSING = "정보 없음"
UNMAPPED = "매핑되지 않은 코드"


# 빈 문자열 및 결측값 처리
def clean_value(value):
    if value is None:
        return ""

    return str(value).strip()


# 여러 필드 중 첫 번째 유효한 값 반환
def first_value(item, *keys):

    for key in keys:
        value = clean_value(item.get(key))

        if value:
            return value

    return ""


# JSONL 파일 불러오기
def load_artifacts(target):

    path = RAW_DIR / f"artifacts_{target}.jsonl"

    if not path.exists():
        raise FileNotFoundError(f"데이터 파일이 없습니다: {path.name}")

    artifacts = []

    with path.open("r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                artifacts.append(json.loads(line))

    return artifacts


# 분류 코드와 분류명 매핑
def load_code_map(filename):

    path = RESULT_DIR / filename

    df = pd.read_csv(path, encoding="utf-8-sig", dtype={"code": str})

    return dict(zip(df["code"], df["name"]))


# 하위 분류 코드를 상위 분류명으로 변환
def resolve_category(code, code_map):

    if not code:
        return MISSING

    for parent_code in sorted(code_map, key=len, reverse=True):

        if code.startswith(parent_code):
            return code_map[parent_code]

    return UNMAPPED


# 유물명 추출
def get_artifact_name(item):

    return first_value(item, "nameKr", "name")


# 유물명 중복 검사를 위한 정규화
def normalize_name(name):

    name = unicodedata.normalize("NFKC", name)

    name = " ".join(name.split())

    return name.casefold()


# 소장기관 식별
def get_museum(item):

    code = first_value(
        item,
        "museumCode2",
        "museumCode3",
        "museumCode"
    )

    name = first_value(
        item,
        "museumName2",
        "museumName",
        "museumName3"
    )

    # 박물관 단위의 기관 코드 추출
    if code.startswith("PS01") and len(code) >= 10:
        return code[:10], name

    return code, name


# 분포 데이터프레임 생성
def create_distribution(values, total):

    counter = Counter(values)

    records = []

    for name, count in counter.most_common():

        records.append({
            "name": name,
            "count": count,
            "ratio": round(count / total * 100, 4)
        })

    return pd.DataFrame(
        records,
        columns=["name", "count", "ratio"]
    )


# 데이터 무결성 검증
def validate_integrity(artifacts, target):

    ids = [
        clean_value(item.get("id"))
        for item in artifacts
    ]

    valid_ids = [artifact_id for artifact_id in ids if artifact_id]

    unique_ids = set(valid_ids)

    invalid_nationality = 0
    image_field_count = 0

    for item in artifacts:

        nationality = first_value(
            item,
            "nationalityCode",
            "nationalityCode1",
            "nationalityCode2"
        )

        if not nationality.startswith(NATIONALITY_CODE):
            invalid_nationality += 1

        has_image_field = any(
            "img" in key.lower()
            or "image" in key.lower()
            for key in item
        )

        if has_image_field:
            image_field_count += 1

    result = {
        "target_count": target,
        "actual_count": len(artifacts),
        "unique_id_count": len(unique_ids),
        "duplicate_id_count": len(valid_ids) - len(unique_ids),
        "missing_id_count": len(ids) - len(valid_ids),
        "invalid_nationality_count": invalid_nationality,
        "image_field_count": image_field_count
    }

    result["passed"] = (
        result["actual_count"] == target
        and result["unique_id_count"] == target
        and result["duplicate_id_count"] == 0
        and result["missing_id_count"] == 0
        and result["invalid_nationality_count"] == 0
        and result["image_field_count"] == 0
    )

    return result


# 재질별 표본 배정 검증
def validate_materials(artifacts, target):

    plan = pd.read_csv(
        RESULT_DIR / "sampling_plan.csv",
        encoding="utf-8-sig"
    )

    planned_counts = dict(
        zip(plan["code"], plan[f"sample_{target}"])
    )

    actual_counts = Counter(
        first_value(item, "materialCode", "materialCode1")[:7]
        for item in artifacts
    )

    records = []

    for _, row in plan.iterrows():

        code = row["code"]

        planned = int(planned_counts[code])
        actual = actual_counts.get(code, 0)

        records.append({
            "code": code,
            "name": row["name"],
            "planned_count": planned,
            "actual_count": actual,
            "difference": actual - planned,
            "status": "PASS" if planned == actual else "FAIL"
        })

    # 계획에 포함되지 않은 재질 검사
    for code, actual in actual_counts.items():

        if code not in planned_counts:

            records.append({
                "code": code,
                "name": UNMAPPED,
                "planned_count": 0,
                "actual_count": actual,
                "difference": actual,
                "status": "FAIL"
            })

    return pd.DataFrame(records)


# 유물명 품질 분석
def analyze_names(artifacts):

    names = []

    for item in artifacts:

        name = get_artifact_name(item)

        if name:
            names.append(normalize_name(name))

    counter = Counter(names)

    total = len(artifacts)

    missing_count = total - len(names)

    duplicate_count = len(names) - len(counter)

    summary = {
        "total_count": total,
        "valid_name_count": len(names),
        "missing_name_count": missing_count,
        "missing_name_ratio": round(missing_count / total * 100, 4),
        "unique_name_count": len(counter),
        "duplicate_name_count": duplicate_count,
        "duplicate_name_ratio": round(
            duplicate_count / len(names) * 100, 4
        ) if names else None
    }

    distribution = create_distribution(names, total)

    return summary, distribution


# 시대 및 용도 다양성 분석
def analyze_categories(artifacts, category, code_map):

    values = []

    for item in artifacts:

        if category == "era":

            code = first_value(
                item,
                "nationalityCode2",
                "nationalityCode"
            )

        elif category == "purpose":

            code = first_value(
                item,
                "purposeCode",
                "purposeCode1"
            )

        else:
            raise ValueError("지원하지 않는 분류")

        name = resolve_category(code, code_map)

        values.append(name)

    distribution = create_distribution(values, len(artifacts))

    counter = Counter(values)

    known_categories = set(code_map.values())

    observed_categories = set(values) & known_categories

    missing_count = counter.get(MISSING, 0)
    unmapped_count = counter.get(UNMAPPED, 0)

    summary = {
        "total_categories": len(known_categories),
        "observed_categories": len(observed_categories),
        "coverage_ratio": round(
            len(observed_categories) / len(known_categories) * 100, 4
        ),
        "missing_count": missing_count,
        "unmapped_count": unmapped_count
    }

    return summary, distribution


# 소장기관 다양성 분석
def analyze_museums(artifacts):

    counts = Counter()
    museum_names = {}

    missing_count = 0

    for item in artifacts:

        code, name = get_museum(item)

        if not code:
            missing_count += 1
            continue

        counts[code] += 1

        if name:
            museum_names[code] = name

    total = len(artifacts)

    records = []

    for code, count in counts.most_common():

        records.append({
            "museum_code": code,
            "museum_name": museum_names.get(code, MISSING),
            "count": count,
            "ratio": round(count / total * 100, 4)
        })

    distribution = pd.DataFrame(
        records,
        columns=["museum_code", "museum_name", "count", "ratio"]
    )

    top_count = counts.most_common(1)[0][1] if counts else 0

    top5_count = sum(
        count for _, count in counts.most_common(5)
    )

    summary = {
        "unique_museum_count": len(counts),
        "missing_museum_count": missing_count,
        "top1_museum_ratio": round(top_count / total * 100, 4),
        "top5_museum_ratio": round(top5_count / total * 100, 4)
    }

    return summary, distribution


# JSON 저장
def save_json(data, path):

    with path.open("w", encoding="utf-8") as file:

        json.dump(data, file, ensure_ascii=False, indent=2)


# CSV 저장
def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


# 검증 결과 출력
def print_section(title, data):

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    for key, value in data.items():
        print(f"{key}: {value}")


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

    artifacts = load_artifacts(target)

    if not artifacts:
        raise RuntimeError("수집 데이터가 비어 있습니다.")

    output_dir = RESULT_DIR / f"validation_{target}"

    output_dir.mkdir(parents=True, exist_ok=True)

    era_map = load_code_map("era_distribution.csv")
    purpose_map = load_code_map("purpose_distribution.csv")

    # 1. 데이터 무결성 검증
    integrity = validate_integrity(artifacts, target)

    # 2. 재질별 표본 배정 검증
    material_df = validate_materials(artifacts, target)

    material_passed = bool(material_df["status"].eq("PASS").all())

    # 3. 유물명 품질 분석
    name_summary, name_df = analyze_names(artifacts)

    # 4. 시대 분포 분석
    era_summary, era_df = analyze_categories(
        artifacts, "era", era_map
    )

    # 5. 용도 분포 분석
    purpose_summary, purpose_df = analyze_categories(
        artifacts, "purpose", purpose_map
    )

    # 6. 소장기관 분포 분석
    museum_summary, museum_df = analyze_museums(artifacts)

    # 7. 최종 검증 결과
    summary = {
        "integrity": integrity,
        "material_validation_passed": material_passed,
        "name_quality": name_summary,
        "era_diversity": era_summary,
        "purpose_diversity": purpose_summary,
        "museum_diversity": museum_summary,
        "overall_passed": integrity["passed"] and material_passed
    }

    save_json(summary, output_dir / "quality_summary.json")

    save_csv(material_df, output_dir / "material_validation.csv")
    save_csv(era_df, output_dir / "era_distribution.csv")
    save_csv(purpose_df, output_dir / "purpose_distribution.csv")
    save_csv(museum_df, output_dir / "museum_distribution.csv")
    save_csv(name_df, output_dir / "name_frequency.csv")

    print_section("데이터 무결성 검증", integrity)

    print("\n[재질별 표본 배정 검증]")
    print(material_df.to_string(index=False))

    print_section("유물명 품질 분석", name_summary)
    print_section("시대 다양성 분석", era_summary)
    print_section("용도 다양성 분석", purpose_summary)
    print_section("소장기관 다양성 분석", museum_summary)

    print("\n[상위 10개 유물명]")
    print(name_df.head(10).to_string(index=False))

    print("\n[상위 10개 소장기관]")
    print(museum_df.head(10).to_string(index=False))

    print("\n" + "=" * 60)

    print(
        "최종 필수 검증 결과:",
        "PASS" if summary["overall_passed"] else "FAIL"
    )

    print(f"결과 저장 위치: {output_dir}")

    print("=" * 60)

    return 0 if summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())