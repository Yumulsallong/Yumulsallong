
import csv
import json
from pathlib import Path
from itertools import product

from emuseum_client import call_api, parse_data

from analyze_distribution_v2 import (
    ApiRequestManager,
    RequestError,
    ValidationError,
    NATIONALITY_CODE,
)


# ============================================================
# 1. 기본 설정
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DISTRIBUTION_DIR = (
    BASE_DIR / "results" / "v2" / "distribution"
)

RESULT_DIR = (
    BASE_DIR / "results" / "v2" / "cross_distribution"
)

CATEGORIES = {
    "era": {
        "name": "시대",
        "filter": "nationalityCode",
    },
    "material": {
        "name": "재질",
        "filter": "materialCode",
    },
    "purpose": {
        "name": "용도",
        "filter": "purposeCode",
    },
}

PAIR_TYPES = [
    ("era", "material"),
    ("material", "purpose"),
]

CSV_FIELDS = [
    "query_type",
    "pair_type",
    "left_category",
    "left_code",
    "left_name",
    "right_category",
    "right_code",
    "right_name",
    "count",
    "left_marginal",
    "right_marginal",
    "bound_passed",
    "strict_intersection",
    "status",
    "attempts",
    "error",
]


# ============================================================
# 2. 기존 분포 조사 결과 읽기
# ============================================================

def load_distribution_summary():

    path = (
        DISTRIBUTION_DIR
        / "distribution_summary.json"
    )

    with path.open("r", encoding="utf-8") as file:
        summary = json.load(file)

    if summary["validation"]["overall_passed"] is not True:
        raise ValidationError(
            "STEP 03 모집단 검증 결과 확인 필요"
        )

    return summary


def load_category_records(category, summary):

    path = (
        DISTRIBUTION_DIR
        / f"{category}_distribution.csv"
    )

    records = []
    seen_codes = set()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["status"] != "SUCCESS":
                raise ValidationError(
                    f"미완료 분류 존재: {category}"
                )

            code = row["code"].strip()
            name = row["name"].strip()
            count = int(row["count"])

            if not code or not name:
                raise ValidationError(
                    f"분류 정보 누락: {category}"
                )

            if code in seen_codes:
                raise ValidationError(
                    f"중복 코드: {code}"
                )

            if count < 0:
                raise ValidationError(
                    f"음수 조회 건수: {code}"
                )

            seen_codes.add(code)

            records.append({
                "category": category,
                "code": code,
                "name": name,
                "count": count,
            })

    metadata = next(
        item
        for item in summary["categories"]
        if item["category"]
        == CATEGORIES[category]["name"]
    )

    if len(records) != metadata["success_count"]:
        raise ValidationError(
            f"분류 개수 불일치: {category}"
        )

    if sum(
        row["count"] for row in records
    ) != metadata["successful_count_sum"]:

        raise ValidationError(
            f"분류 건수 합계 불일치: {category}"
        )

    return records


# ============================================================
# 3. 검증용 분류 선정
# ============================================================

def select_probe_classes(records):

    positive_records = [
        row
        for row in records
        if row["count"] > 0
    ]

    if len(positive_records) < 2:
        raise ValidationError(
            "검증용 분류가 충분하지 않습니다."
        )

    ranked = sorted(
        positive_records,
        key=lambda row: (
            -row["count"],
            row["code"],
        ),
    )

    # 가장 많은 분류와 가장 적은 양의 건수 분류
    return [
        ranked[0],
        ranked[-1],
    ]


# ============================================================
# 4. 검색 필터 생성
# ============================================================

def build_filters(*classes):

    filters = {
        "nationalityCode": NATIONALITY_CODE,
    }

    for item in classes:

        category = item["category"]

        filter_name = CATEGORIES[
            category
        ]["filter"]

        filters[filter_name] = item["code"]

    return filters


# ============================================================
# 5. API 응답 및 복합 필터 검증
# ============================================================

def query_count(filters):

    root = call_api(
        "list",
        {
            **filters,
            "pageNo": 1,
            "numOfRows": 1,
        },
    )

    # totalCount 누락과 실제 0건을 구분한다.
    raw_count = root.findtext("totalCount")

    if raw_count is None:
        raise ValidationError(
            "totalCount 필드 누락"
        )

    try:
        count = int(raw_count)

    except ValueError:
        raise ValidationError(
            "totalCount 정수 변환 실패"
        )

    if count < 0:
        raise ValidationError(
            "유물 건수가 음수입니다."
        )

    items = parse_data(root)

    expected_count = min(count, 1)

    if len(items) != expected_count:
        raise ValidationError(
            "조회 건수와 반환 데이터 불일치"
        )

    for artifact in items:

        if not artifact.get("id"):
            raise ValidationError(
                "유물 ID 누락"
            )

        for key, expected in filters.items():

            actual = str(
                artifact.get(key) or ""
            ).strip()

            if not actual.startswith(expected):
                raise ValidationError(
                    f"복합 필터 불일치: {key}"
                )

    return count


def execute_count(manager, filters, label):

    try:

        count, attempts = manager.execute(
            lambda: query_count(filters),
            label=label,
        )

        return {
            "count": count,
            "attempts": attempts,
            "status": "SUCCESS",
            "error": "",
        }

    except RequestError as exc:

        return {
            "count": None,
            "attempts": exc.attempts,
            "status": (
                "SKIPPED"
                if exc.attempts == 0
                else "FAIL"
            ),
            "error": str(exc),
        }


# ============================================================
# 6. 개별 분류 건수 조회
# ============================================================

def collect_marginals(manager, selected):

    marginals = {}
    records = []

    print("\n[개별 분류 조회]")
    print("-" * 60)

    for category, classes in selected.items():

        for item in classes:

            filters = build_filters(item)

            result = execute_count(
                manager,
                filters,
                item["name"],
            )

            key = (
                category,
                item["code"],
            )

            marginals[key] = result["count"]

            records.append({
                "query_type": "MARGINAL",
                "left_category": category,
                "left_code": item["code"],
                "left_name": item["name"],
                **result,
            })

            count = result["count"]

            print(
                f"{item['name']}: "
                f"{count if count is not None else '-'} "
                f"{result['status']}"
            )

    return marginals, records


# ============================================================
# 7. 복합 분류 검증
# ============================================================

def probe_pair(
    manager,
    left,
    right,
    marginals,
):

    pair_type = (
        f"{left['category']}_"
        f"{right['category']}"
    )

    left_count = marginals.get((
        left["category"],
        left["code"],
    ))

    right_count = marginals.get((
        right["category"],
        right["code"],
    ))

    record = {
        "query_type": "JOINT",
        "pair_type": pair_type,
        "left_category": left["category"],
        "left_code": left["code"],
        "left_name": left["name"],
        "right_category": right["category"],
        "right_code": right["code"],
        "right_name": right["name"],
        "left_marginal": left_count,
        "right_marginal": right_count,
        "bound_passed": False,
        "strict_intersection": False,
    }

    if left_count is None or right_count is None:

        record.update({
            "count": None,
            "status": "SKIPPED",
            "attempts": 0,
            "error": "개별 분류 건수 조회 실패",
        })

        return record

    filters = build_filters(left, right)

    result = execute_count(
        manager,
        filters,
        f"{left['name']} × {right['name']}",
    )

    record.update(result)

    if result["status"] != "SUCCESS":
        return record

    count = result["count"]

    upper_bound = min(
        left_count,
        right_count,
    )

    bound_passed = (
        0 <= count <= upper_bound
    )

    # 두 개별 조건보다 모두 좁혀진
    # 실제 양의 교차 조회 사례인지 확인
    strict_intersection = (
        0 < count < upper_bound
    )

    record.update({
        "bound_passed": bound_passed,
        "strict_intersection": (
            strict_intersection
        ),
    })

    if not bound_passed:

        record["status"] = "FAIL"

        record["error"] = (
            "교차 조회 건수가 개별 분류 건수 초과"
        )

    return record


# ============================================================
# 8. 조합 유형별 결과 요약
# ============================================================

def summarize_pair_type(pair_type, records):

    successful = [
        row for row in records
        if row["status"] == "SUCCESS"
    ]

    all_passed = (
        len(records) == 4
        and len(successful) == 4
        and all(
            row["bound_passed"]
            for row in successful
        )
    )

    positive_count = sum(
        row["count"] > 0
        for row in successful
    )

    strict_count = sum(
        row["strict_intersection"]
        for row in successful
    )

    if not all_passed:
        status = "FAIL"

    elif strict_count == 0:
        status = "INCONCLUSIVE"

    else:
        status = "PASS"

    return {
        "pair_type": pair_type,
        "expected_count": 4,
        "actual_count": len(records),
        "success_count": len(successful),
        "positive_count": positive_count,
        "strict_intersection_count": (
            strict_count
        ),
        "status": status,
        "passed": status == "PASS",
    }


# ============================================================
# 9. 결과 저장
# ============================================================

def save_results(records, summary):

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        RESULT_DIR
        / "cross_distribution_probe.csv"
    )

    json_path = (
        RESULT_DIR
        / "cross_distribution_probe_summary.json"
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=CSV_FIELDS,
        )

        writer.writeheader()
        writer.writerows(records)

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    print("\n[파일 저장 완료]")
    print(csv_path.name)
    print(json_path.name)


# ============================================================
# 10. 전체 검증 실행
# ============================================================

def main():

    print("=" * 65)
    print("유물살롱 V2 API 복합 검색 조건 검증")
    print("=" * 65)

    archived_summary = (
        load_distribution_summary()
    )

    archived_population = (
        archived_summary["population"]["start_count"]
    )

    selected = {}

    for category in CATEGORIES:

        records = load_category_records(
            category,
            archived_summary,
        )

        selected[category] = (
            select_probe_classes(records)
        )

    print("\n[검증 대상 분류]")

    for category, classes in selected.items():

        print(CATEGORIES[category]["name"])

        for item in classes:

            print(
                f"  {item['name']} "
                f"({item['code']}): "
                f"{item['count']:,}건"
            )

    manager = ApiRequestManager()

    # 시작 시점 모집단 조회
    start = execute_count(
        manager,
        {
            "nationalityCode": NATIONALITY_CODE,
        },
        "초기 모집단",
    )

    all_records = [
        {
            "query_type": "POPULATION_START",
            **start,
        }
    ]

    if (
        start["status"] != "SUCCESS"
        or not start["count"]
    ):

        print("[FAIL] 초기 모집단 조회 실패")

        return 1

    marginals, marginal_records = (
        collect_marginals(manager, selected)
    )

    all_records.extend(marginal_records)

    pair_summaries = []

    for left_category, right_category in PAIR_TYPES:

        pair_type = (
            f"{left_category}_{right_category}"
        )

        print(f"\n[{pair_type} 복합 분류 검증]")
        print("-" * 60)

        pair_records = []

        for left, right in product(
            selected[left_category],
            selected[right_category],
        ):

            record = probe_pair(
                manager,
                left,
                right,
                marginals,
            )

            pair_records.append(record)

            print(
                f"{record['left_name']} × "
                f"{record['right_name']}: "
                f"{record['count']}건 "
                f"{record['status']}"
            )

        all_records.extend(pair_records)

        pair_summaries.append(
            summarize_pair_type(
                pair_type,
                pair_records,
            )
        )

    # 종료 시점 모집단 조회
    end = execute_count(
        manager,
        {
            "nationalityCode": NATIONALITY_CODE,
        },
        "종료 모집단",
    )

    all_records.append({
        "query_type": "POPULATION_END",
        **end,
    })

    population_consistent = (
        end["status"] == "SUCCESS"
        and start["count"] == end["count"]
    )

    marginal_passed = (
        len(marginals) == 6
        and all(
            count is not None
            and 0 <= count <= start["count"]
            for count in marginals.values()
        )
    )

    pair_passed = all(
        item["passed"]
        for item in pair_summaries
    )

    overall_passed = (
        population_consistent
        and marginal_passed
        and pair_passed
        and not manager.stopped
        and len(all_records) == 16
    )

    summary = {
        "analysis": (
            "V2_CROSS_DISTRIBUTION_PROBE"
        ),
        "population": {
            "archived_count": archived_population,
            "start_count": start["count"],
            "end_count": end["count"],
            "count_consistent": (
                population_consistent
            ),
            "changed_since_distribution": (
                archived_population
                != start["count"]
            ),
        },
        "selected_classes": selected,
        "pair_types": pair_summaries,
        "request_statistics": manager.summary(),
        "validation": {
            "expected_query_count": 16,
            "actual_query_count": len(all_records),
            "marginal_passed": marginal_passed,
            "pair_passed": pair_passed,
            "population_consistent": (
                population_consistent
            ),
            "overall_passed": overall_passed,
        },
    }

    save_results(
        all_records,
        summary,
    )

    print("\n[최종 검증]")

    for key, value in summary[
        "validation"
    ].items():

        print(f"{key}: {value}")

    print(
        "\n최종 복합 검색 조건 검증:",
        "PASS" if overall_passed else "FAIL",
    )

    return 0 if overall_passed else 1


if __name__ == "__main__":

    try:
        raise SystemExit(main())

    except (
        OSError,
        ValidationError,
        ValueError,
        KeyError,
        StopIteration,
    ) as exc:

        print(f"[FAIL] 검증 중단: {exc}")
        raise SystemExit(1)
