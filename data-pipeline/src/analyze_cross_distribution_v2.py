
import argparse
import csv
import json

from datetime import datetime, timezone
from itertools import product

from analyze_distribution_v2 import (
    ApiRequestManager,
    RequestError,
    ValidationError,
    fetch_category_codes,
    NATIONALITY_CODE,
)

from probe_cross_distribution_v2 import (
    RESULT_DIR,
    CATEGORIES,
    CSV_FIELDS,
    load_distribution_summary,
    load_category_records,
    execute_count,
    collect_marginals,
    probe_pair,
)


# ============================================================
# 1. 기본 설정
# ============================================================

PARENT_CODES = {
    "era": "PS06001",
    "material": "PS08",
    "purpose": "PS09",
}

PAIR_TYPES = {
    "era_material": ("era", "material"),
    "material_purpose": ("material", "purpose"),
}

OUTPUT_FIELDS = CSV_FIELDS + [
    "population_ratio",
    "left_conditional_ratio",
    "right_conditional_ratio",
]


# ============================================================
# 2. 최신 분류 코드 조회 및 검증
# ============================================================

def load_current_classes(
    manager,
    category,
    archived_summary,
):

    archived_records = load_category_records(
        category,
        archived_summary,
    )

    current_records = fetch_category_codes(
        manager,
        PARENT_CODES[category],
    )

    archived_codes = {
        row["code"] for row in archived_records
    }

    current_codes = {
        row["code"] for row in current_records
    }

    if archived_codes != current_codes:

        raise ValidationError(
            f"{category} 분류 코드 변경 감지. "
            "STEP 03 분포 재조사 필요"
        )

    return [
        {
            "category": category,
            "code": item["code"],
            "name": item["name"],
        }
        for item in current_records
    ]


# ============================================================
# 3. 비율 계산
# ============================================================

def calculate_ratio(count, denominator):

    if (
        count is None
        or denominator is None
        or denominator <= 0
    ):
        return None

    return round(
        count / denominator * 100,
        6,
    )


def add_distribution_ratios(
    record,
    population,
):

    count = (
        record["count"]
        if record["status"] == "SUCCESS"
        else None
    )

    record["population_ratio"] = (
        calculate_ratio(
            count,
            population,
        )
    )

    record["left_conditional_ratio"] = (
        calculate_ratio(
            count,
            record["left_marginal"],
        )
    )

    record["right_conditional_ratio"] = (
        calculate_ratio(
            count,
            record["right_marginal"],
        )
    )

    return record


# ============================================================
# 4. 전체 교차 분포 조사
# ============================================================

def collect_cross_distribution(
    manager,
    left_classes,
    right_classes,
    marginals,
    population,
):

    records = []

    expected_count = (
        len(left_classes)
        * len(right_classes)
    )

    for index, (left, right) in enumerate(
        product(
            left_classes,
            right_classes,
        ),
        start=1,
    ):

        record = probe_pair(
            manager,
            left,
            right,
            marginals,
        )

        record = add_distribution_ratios(
            record,
            population,
        )

        records.append(record)

        count = record["count"]

        count_text = (
            f"{count:,}"
            if count is not None
            else "-"
        )

        print(
            f"[{index}/{expected_count}] "
            f"{left['name']} × {right['name']}: "
            f"{count_text}건 "
            f"{record['status']}"
        )

    return records


# ============================================================
# 5. 각 분류 방향의 교차 분포 합계 검증
# ============================================================

def summarize_axis(
    records,
    classes,
    marginals,
    side,
):

    summaries = []

    for item in classes:

        code = item["code"]

        grouped = [
            row for row in records
            if row[f"{side}_code"] == code
        ]

        successful = [
            row for row in grouped
            if row["status"] == "SUCCESS"
        ]

        complete = (
            bool(grouped)
            and len(grouped) == len(successful)
        )

        marginal_count = marginals.get((
            item["category"],
            code,
        ))

        count_sum = sum(
            row["count"] for row in successful
        )

        difference = (
            marginal_count - count_sum
            if complete
            and marginal_count is not None
            else None
        )

        # 분류별 조회 건수 합계는 중복 가능성이
        # 있으므로 실제 결측 건수로 해석하지 않는다.

        summaries.append({
            "category": item["category"],
            "code": code,
            "name": item["name"],
            "marginal_count": marginal_count,
            "expected_cell_count": len(grouped),
            "success_cell_count": len(successful),
            "joint_count_sum": count_sum,
            "count_difference": difference,
            "classified_count_sum_ratio": (
                calculate_ratio(
                    count_sum,
                    marginal_count,
                )
                if complete else None
            ),
            "complete": complete,
        })

    return summaries


# ============================================================
# 6. 교차 분포 결과 검증
# ============================================================

def validate_results(
    records,
    left_classes,
    right_classes,
    marginals,
    population_start,
    population_end,
    manager,
):

    expected_keys = {
        (left["code"], right["code"])
        for left, right in product(
            left_classes,
            right_classes,
        )
    }

    actual_keys = {
        (
            row["left_code"],
            row["right_code"],
        )
        for row in records
    }

    successful = [
        row for row in records
        if row["status"] == "SUCCESS"
    ]

    expected_count = len(expected_keys)

    row_count_passed = (
        len(records) == expected_count
    )

    unique_pair_passed = (
        len(actual_keys) == len(records)
    )

    pair_set_passed = (
        expected_keys == actual_keys
    )

    all_queries_passed = (
        len(successful) == expected_count
    )

    bound_passed = (
        all_queries_passed
        and all(
            row["bound_passed"]
            for row in successful
        )
    )

    expected_marginal_count = (
        len(left_classes)
        + len(right_classes)
    )

    marginal_passed = (
        len(marginals) == expected_marginal_count
        and all(
            count is not None
            and 0 <= count <= population_start
            for count in marginals.values()
        )
    )

    population_consistent = (
        population_end is not None
        and population_start == population_end
    )

    overall_passed = all([
        row_count_passed,
        unique_pair_passed,
        pair_set_passed,
        all_queries_passed,
        bound_passed,
        marginal_passed,
        population_consistent,
        not manager.stopped,
    ])

    return {
        "expected_count": expected_count,
        "actual_count": len(records),
        "unique_pair_count": len(actual_keys),
        "success_count": len(successful),
        "failed_count": sum(
            row["status"] == "FAIL"
            for row in records
        ),
        "skipped_count": sum(
            row["status"] == "SKIPPED"
            for row in records
        ),
        "zero_count": sum(
            row["count"] == 0
            for row in successful
        ),
        "positive_count": sum(
            row["count"] > 0
            for row in successful
        ),
        "row_count_passed": row_count_passed,
        "unique_pair_passed": unique_pair_passed,
        "pair_set_passed": pair_set_passed,
        "all_queries_passed": all_queries_passed,
        "bound_passed": bound_passed,
        "marginal_passed": marginal_passed,
        "population_consistent": population_consistent,
        "overall_passed": overall_passed,
    }


# ============================================================
# 7. 결과 저장
# ============================================================

def save_results(pair_type, records, summary):

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        RESULT_DIR
        / f"{pair_type}_distribution.csv"
    )

    json_path = (
        RESULT_DIR
        / f"{pair_type}_distribution_summary.json"
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=OUTPUT_FIELDS,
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
# 8. 전체 분석 실행
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pair",
        choices=list(PAIR_TYPES),
        required=True,
        help="교차 분포 분석 대상",
    )

    args = parser.parse_args()

    pair_type = args.pair

    left_category, right_category = (
        PAIR_TYPES[pair_type]
    )

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    print("=" * 65)
    print("유물살롱 V2 전체 교차 분포 분석")
    print("=" * 65)

    print(
        f"분석 대상: "
        f"{CATEGORIES[left_category]['name']} × "
        f"{CATEGORIES[right_category]['name']}"
    )

    archived_summary = (
        load_distribution_summary()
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

    if (
        start["status"] != "SUCCESS"
        or not start["count"]
    ):
        raise ValidationError(
            "초기 모집단 조회 실패"
        )

    population_start = start["count"]

    print(
        f"전체 모집단: "
        f"{population_start:,}건"
    )

    # 현재 분류 코드 조회 및 기존 코드 검증
    left_classes = load_current_classes(
        manager,
        left_category,
        archived_summary,
    )

    right_classes = load_current_classes(
        manager,
        right_category,
        archived_summary,
    )

    expected_count = (
        len(left_classes)
        * len(right_classes)
    )

    print(f"전체 조합 수: {expected_count}")

    # 방향별 개별 분류 건수 조회
    selected = {
        left_category: left_classes,
        right_category: right_classes,
    }

    marginals, marginal_records = (
        collect_marginals(
            manager,
            selected,
        )
    )

    # 전체 교차 분포 조사
    print("\n[교차 분포 조회]")
    print("-" * 60)

    records = collect_cross_distribution(
        manager,
        left_classes,
        right_classes,
        marginals,
        population_start,
    )

    # 종료 시점 모집단 조회
    end = execute_count(
        manager,
        {
            "nationalityCode": NATIONALITY_CODE,
        },
        "종료 모집단",
    )

    population_end = end["count"]

    validation = validate_results(
        records,
        left_classes,
        right_classes,
        marginals,
        population_start,
        population_end,
        manager,
    )

    # 좌측 및 우측 기준 합계 검증
    left_summary = summarize_axis(
        records,
        left_classes,
        marginals,
        side="left",
    )

    right_summary = summarize_axis(
        records,
        right_classes,
        marginals,
        side="right",
    )

    successful = [
        row for row in records
        if row["status"] == "SUCCESS"
    ]

    top_combinations = sorted(
        successful,
        key=lambda row: (
            -row["count"],
            row["left_code"],
            row["right_code"],
        ),
    )[:10]

    joint_count_sum = sum(
        row["count"] for row in successful
    )

    summary = {
        "analysis_version": "V2",
        "pair_type": pair_type,
        "started_at": started_at,
        "finished_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "left_class_count": len(left_classes),
        "right_class_count": len(right_classes),
        "population": {
            "start_count": population_start,
            "end_count": population_end,
            "count_consistent": validation[
                "population_consistent"
            ],
        },
        "request_statistics": manager.summary(),
        "marginals": marginal_records,
        "joint_count_sum": joint_count_sum,
        "joint_count_sum_ratio": (
            calculate_ratio(
                joint_count_sum,
                population_start,
            )
            if validation["all_queries_passed"]
            else None
        ),
        "left_axis_summary": left_summary,
        "right_axis_summary": right_summary,
        "top_combinations": top_combinations,
        "validation": validation,
    }

    save_results(
        pair_type,
        records,
        summary,
    )

    print("\n[상위 10개 교차 분류]")

    for row in top_combinations:

        print(
            f"{row['left_name']} × "
            f"{row['right_name']}: "
            f"{row['count']:,}건"
        )

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[API 호출 통계]")

    for key, value in manager.summary().items():
        print(f"{key}: {value}")

    print(
        "\n최종 교차 분포 분석:",
        "PASS"
        if validation["overall_passed"]
        else "FAIL",
    )

    return (
        0
        if validation["overall_passed"]
        else 1
    )


if __name__ == "__main__":

    try:
        raise SystemExit(main())

    except (
        OSError,
        ValueError,
        KeyError,
        StopIteration,
        RequestError,
        ValidationError,
    ) as exc:

        print(f"[FAIL] 교차 분포 분석 중단: {exc}")

        raise SystemExit(1)
