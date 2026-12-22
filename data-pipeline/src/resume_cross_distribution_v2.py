
import argparse
import csv
import json

from datetime import datetime, timezone
from itertools import product

from analyze_distribution_v2 import (
    ApiRequestManager,
    RequestError,
    ValidationError,
    NATIONALITY_CODE,
)

from probe_cross_distribution_v2 import (
    RESULT_DIR,
    execute_count,
    collect_marginals,
    probe_pair,
    load_distribution_summary,
)

from analyze_cross_distribution_v2 import (
    PAIR_TYPES,
    load_current_classes,
    add_distribution_ratios,
    summarize_axis,
    validate_results,
    save_results,
)


# ============================================================
# 1. 체크포인트 파일 읽기
# ============================================================

def load_checkpoint(pair_type):

    original_csv = (
        RESULT_DIR
        / f"{pair_type}_distribution.csv"
    )

    original_json = (
        RESULT_DIR
        / f"{pair_type}_distribution_summary.json"
    )

    recovered_csv = (
        RESULT_DIR
        / f"{pair_type}_recovered_distribution.csv"
    )

    recovered_json = (
        RESULT_DIR
        / f"{pair_type}_recovered_distribution_summary.json"
    )

    # 이전 재수집 결과가 존재하면 해당 결과부터 이어서 실행
    if recovered_csv.exists() != recovered_json.exists():
        raise ValidationError(
            "재수집 체크포인트 파일 불일치"
        )

    if recovered_csv.exists():

        csv_path = recovered_csv
        json_path = recovered_json

    else:

        csv_path = original_csv
        json_path = original_json

    with csv_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        records = list(
            csv.DictReader(file)
        )

    with json_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        summary = json.load(file)

    print(f"체크포인트: {csv_path.name}")

    return records, summary


# ============================================================
# 2. 기존 조합 무결성 검증
# ============================================================

def validate_checkpoint(
    records,
    summary,
    pair_type,
):

    validation = summary["validation"]

    expected_count = validation["expected_count"]

    if len(records) != expected_count:

        raise ValidationError(
            "기존 조합 개수 불일치"
        )

    indexed = {}

    for row in records:

        if row["pair_type"] != pair_type:

            raise ValidationError(
                "교차 분포 유형 불일치"
            )

        key = (
            row["left_code"],
            row["right_code"],
        )

        if key in indexed:

            raise ValidationError(
                f"중복 조합: {key}"
            )

        if row["status"] not in {
            "SUCCESS",
            "FAIL",
            "SKIPPED",
        }:

            raise ValidationError(
                f"유효하지 않은 상태: {key}"
            )

        indexed[key] = row

    success_count = sum(
        row["status"] == "SUCCESS"
        for row in records
    )

    if success_count != validation["success_count"]:

        raise ValidationError(
            "기존 성공 건수와 요약 파일 불일치"
        )

    return indexed


# ============================================================
# 3. 기존 개별 분류 건수 추출
# ============================================================

def load_old_marginals(summary):

    marginals = {}

    for row in summary["marginals"]:

        if row["status"] != "SUCCESS":

            raise ValidationError(
                "기존 개별 분류 조회 실패 존재"
            )

        key = (
            row["left_category"],
            row["left_code"],
        )

        if key in marginals:

            raise ValidationError(
                f"중복 개별 분류: {key}"
            )

        marginals[key] = int(row["count"])

    return marginals


# ============================================================
# 4. 기존 성공 레코드 복원 및 검증
# ============================================================

def restore_success_record(
    row,
    left,
    right,
    marginals,
    population,
):

    left_count = marginals[(
        left["category"],
        left["code"],
    )]

    right_count = marginals[(
        right["category"],
        right["code"],
    )]

    count = int(row["count"])

    if (
        int(row["left_marginal"]) != left_count
        or int(row["right_marginal"]) != right_count
    ):

        raise ValidationError(
            "기존 레코드의 개별 분류 건수 불일치"
        )

    if not (
        0 <= count <= min(
            left_count,
            right_count,
        )
    ):

        raise ValidationError(
            "기존 교차 조회 건수 범위 오류"
        )

    restored = {
        **row,
        "left_name": left["name"],
        "right_name": right["name"],
        "count": count,
        "left_marginal": left_count,
        "right_marginal": right_count,
        "attempts": int(row["attempts"]),
        "bound_passed": True,
        "strict_intersection": (
            0 < count
            < min(left_count, right_count)
        ),
        "status": "SUCCESS",
        "error": "",
    }

    return add_distribution_ratios(
        restored,
        population,
    )


# ============================================================
# 5. 실패 및 미실행 조합 재수집
# ============================================================

def resume_collection(
    manager,
    old_records,
    left_classes,
    right_classes,
    marginals,
    population,
):

    records = []

    reused_count = 0
    recovered_count = 0
    retry_target_count = 0

    expected_keys = {
        (left["code"], right["code"])
        for left, right in product(
            left_classes,
            right_classes,
        )
    }

    if expected_keys != set(old_records):

        raise ValidationError(
            "현재 분류 조합과 체크포인트 불일치"
        )

    for left, right in product(
        left_classes,
        right_classes,
    ):

        key = (
            left["code"],
            right["code"],
        )

        previous = old_records[key]

        if previous["status"] == "SUCCESS":

            record = restore_success_record(
                previous,
                left,
                right,
                marginals,
                population,
            )

            reused_count += 1

        else:

            retry_target_count += 1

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

            if record["status"] == "SUCCESS":
                recovered_count += 1

            print(
                f"[재수집 {retry_target_count}] "
                f"{left['name']} × {right['name']}: "
                f"{record['count']}건 "
                f"{record['status']}"
            )

        records.append(record)

    return records, {
        "reused_count": reused_count,
        "retry_target_count": retry_target_count,
        "recovered_count": recovered_count,
    }


# ============================================================
# 6. 재수집 실행
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pair",
        required=True,
        choices=list(PAIR_TYPES),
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
    print("유물살롱 V2 교차 분포 이어서 수집")
    print("=" * 65)

    previous_records, previous_summary = (
        load_checkpoint(pair_type)
    )

    old_records = validate_checkpoint(
        previous_records,
        previous_summary,
        pair_type,
    )

    old_population = (
        previous_summary["population"]["start_count"]
    )

    old_marginals = load_old_marginals(
        previous_summary
    )

    previous_success = sum(
        row["status"] == "SUCCESS"
        for row in previous_records
    )

    retry_count = (
        len(previous_records)
        - previous_success
    )

    print(f"기존 전체 조합: {len(previous_records)}")
    print(f"기존 성공 조합: {previous_success}")
    print(f"재사용 대상: {previous_success}")
    print(f"재수집 대상: {retry_count}")

    if previous_summary["validation"]["overall_passed"]:

        print("\n이미 검증 완료된 데이터입니다.")
        return 0

    # 모집단 건수 재확인
    manager = ApiRequestManager()

    start = execute_count(
        manager,
        {
            "nationalityCode": NATIONALITY_CODE,
        },
        "재수집 시작 모집단",
    )

    if start["status"] != "SUCCESS":

        raise ValidationError(
            "모집단 조회 실패. "
            "API 상태 및 호출 한도 확인 필요"
        )

    population_start = start["count"]

    if population_start != old_population:

        raise ValidationError(
            f"모집단 변경 감지: "
            f"{old_population:,} → "
            f"{population_start:,}. "
            "기존 결과와 자동 병합하지 않습니다."
        )

    print(
        f"\n모집단 건수 일치: "
        f"{population_start:,}건"
    )

    # 최신 분류 코드 확인
    archived_summary = (
        load_distribution_summary()
    )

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

    # 개별 분류 건수 재조회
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

    if marginals != old_marginals:

        raise ValidationError(
            "개별 분류 건수 변경 또는 조회 실패. "
            "기존 결과와 자동 병합하지 않습니다."
        )

    print("\n개별 분류 건수 일치: PASS")

    # 성공 결과 재사용 + 실패 결과 재수집
    records, recovery_stats = resume_collection(
        manager,
        old_records,
        left_classes,
        right_classes,
        marginals,
        population_start,
    )

    # 재수집 종료 모집단 조회
    end = execute_count(
        manager,
        {
            "nationalityCode": NATIONALITY_CODE,
        },
        "재수집 종료 모집단",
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

    joint_count_sum = sum(
        row["count"] for row in successful
    )

    top_combinations = sorted(
        successful,
        key=lambda row: (
            -row["count"],
            row["left_code"],
            row["right_code"],
        ),
    )[:10]

    # 이전 수집의 종료 시점이 검증되지 않았다는 사실을 보존
    original_end_verified = (
        previous_summary.get(
            "recovery", {}
        ).get(
            "original_end_verified",
            previous_summary["population"][
                "count_consistent"
            ],
        )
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
        "recovery": {
            **recovery_stats,
            "original_end_verified": (
                original_end_verified
            ),
            "population_matches_checkpoint": True,
            "marginals_match_checkpoint": True,
            "single_snapshot_guaranteed": False,
        },
        "request_statistics": manager.summary(),
        "marginals": marginal_records,
        "joint_count_sum": joint_count_sum,
        "joint_count_sum_ratio": (
            round(
                joint_count_sum
                / population_start
                * 100,
                6,
            )
            if validation["all_queries_passed"]
            else None
        ),
        "left_axis_summary": left_summary,
        "right_axis_summary": right_summary,
        "top_combinations": top_combinations,
        "validation": validation,
    }

    # 기존 결과는 덮어쓰지 않는다.
    save_results(
        f"{pair_type}_recovered",
        records,
        summary,
    )

    print("\n[재수집 결과]")

    for key, value in recovery_stats.items():
        print(f"{key}: {value}")

    print("\n[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    print("\n[API 호출 통계]")

    for key, value in manager.summary().items():
        print(f"{key}: {value}")

    print(
        "\n최종 재수집 검증:",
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
        RequestError,
        ValidationError,
    ) as exc:

        print(f"[FAIL] 재수집 중단: {exc}")

        raise SystemExit(1)
