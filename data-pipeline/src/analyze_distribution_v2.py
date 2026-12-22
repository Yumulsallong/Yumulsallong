
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from emuseum_client import get_codes, get_artifacts


# ============================================================
# 1. 기본 설정
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results" / "v2" / "distribution"

NATIONALITY_CODE = "PS06001"

# 지수 백오프 설정
REQUEST_INTERVAL = 0.5  # 모든 요청 이후 적용하는 기본 대기 시간
MAX_ATTEMPTS = 3    # 최초 요청을 포함한 최대 시도 횟수
RETRY_DELAY = 1.0   # 재시도 대기 시간의 기본값
MAX_CONSECUTIVE_FAILURES = 3

CODE_PAGE_SIZE = 100
MAX_CODE_PAGES = 20

CATEGORIES = [
    {
        "key": "era",
        "name": "시대",
        "parent_code": "PS06001",
        "filter_name": "nationalityCode",
    },
    {
        "key": "material",
        "name": "재질",
        "parent_code": "PS08",
        "filter_name": "materialCode",
    },
    {
        "key": "purpose",
        "name": "용도",
        "parent_code": "PS09",
        "filter_name": "purposeCode",
    },
]

CSV_FIELDS = [
    "category",
    "code",
    "name",
    "count",
    "ratio",
    "status",
    "returned_count",
    "attempts",
    "error",
]


# ============================================================
# 2. 예외 정의
# ============================================================

class ValidationError(RuntimeError):
    pass


class RequestError(RuntimeError):

    def __init__(self, message, attempts=0):
        super().__init__(message)
        self.attempts = attempts


# ============================================================
# 3. API 요청 및 재시도 관리
# ============================================================

class ApiRequestManager:

    def __init__(self):
        self.request_count = 0
        self.retry_count = 0
        self.success_count = 0
        self.failed_request_count = 0
        self.consecutive_failures = 0
        self.stopped = False

    def execute(self, operation, label):

        if self.stopped:
            raise RequestError(
                "연속 요청 실패로 API 호출 중단",
                attempts=0,
            )

        last_error = ""

        for attempt in range(1, MAX_ATTEMPTS + 1):

            self.request_count += 1

            if attempt > 1:
                self.retry_count += 1

            try:
                result = operation()

                self.success_count += 1
                self.consecutive_failures = 0

                return result, attempt

            except Exception as exc:

                self.failed_request_count += 1

                # 외부 예외의 원문에는 API 인증키가 포함될
                # 가능성이 있으므로 그대로 출력하지 않는다.
                if isinstance(exc, ValidationError):
                    last_error = str(exc)
                else:
                    last_error = type(exc).__name__

                print(
                    f"[RETRY] {label} "
                    f"({attempt}/{MAX_ATTEMPTS}) "
                    f"{last_error}"
                )

                # 실제 백오프 구현 부분
                if attempt < MAX_ATTEMPTS:
                    time.sleep(
                        RETRY_DELAY * (2 ** (attempt - 1))
                    )

            finally:
                time.sleep(REQUEST_INTERVAL)

        # 서킷 브레이커 패턴의 중단 개념을 단순하게 적용
        self.consecutive_failures += 1

        if (
            self.consecutive_failures
            >= MAX_CONSECUTIVE_FAILURES
        ):
            self.stopped = True

            print("[STOP] 연속 요청 실패로 추가 API 호출을 중단합니다.")

        raise RequestError(
            last_error,
            attempts=MAX_ATTEMPTS,
        )

    def summary(self):
        return {
            "client_invocation_count": self.request_count,
            "retry_count": self.retry_count,
            "successful_invocation_count": self.success_count,
            "failed_invocation_count": self.failed_request_count,
            "stopped": self.stopped,
        }


# ============================================================
# 4. 유물 목록 조회 및 응답 검증
# ============================================================

def query_artifact_count(filters):

    result = get_artifacts(
        page_no=1,
        num_of_rows=1,
        **filters,
    )

    count = result.get("total_count")
    items = result.get("items")

    if type(count) is not int or count < 0:
        raise ValidationError(
            "유효하지 않은 전체 조회 건수"
        )

    if not isinstance(items, list):
        raise ValidationError(
            "반환 데이터 형식 오류"
        )

    expected_returned_count = min(count, 1)

    if len(items) != expected_returned_count:
        raise ValidationError(
            "전체 조회 건수와 반환 건수 불일치"
        )

    for artifact in items:

        if not isinstance(artifact, dict):
            raise ValidationError("유물 레코드 형식 오류")

        if not artifact.get("id"):
            raise ValidationError("유물 ID 누락")

        for key, value in filters.items():

            actual = str(
                artifact.get(key) or ""
            ).strip()

            if not actual.startswith(value):
                raise ValidationError(
                    f"분류 필터 불일치: {key}"
                )

    return {
        "count": count,
        "returned_count": len(items),
    }


def query_total_count(manager):

    result, attempts = manager.execute(
        lambda: query_artifact_count({
            "nationalityCode": NATIONALITY_CODE,
        }),
        label="한국 유물 전체 건수",
    )

    count = result["count"]

    if count <= 0:
        raise ValidationError(
            "전체 모집단 건수가 0 이하입니다."
        )

    return count


# ============================================================
# 5. 분류 코드 페이지네이션
# ============================================================

def fetch_category_codes(manager, parent_code):

    records = []
    seen_codes = set()

    for page_no in range(1, MAX_CODE_PAGES + 1):

        def fetch_page():

            items = get_codes(
                parent_code=parent_code,
                page_no=page_no,
                num_of_rows=CODE_PAGE_SIZE,
            )

            if not isinstance(items, list):
                raise ValidationError(
                    "분류 코드 응답 형식 오류"
                )

            if len(items) > CODE_PAGE_SIZE:
                raise ValidationError(
                    "페이지당 코드 건수 초과"
                )

            if page_no == 1 and not items:
                raise ValidationError(
                    "분류 코드 조회 결과 없음"
                )

            page_codes = set()
            normalized = []

            for item in items:

                code = str(
                    item.get("code") or ""
                ).strip()

                name = str(
                    item.get("nameKr")
                    or item.get("name")
                    or ""
                ).strip()

                actual_parent = str(
                    item.get("parentCode") or ""
                ).strip()

                if not code or not name:
                    raise ValidationError(
                        "분류 코드 또는 명칭 누락"
                    )

                if (
                    code == parent_code
                    or not code.startswith(parent_code)
                ):
                    raise ValidationError(
                        "하위 분류 코드 불일치"
                    )

                if (
                    actual_parent
                    and actual_parent != parent_code
                ):
                    raise ValidationError(
                        "상위 분류 코드 불일치"
                    )

                if (
                    code in seen_codes
                    or code in page_codes
                ):
                    raise ValidationError(
                        "분류 코드 중복"
                    )

                page_codes.add(code)

                normalized.append({
                    "code": code,
                    "name": name,
                })

            return normalized

        page_records, _ = manager.execute(
            fetch_page,
            label=f"분류 코드 {parent_code} page={page_no}",
        )

        records.extend(page_records)

        seen_codes.update(
            item["code"] for item in page_records
        )

        if len(page_records) < CODE_PAGE_SIZE:
            return records

    raise ValidationError(
        "분류 코드 최대 페이지 수 초과"
    )


# ============================================================
# 6. 분류별 데이터 분포 조사
# ============================================================

def analyze_distribution(
    manager,
    category_config,
    total_count,
):

    category = category_config["name"]
    parent_code = category_config["parent_code"]
    filter_name = category_config["filter_name"]

    records = []

    print()
    print(f"[{category} 데이터 분포 조사]")
    print("-" * 60)

    try:
        codes = fetch_category_codes(
            manager,
            parent_code,
        )

    except (RequestError, ValidationError) as exc:

        print(f"[FAIL] {category} 분류 코드 조회: {exc}")

        return records, {
            "category": category,
            "code_fetch_passed": False,
            "error": str(exc),
        }

    print(f"전체 분류 수: {len(codes)}")

    for index, item in enumerate(codes, start=1):

        code = item["code"]
        name = item["name"]

        filters = {
            "nationalityCode": NATIONALITY_CODE,
        }

        filters[filter_name] = code

        record = {
            "category": category,
            "code": code,
            "name": name,
            "count": None,
            "ratio": None,
            "status": "FAIL",
            "returned_count": None,
            "attempts": 0,
            "error": "",
        }

        try:

            result, attempts = manager.execute(
                lambda: query_artifact_count(filters),
                label=f"{category}/{name}",
            )

            count = result["count"]

            ratio = round(
                count / total_count * 100,
                4,
            )

            record.update({
                "count": count,
                "ratio": ratio,
                "status": "SUCCESS",
                "returned_count": result[
                    "returned_count"
                ],
                "attempts": attempts,
            })

            print(
                f"[{index}/{len(codes)}] "
                f"{name}: {count:,}건 "
                f"({ratio:.4f}%) PASS"
            )

        except RequestError as exc:

            status = (
                "SKIPPED"
                if exc.attempts == 0
                else "FAIL"
            )

            record.update({
                "status": status,
                "attempts": exc.attempts,
                "error": str(exc),
            })

            print(
                f"[{status}] {name}: {exc}"
            )

        records.append(record)

    records.sort(
        key=lambda row: (
            row["count"] is None,
            -(row["count"] or 0),
            row["code"],
        )
    )

    return records, {
        "category": category,
        "code_fetch_passed": True,
        "expected_count": len(codes),
        "error": "",
    }


# ============================================================
# 7. 분류별 조사 결과 검증
# ============================================================

def summarize_distribution(
    records,
    metadata,
    total_start,
    total_end,
):

    successful = [
        row for row in records
        if row["status"] == "SUCCESS"
    ]

    failed_count = sum(
        row["status"] == "FAIL"
        for row in records
    )

    skipped_count = sum(
        row["status"] == "SKIPPED"
        for row in records
    )

    # 성공 분류 건수 합계
    count_sum = sum(
        row["count"] for row in successful
    )

    unique_code_count = len({
        row["code"] for row in records
    })

    expected_count = metadata.get(
        "expected_count", 0
    )

    complete = (
        metadata["code_fetch_passed"]
        and expected_count > 0
        and len(records) == expected_count
        and len(successful) == expected_count
        and unique_code_count == expected_count
    )

    population_upper_bound = max(
        total_start,
        total_end or total_start,
    )

    count_range_passed = all(
        0 <= row["count"] <= population_upper_bound
        for row in successful
    )

    passed = complete and count_range_passed

    return {
        "category": metadata["category"],
        "code_fetch_passed": metadata[
            "code_fetch_passed"
        ],
        "expected_count": expected_count,
        "actual_count": len(records),
        "unique_code_count": unique_code_count,
        "success_count": len(successful),
        "failed_count": failed_count,
        "skipped_count": skipped_count,
        "successful_count_sum": count_sum,
        "complete": complete,
        "count_range_passed": count_range_passed,

        # 전체 분류 조사 성공 시에만 계산
        # 모집단과의 차이 및 비율 계산
        "population_count_difference": (
            total_start - count_sum
            if complete else None
        ),

        "classified_count_sum_ratio": (
            round(count_sum / total_start * 100, 4)
            if complete else None
        ),

        "error": metadata["error"],
        "passed": passed,
    }


# ============================================================
# 8. 결과 파일 저장
# ============================================================

def save_distribution(records, filename):

    output_path = RESULT_DIR / filename

    with output_path.open(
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

    print(f"파일 저장 완료: {filename}")


def save_json(data, filename):

    output_path = RESULT_DIR / filename

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    print(f"파일 저장 완료: {filename}")


# ============================================================
# 9. 전체 분포 조사 실행
# ============================================================

def main():

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manager = ApiRequestManager()

    started_at = datetime.now(
        timezone.utc
    ).isoformat()

    print("=" * 65)
    print("유물살롱 V2 전체 유물 데이터 분포 조사")
    print("=" * 65)

    try:
        total_start = query_total_count(manager)

    except (RequestError, ValidationError) as exc:

        print(f"[FAIL] 초기 모집단 조회 실패: {exc}")

        return 1

    print(
        f"한국 유물 전체 건수: "
        f"{total_start:,}건"
    )

    category_results = []

    for category_config in CATEGORIES:

        records, metadata = analyze_distribution(
            manager,
            category_config,
            total_start,
        )

        filename = (
            f"{category_config['key']}"
            "_distribution.csv"
        )

        save_distribution(
            records,
            filename,
        )

        category_results.append(
            (records, metadata)
        )

    # 분석 종료 시점 모집단 재조회
    total_end = None

    try:
        total_end = query_total_count(manager)

    except (RequestError, ValidationError) as exc:

        print(f"[FAIL] 종료 모집단 조회 실패: {exc}")

    population_count_consistent = (
        total_end is not None
        and total_start == total_end
    )

    summaries = []

    for records, metadata in category_results:

        summary = summarize_distribution(
            records,
            metadata,
            total_start,
            total_end,
        )

        summaries.append(summary)

    all_categories_passed = all(
        summary["passed"]
        for summary in summaries
    )

    overall_passed = (
        all_categories_passed
        and population_count_consistent
        and not manager.stopped
    )

    validation = {
        "category_count": len(summaries),
        "total_class_count": sum(
            row["actual_count"]
            for row in summaries
        ),
        "success_count": sum(
            row["success_count"]
            for row in summaries
        ),
        "failed_count": sum(
            row["failed_count"]
            for row in summaries
        ),
        "skipped_count": sum(
            row["skipped_count"]
            for row in summaries
        ),
        "all_categories_passed": (
            all_categories_passed
        ),
        "population_count_consistent": (
            population_count_consistent
        ),
        "overall_passed": overall_passed,
    }

    finished_at = datetime.now(
        timezone.utc
    ).isoformat()

    output_summary = {
        "analysis_version": "V2",
        "source": "EMUSEUM",
        "nationality_code": NATIONALITY_CODE,
        "started_at": started_at,
        "finished_at": finished_at,
        "population": {
            "start_count": total_start,
            "end_count": total_end,
            "count_change": (
                total_end - total_start
                if total_end is not None
                else None
            ),
            "count_consistent": (
                population_count_consistent
            ),
        },
        "request_statistics": manager.summary(),
        "categories": summaries,
        "validation": validation,
    }

    print()
    print("=" * 65)
    print("모집단 총건수 검증")
    print("=" * 65)

    print(f"시작 시점: {total_start:,}건")

    print(
        "종료 시점: "
        + (
            f"{total_end:,}건"
            if total_end is not None
            else "조회 실패"
        )
    )

    print(
        "총건수 일치:",
        population_count_consistent,
    )

    print()
    print("[분류별 합계 분석]")

    for summary in summaries:

        print(
            f"\n{summary['category']}"
        )

        print(
            "  성공 분류:",
            summary["success_count"],
        )

        print(
            "  실패 분류:",
            summary["failed_count"],
        )

        print(
            "  미실행 분류:",
            summary["skipped_count"],
        )

        print(
            "  성공 분류 건수 합계:",
            f"{summary['successful_count_sum']:,}",
        )

        print(
            "  전체 모집단과의 차이:",
            summary[
                "population_count_difference"
            ],
        )

        print(
            "  모집단 대비 합계 비율:",
            summary[
                "classified_count_sum_ratio"
            ],
        )

        print(
            "  검증:",
            "PASS" if summary["passed"]
            else "FAIL",
        )

    print()
    print("[API 호출 통계]")

    for key, value in manager.summary().items():
        print(f"{key}: {value}")

    print()
    print("[최종 검증]")

    for key, value in validation.items():
        print(f"{key}: {value}")

    save_json(
        output_summary,
        "distribution_summary.json",
    )

    print("=" * 65)

    print(
        "최종 분포 조사 결과:",
        "PASS" if overall_passed
        else "FAIL",
    )

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
