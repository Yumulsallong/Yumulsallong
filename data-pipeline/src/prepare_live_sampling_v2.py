
import argparse
import csv
import json
import math
import time

from datetime import datetime, timezone
from pathlib import Path

from emuseum_client import get_codes, get_artifacts
from plan_sampling_v2 import allocate

from build_sampling_plan_v2 import (
    METHOD,
    TARGETS,
    MINIMUM,
    RANDOM_SEED
)


# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "results/v2/sampling"
LIVE_DIR = INPUT_DIR / "live"

KOREA = "PS06001"


# 2. 결과 저장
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


def save_csv(path, rows, fields):

    tmp = path.with_suffix(".tmp")

    with tmp.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


# 3. 기존 표본 수집 계획 불러오기
def load_reference(directory):

    summary = json.loads(
        (
            directory / "sampling_stage_plan_summary.json"
        ).read_text(encoding="utf-8")
    )

    if (
        not summary["overall_passed"]
        or summary["sampling_method"] != METHOD
        or summary["minimum_guarantee"] != MINIMUM
        or [s["target"] for s in summary["stages"]]
        != TARGETS
    ):
        raise ValueError("이전 표본 계획 검증 실패")

    with (
        directory / "sampling_stage_plan.csv"
    ).open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = [
            row for row in csv.DictReader(file)
            if int(row["stage"]) == 1
        ]

    counts = {
        row["material_code"]: int(
            row["reference_population_count"]
        )
        for row in rows
    }

    if len(rows) != 18 or len(counts) != 18:
        raise ValueError("기준 재질 목록 오류")

    return summary, counts


# 4. API 요청 및 재시도 관리
class Requests:

    def __init__(self):

        self.calls = 0

    def call(self, label, func, *args, **kwargs):

        for attempt in range(1, 4):

            self.calls += 1

            try:

                return func(*args, **kwargs)

            except Exception as exc:

                print(
                    f"[RETRY] {label} "
                    f"({attempt}/3): "
                    f"{type(exc).__name__}"
                )

                if attempt == 3:

                    raise RuntimeError(
                        f"API 요청 실패: {label}"
                    ) from None

                time.sleep(2 ** (attempt - 1))

            finally:

                time.sleep(0.5)


# 5. API 페이지 조회 및 검증
def checked_page(
    api,
    page,
    size,
    code=None,
    expected_total=None
):

    filters = {
        "nationalityCode": KOREA
    }

    if code is not None:

        filters["materialCode"] = code

    result = api.call(
        f"{code or '한국'} page={page}",
        get_artifacts,
        page_no=page,
        num_of_rows=size,
        **filters
    )

    total = int(result["total_count"])
    items = result["items"]

    # 모집단 건수 검증
    if total <= 0:

        raise ValueError("모집단 건수 오류")

    if (
        expected_total is not None
        and total != expected_total
    ):

        raise ValueError(
            f"조회 중 건수 변경: {code}"
        )

    # 페이지 번호 검증
    if int(result["page_no"]) != page:

        raise ValueError("반환 페이지 번호 불일치")

    # 예상 반환 행 수 계산
    expected_rows = min(
        size,
        total - (page - 1) * size
    )

    if (
        expected_rows <= 0
        or len(items) != expected_rows
    ):

        raise ValueError("반환 행 수 불일치")

    ids = set()

    # 반환 데이터 품질 검증
    for item in items:

        artifact_id = item.get("id", "")

        if not artifact_id or artifact_id in ids:

            raise ValueError(
                "유물 ID 누락 또는 중복"
            )

        if not item.get(
            "nationalityCode", ""
        ).startswith(KOREA):

            raise ValueError("국적 필터 불일치")

        if code and not item.get(
            "materialCode", ""
        ).startswith(code):

            raise ValueError("재질 필터 불일치")

        ids.add(artifact_id)

    return total, ids


# 6. 최신 모집단 기반 표본 배정 계획
def make_live_plan(
    counts,
    names,
    run_id,
    page_size
):

    rows = []
    previous = {}

    for stage, target in enumerate(TARGETS, start=1):

        quota = allocate(
            counts,
            target,
            METHOD,
            MINIMUM
        )

        for code in sorted(counts):

            before = previous.get(code, 0)

            additional = quota[code] - before

            if (
                additional < 0
                or quota[code] < min(
                    MINIMUM, counts[code]
                )
            ):

                raise ValueError(
                    "누적 배정 검증 실패"
                )

            rows.append({
                "run_id": run_id,
                "stage": stage,
                "target": target,
                "material_code": code,
                "material_name": names[code],
                "population_count": counts[code],
                "page_size": page_size,
                "page_count": math.ceil(
                    counts[code] / page_size
                ),
                "previous_target_count": before,
                "target_count": quota[code],
                "additional_count": additional,
                "random_seed": RANDOM_SEED
            })

        previous = quota

    return rows


# 7. 전체 검증 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--page-size",
        type=int,
        default=10
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=LIVE_DIR
    )

    args = parser.parse_args()

    if args.page_size <= 0:

        parser.error("--page-size must be positive")

    reference, old_counts = load_reference(
        args.input_dir
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    run_id = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S%fZ")

    api = Requests()

    probes = []
    changes = []

    counts = {}
    names = {}

    summary_path = (
        args.output_dir / "sampling_live_summary.json"
    )

    summary = {
        "run_id": run_id,
        "method": METHOD,
        "page_size": args.page_size,
        "reference_population": reference[
            "reference_population"
        ],
        "start_population_count": None,
        "end_population_count": None,
        "population_count_consistent": False,
        "reference_material_count_sum": sum(
            old_counts.values()
        ),
        "live_material_count_sum": None,
        "api_client_invocations": 0,
        "overall_passed": False,
        "status": "RUNNING"
    }

    save_json(summary_path, summary)

    print("=" * 65)
    print("유물살롱 V2 최신 모집단 및 API 접근 검증")
    print("=" * 65)

    # 페이지별 검증 결과 기록
    def probe(code, page, expected_total=None):

        row = {
            "run_id": run_id,
            "material_code": code,
            "material_name": names[code],
            "page_no": page,
            "page_size": args.page_size,
            "population_count": "",
            "returned_count": "",
            "status": "FAIL"
        }

        probes.append(row)

        total, ids = checked_page(
            api,
            page,
            args.page_size,
            code,
            expected_total
        )

        row.update(
            population_count=total,
            returned_count=len(ids),
            status="PASS"
        )

        return total, ids

    try:

        # 7-1. 전체 모집단 시작 건수
        start, _ = checked_page(api, 1, 1)

        summary["start_population_count"] = start

        print(f"한국 유물 시작 건수: {start:,}")

        # 7-2. 최신 재질 분류 코드 조회
        codes = api.call(
            "재질 코드",
            get_codes,
            "PS08"
        )

        names = {
            item["code"]: (
                item.get("nameKr")
                or item.get("name")
            )
            for item in codes
        }

        if (
            len(codes) != 18
            or set(names) != set(old_counts)
        ):

            raise ValueError("재질 분류 코드 변경")

        if any(
            not name for name in names.values()
        ):

            raise ValueError("재질 명칭 누락")

        # 7-3. 재질별 모집단 및 첫 페이지 조회
        seen = set()

        for code in sorted(names):

            count, ids = probe(code, 1)

            if ids & seen:

                probes[-1]["status"] = "FAIL"

                raise ValueError(
                    "탐색 페이지 간 유물 ID 중복"
                )

            seen.update(ids)

            counts[code] = count

            changes.append({
                "run_id": run_id,
                "material_code": code,
                "material_name": names[code],
                "reference_count": old_counts[code],
                "live_count": count,
                "difference": count - old_counts[code]
            })

        summary["live_material_count_sum"] = sum(
            counts.values()
        )

        # 7-4. 중간 및 마지막 페이지 검증
        for code in sorted(names):

            last = math.ceil(
                counts[code] / args.page_size
            )

            pages = sorted(
                {(last + 1) // 2, last} - {1}
            )

            for page in pages:

                _, ids = probe(
                    code,
                    page,
                    counts[code]
                )

                if ids & seen:

                    probes[-1]["status"] = "FAIL"

                    raise ValueError(
                        "탐색 페이지 간 유물 ID 중복"
                    )

                seen.update(ids)

            print(
                f"{names[code]}: "
                f"{counts[code]:,}건 / "
                f"{last:,}페이지 PASS"
            )

        # 7-5. 전체 모집단 종료 건수
        end, _ = checked_page(api, 1, 1)

        summary["end_population_count"] = end

        summary["population_count_consistent"] = (
            start == end
        )

        if start != end:

            raise ValueError(
                "조사 중 한국 유물 전체 건수 변경"
            )

        # 7-6. 최신 모집단 기준 배정 계획 생성
        plan = make_live_plan(
            counts,
            names,
            run_id,
            args.page_size
        )

        save_csv(
            args.output_dir / "sampling_live_plan.csv",
            plan,
            list(plan[0])
        )

        summary["plan_row_count"] = len(plan)
        summary["overall_passed"] = True
        summary["status"] = "PASS"

    except (
        RuntimeError,
        ValueError,
        KeyError,
        TypeError
    ) as exc:

        summary["status"] = "FAIL"

        # API 응답 원문 및 인증키 노출 방지
        summary["error"] = (
            str(exc)
            if isinstance(
                exc, (RuntimeError, ValueError)
            )
            else type(exc).__name__
        )

        print(f"[FAIL] {summary['error']}")

    # 8. 검증 결과 및 변경 내역 저장
    probe_fields = [
        "run_id",
        "material_code",
        "material_name",
        "page_no",
        "page_size",
        "population_count",
        "returned_count",
        "status"
    ]

    change_fields = [
        "run_id",
        "material_code",
        "material_name",
        "reference_count",
        "live_count",
        "difference"
    ]

    save_csv(
        args.output_dir / "sampling_live_probe.csv",
        probes,
        probe_fields
    )

    save_csv(
        args.output_dir / "sampling_population_change.csv",
        changes,
        change_fields
    )

    summary["api_client_invocations"] = api.calls

    summary["probes_total"] = len(probes)

    summary["probes_passed"] = sum(
        row["status"] == "PASS"
        for row in probes
    )

    save_json(summary_path, summary)

    print()
    print("=" * 65)

    print(f"API 클라이언트 호출: {api.calls}")

    print(
        f"페이지 검증: "
        f"{summary['probes_passed']}/{len(probes)}"
    )

    print(
        f"최종 수집 준비 검증: "
        f"{summary['status']}"
    )

    print("=" * 65)

    return 0 if summary["overall_passed"] else 1


if __name__ == "__main__":

    raise SystemExit(main())
