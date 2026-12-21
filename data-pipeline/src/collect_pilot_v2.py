
import argparse
import csv
import hashlib
import json
import time

from collections import defaultdict, Counter
from pathlib import Path

from emuseum_client import get_artifacts


# 1. 경로 및 수집 설정
BASE_DIR = Path(__file__).resolve().parent.parent

LIVE_DIR = BASE_DIR / "results/v2/sampling/live"
INDEX_DIR = BASE_DIR / "results/v2/sampling/indices"

RAW_DIR = BASE_DIR / "data/raw/v2/collection"
RESULT_DIR = BASE_DIR / "results/v2/collection"

TARGET = 500
KOREA = "PS06001"


# 2. 사용자 정의 예외
class BudgetReached(Exception):
    pass


class ApiUnavailable(Exception):
    pass


class IntegrityError(Exception):
    pass


# 3. 공통 파일 처리 함수
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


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


# 4. 추출 계획 및 검증 결과 불러오기
def load_inputs(index_dir, live_dir):

    meta = read_json(
        index_dir / "sampling_index_summary.json"
    )

    live = read_json(
        live_dir / "sampling_live_summary.json"
    )

    checks = [
        (
            live_dir / "sampling_live_plan.csv",
            "source_plan_sha256"
        ),
        (
            live_dir / "sampling_live_summary.json",
            "source_summary_sha256"
        ),
        (
            index_dir / "sampling_indices.csv",
            "indices_sha256"
        ),
        (
            index_dir / "sampling_page_requests.csv",
            "page_requests_sha256"
        )
    ]

    if (
        not meta["overall_passed"]
        or meta["status"] != "PASS"
        or not live["overall_passed"]
        or live["status"] != "PASS"
        or not live["population_count_consistent"]
        or live["start_population_count"]
        != live["end_population_count"]
        or meta["run_id"] != live["run_id"]
        or not meta["run_id"].isalnum()
        or meta["method"] != "HYBRID_10"
        or any(
            sha256(path) != meta[key]
            for path, key in checks
        )
    ):

        raise IntegrityError(
            "출처 또는 인덱스 검증 실패"
        )

    # 초기 표본 500건 계획만 사용
    plan = {
        row["material_code"]: row
        for row in read_csv(
            live_dir / "sampling_live_plan.csv"
        )
        if int(row["stage"]) == 1
    }

    rows = [
        row for row in read_csv(
            index_dir / "sampling_indices.csv"
        )
        if int(row["stage"]) == 1
    ]

    groups = defaultdict(list)

    for row in rows:

        code = row["material_code"]

        p = plan[code]

        # 숫자형 데이터 변환
        for key in [
            "stage",
            "target",
            "population_count",
            "page_size",
            "position",
            "page_no",
            "row_index",
            "draw_rank",
            "random_seed"
        ]:

            row[key] = int(row[key])

        # 추출 위치 및 수집 계획 검증
        if (
            row["run_id"] != meta["run_id"]
            or row["target"] != TARGET
            or row["population_count"]
            != int(p["population_count"])
            or row["page_size"]
            != int(p["page_size"])
            or not 0 <= row["position"]
            < row["population_count"]
            or not 0 <= row["row_index"]
            < row["page_size"]
            or row["page_no"] < 1
            or row["position"] != (
                (row["page_no"] - 1)
                * row["page_size"]
                + row["row_index"]
            )
            or row["sample_key"]
            != f"{code}:{row['position']}"
        ):

            raise IntegrityError("추출 위치 오류")

        # 동일 재질 및 페이지 그룹화
        key = f"{code}:{row['page_no']}"

        groups[key].append(row)

    expected = {
        code: int(p["target_count"])
        for code, p in plan.items()
    }

    if (
        len(plan) != 18
        or len(rows) != TARGET
        or len({
            row["sample_key"]
            for row in rows
        }) != TARGET
        or Counter(
            row["material_code"]
            for row in rows
        ) != expected
        or len(groups)
        != meta["stages"][0]["planned_page_requests"]
    ):

        raise IntegrityError(
            "초기 500건 계획 불일치"
        )

    return meta, live, plan, rows, dict(groups)


# 5. API 호출 및 호출 한도 관리
class Api:

    def __init__(self, limit):

        self.limit = limit
        self.calls = 0

    def page(
        self,
        code,
        page,
        size,
        expected,
        reserve=1
    ):

        filters = {
            "nationalityCode": KOREA
        }

        if code:

            filters["materialCode"] = code

        for attempt in range(1, 4):

            # 마지막 모집단 검증에 사용할 호출 보존
            if self.calls >= self.limit - reserve:

                raise BudgetReached()

            self.calls += 1

            try:

                result = get_artifacts(
                    page_no=page,
                    num_of_rows=size,
                    **filters
                )

                break

            except Exception as exc:

                print(
                    f"[API] {code or '한국'} / "
                    f"{page}: {type(exc).__name__}"
                )

                if attempt == 3:

                    raise ApiUnavailable(
                        "필수 API 요청 실패"
                    ) from None

                time.sleep(2 ** (attempt - 1))

            finally:

                time.sleep(0.5)

        # 모집단 변경 검증
        if int(result["total_count"]) != expected:

            raise IntegrityError(
                f"모집단 변경 감지: {code or '한국'}"
            )

        items = result["items"]

        expected_rows = min(
            size,
            expected - (page - 1) * size
        )

        # 페이지 일치 검증
        if (
            int(result["page_no"]) != page
            or expected_rows <= 0
            or len(items) != expected_rows
        ):

            raise IntegrityError(
                "페이지 또는 반환 행 수 불일치"
            )

        ids = [
            row.get("id")
            for row in items
        ]

        if (
            not all(ids)
            or len(set(ids)) != len(ids)
        ):

            raise IntegrityError(
                "페이지 내부 ID 오류"
            )

        # 국적 및 재질 필터 검증
        for row in items:

            if (
                not row.get(
                    "nationalityCode", ""
                ).startswith(KOREA)
                or (
                    code
                    and not row.get(
                        "materialCode", ""
                    ).startswith(code)
                )
            ):

                raise IntegrityError(
                    "국적 또는 재질 필터 오류"
                )

        return items


# 6. 페이지 순서 식별용 해시 생성
def fingerprint(items):

    return hashlib.sha256(
        json.dumps(
            [row["id"] for row in items],
            ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


# 7. 체크포인트 무결성 검증
def validate_checkpoint(state, meta, groups):

    if (
        state["run_id"] != meta["run_id"]
        or state["indices_sha256"]
        != meta["indices_sha256"]
        or not set(
            state["completed"]
        ).issubset(groups)
    ):

        raise IntegrityError(
            "체크포인트 출처 불일치"
        )

    expected = {
        row["sample_key"]: row
        for key in state["completed"]
        for row in groups[key]
    }

    records = state["records"]

    if set(records) != set(expected):

        raise IntegrityError(
            "체크포인트 표본 누락 또는 추가"
        )

    ids = set()

    for key, record in records.items():

        row = expected[key]

        info = record["_sampling"]

        if (
            not record.get("id")
            or record["id"] in ids
            or info["sample_key"] != key
            or info["run_id"] != meta["run_id"]
            or info["source_page"] != row["page_no"]
            or info["source_row"] != row["row_index"]
            or info["stratum_code"] != row["material_code"]
            or not record.get(
                "nationalityCode", ""
            ).startswith(KOREA)
            or not record.get(
                "materialCode", ""
            ).startswith(row["material_code"])
        ):

            raise IntegrityError(
                "체크포인트 유물 무결성 오류"
            )

        ids.add(record["id"])


# 8. 실제 수집 전 모집단 재검증
def preflight(
    api,
    population,
    plan,
    state,
    groups
):

    api.page(None, 1, 1, population)

    for code, row in sorted(plan.items()):

        # 기존 수집 페이지 중 재질별 한 페이지 선택
        completed_key = next(
            (
                key for key in sorted(
                    state["completed"]
                )
                if groups[key][0]["material_code"]
                == code
            ),
            None
        )

        page = (
            groups[completed_key][0]["page_no"]
            if completed_key else 1
        )

        items = api.page(
            code,
            page,
            int(row["page_size"]),
            int(row["population_count"])
        )

        # 기존 페이지의 ID 순서가 변경되었는지 검증
        if (
            completed_key
            and fingerprint(items)
            != state["completed"][completed_key]
        ):

            raise IntegrityError(
                f"기존 페이지 ID 순서 변경: {code}"
            )

    print(
        "[PREFLIGHT] 전체 및 재질별 모집단 "
        "/ 보존 페이지 검증 PASS"
    )


# 9. 페이지 단위 데이터 수집
def collect_page(
    api,
    key,
    group,
    state,
    checkpoint
):

    first = group[0]

    code = first["material_code"]

    items = api.page(
        code,
        first["page_no"],
        first["page_size"],
        first["population_count"]
    )

    seen = {
        row["id"]
        for row in state["records"].values()
    }

    additions = {}

    for row in group:

        item = items[row["row_index"]]

        # 전체 수집 데이터 기준 중복 ID 검증
        if item["id"] in seen:

            raise IntegrityError(
                f"수집 유물 ID 중복: {key}"
            )

        seen.add(item["id"])

        # 이미지 및 인증키 관련 필드 제외
        record = {
            k: v
            for k, v in item.items()
            if not any(
                token in k.lower()
                for token in (
                    "img",
                    "image",
                    "servicekey"
                )
            )
        }

        # 표본 추출 메타데이터 저장
        record["_sampling"] = {
            "run_id": state["run_id"],
            "sample_key": row["sample_key"],
            "stage": 1,
            "stratum_code": code,
            "position": row["position"],
            "source_page": row["page_no"],
            "source_row": row["row_index"],
            "draw_rank": row["draw_rank"],
            "random_seed": row["random_seed"]
        }

        additions[row["sample_key"]] = record

    # 페이지 전체가 성공한 경우에만 저장
    state["records"].update(additions)

    state["completed"][key] = fingerprint(items)

    save_json(checkpoint, state)

    print(
        f"[{len(state['records'])}/{TARGET}] "
        f"{code} page={first['page_no']} PASS"
    )


# 10. 전체 수집 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-calls",
        type=int,
        default=150
    )

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=INDEX_DIR
    )

    parser.add_argument(
        "--live-dir",
        type=Path,
        default=LIVE_DIR
    )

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

    args = parser.parse_args()

    if args.max_calls < 21:

        parser.error(
            "--max-calls must be at least 21"
        )

    meta, live, plan, rows, groups = load_inputs(
        args.index_dir,
        args.live_dir
    )

    # 실행 식별자별 수집 데이터 분리
    run_dir = (
        args.raw_dir / meta["run_id"]
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    args.result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = (
        run_dir / "checkpoint_500.json"
    )

    output = (
        run_dir / "artifacts_500.jsonl"
    )

    summary_file = (
        args.result_dir / "collection_summary_500.json"
    )

    # 이전 체크포인트 존재 시 이어서 수집
    state = (
        read_json(checkpoint)
        if checkpoint.exists()
        else {
            "run_id": meta["run_id"],
            "indices_sha256": meta["indices_sha256"],
            "completed": {},
            "records": {},
            "status": "READY"
        }
    )

    validate_checkpoint(
        state,
        meta,
        groups
    )

    if state["status"] == "BLOCKED":

        raise IntegrityError(
            "기존 수집계획이 차단되었습니다. "
            "새 계획이 필요합니다."
        )

    before = len(state["records"])

    api = Api(args.max_calls)

    error = ""

    end_checked = (
        state["status"] == "COMPLETE"
    )

    print("=" * 65)
    print("유물살롱 V2 초기 표본 500건 수집")
    print("=" * 65)

    print(f"기존 수집: {before}건")
    print(f"목표 수집: {TARGET}건")
    print(f"최대 호출: {args.max_calls}회")
    print()

    if not end_checked:

        state["status"] = "RUNNING"

        save_json(checkpoint, state)

        save_json(
            summary_file,
            {
                "run_id": meta["run_id"],
                "status": "RUNNING",
                "overall_passed": False
            }
        )

        try:

            population = int(
                live["start_population_count"]
            )

            # 시작 전 데이터셋 검증
            preflight(
                api,
                population,
                plan,
                state,
                groups
            )

            # 미수집 페이지 순차 호출
            for key, group in sorted(
                groups.items()
            ):

                if key in state["completed"]:

                    continue

                try:

                    collect_page(
                        api,
                        key,
                        group,
                        state,
                        checkpoint
                    )

                except BudgetReached:

                    break

            # 예약된 호출로 모집단 종료 검증
            api.page(
                None,
                1,
                1,
                population,
                reserve=0
            )

            end_checked = True

            state["status"] = (
                "COMPLETE"
                if len(state["records"]) == TARGET
                else "PAUSED_BUDGET"
            )

        except BudgetReached:

            state["status"] = "PAUSED_BUDGET"

        except ApiUnavailable as exc:

            state["status"] = "PAUSED_API"

            error = str(exc)

        except IntegrityError as exc:

            state["status"] = "BLOCKED"

            error = str(exc)

        except KeyboardInterrupt:

            state["status"] = "PAUSED_INTERRUPT"

    # 11. 최종 데이터 무결성 검증
    validate_checkpoint(
        state,
        meta,
        groups
    )

    # 모든 표본 정상 확보 시에만 JSONL 생성
    if state["status"] == "COMPLETE":

        if (
            len(state["records"]) != TARGET
            or not end_checked
        ):

            raise IntegrityError(
                "최종 완료 조건 불충족"
            )

        tmp = output.with_suffix(".tmp")

        with tmp.open(
            "w",
            encoding="utf-8"
        ) as file:

            for row in rows:

                file.write(
                    json.dumps(
                        state["records"][row["sample_key"]],
                        ensure_ascii=False
                    ) + "\n"
                )

        tmp.replace(output)

    save_json(checkpoint, state)

    # 12. 수집 결과 저장
    summary = {
        "run_id": meta["run_id"],
        "target_count": TARGET,
        "collected_count": len(state["records"]),
        "new_count": len(state["records"]) - before,
        "planned_pages": len(groups),
        "completed_pages": len(state["completed"]),
        "api_client_invocations": api.calls,
        "max_calls_this_run": args.max_calls,
        "end_population_verified": end_checked,
        "status": state["status"],
        "error": error,
        "output_file": (
            str(output)
            if state["status"] == "COMPLETE"
            else None
        ),
        "overall_passed": (
            state["status"] == "COMPLETE"
        )
    }

    save_json(summary_file, summary)

    print()
    print("=" * 65)
    print("초기 표본 수집 결과")
    print("=" * 65)

    print(
        f"누적 수집: "
        f"{summary['collected_count']}/{TARGET}"
    )

    print(f"이번 수집: {summary['new_count']}")

    print(
        f"API 호출: "
        f"{api.calls}/{args.max_calls}"
    )

    print(f"체크포인트: {checkpoint}")

    print(f"수집 상태: {state['status']}")

    if error:

        print(error)

    print("=" * 65)

    return (
        1 if state["status"] in (
            "BLOCKED",
            "PAUSED_API"
        )
        else 0
    )


if __name__ == "__main__":

    raise SystemExit(main())
