
import argparse
import hashlib
import json
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from emuseum_client import get_artifact_detail


# 1. 경로 및 수집 설정
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data/raw/v2/collection"
RESULT_DIR = BASE_DIR / "results/v2/collection"

TARGET = 500

TERMINAL = {
    "AVAILABLE",
    "NO_DETAIL",
    "CONFLICT"
}


# 2. 공통 함수
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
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


def text(value):

    return (
        value.strip()
        if isinstance(value, str)
        else ""
    )


# 3. 검증된 초기 표본 불러오기
def load_pilot(raw_dir, result_dir):

    validation = read_json(
        result_dir / "pilot_validation_500.json"
    )

    collection = read_json(
        result_dir / "collection_summary_500.json"
    )

    run_id = validation["run_id"]

    if (
        not validation["validation"]["passed"]
        or collection["status"] != "COMPLETE"
        or not collection["overall_passed"]
        or collection["run_id"] != run_id
        or not run_id.isalnum()
    ):

        raise ValueError(
            "초기 표본 검증 실패"
        )

    run_dir = raw_dir / run_id

    path = run_dir / "artifacts_500.jsonl"

    # 원본 데이터 변경 여부 검증
    if sha256(path) != validation["data_sha256"]:

        raise ValueError(
            "검증 이후 원본 데이터 변경"
        )

    rows = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    ids = [
        text(row.get("id"))
        for row in rows
    ]

    if (
        len(rows) != TARGET
        or not all(ids)
        or len(set(ids)) != TARGET
    ):

        raise ValueError(
            "유물 ID 무결성 오류"
        )

    return run_dir, rows, validation


# 4. 상세 응답 적합성 판별
def classify_detail(original, items):

    if not isinstance(items, list):

        raise ValueError(
            "상세 응답 형식 오류"
        )

    # 정상 응답이지만 상세 정보가 없는 경우
    if not items:

        return (
            "NO_DETAIL",
            None,
            "EMPTY_RESPONSE",
            []
        )

    # 요청한 유물 ID와 응답 ID 비교
    if (
        len(items) != 1
        or not isinstance(items[0], dict)
        or text(items[0].get("id"))
        != original["id"]
    ):

        return (
            "CONFLICT",
            None,
            "DETAIL_ID_MISMATCH",
            []
        )

    # 이미지 및 인증키 관련 필드 제외
    detail = {
        key: value
        for key, value in items[0].items()
        if not any(
            token in key.lower()
            for token in (
                "img",
                "image",
                "servicekey"
            )
        )
    }

    # 국적 정보 불일치 검증
    for field in (
        "nationalityCode",
        "nationalityCode1"
    ):

        code = text(detail.get(field))

        if code and not code.startswith("PS06001"):

            return (
                "CONFLICT",
                None,
                "NATIONALITY_MISMATCH",
                []
            )

    # 상위 재질 분류 일치 검증
    for field in (
        "materialCode",
        "materialCode1"
    ):

        code = text(detail.get(field))

        if code and not code.startswith(
            text(original["materialCode"])[:7]
        ):

            return (
                "CONFLICT",
                None,
                "MATERIAL_MISMATCH",
                []
            )

    # 목록 및 상세 응답의 필드 변경 내역 기록
    differences = []

    for field in (
        "nameKr",
        "nationalityCode",
        "materialCode",
        "purposeCode"
    ):

        old = text(original.get(field))
        new = text(detail.get(field))

        if old and new and old != new:

            differences.append({
                "field": field,
                "list_value": old,
                "detail_value": new
            })

    return (
        "AVAILABLE",
        detail,
        "",
        differences
    )


# 5. 상세 정보 체크포인트 무결성 검증
def validate_cache(state, validation, ids):

    if (
        state["run_id"] != validation["run_id"]
        or state["source_data_sha256"]
        != validation["data_sha256"]
        or not set(
            state["entries"]
        ).issubset(ids)
    ):

        raise ValueError(
            "상세 체크포인트 출처 불일치"
        )

    for artifact_id, entry in state["entries"].items():

        status = entry["detail_status"]
        detail = entry["detail"]

        if (
            entry["artifact_id"] != artifact_id
            or status not in TERMINAL | {"RETRY_PENDING"}
            or int(entry["attempts"]) <= 0
            or (
                status == "AVAILABLE"
                and (
                    not isinstance(detail, dict)
                    or detail.get("id") != artifact_id
                    or any(
                        any(
                            token in key.lower()
                            for token in (
                                "img",
                                "image",
                                "servicekey"
                            )
                        )
                        for key in detail
                    )
                )
            )
            or (
                status != "AVAILABLE"
                and detail is not None
            )
        ):

            raise ValueError(
                "상세 체크포인트 무결성 오류"
            )


# 6. 상세 수집 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-calls",
        type=int,
        default=150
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

    if args.max_calls <= 0:

        parser.error(
            "--max-calls must be positive"
        )

    run_dir, rows, validation = load_pilot(
        args.raw_dir,
        args.result_dir
    )

    ids = [
        row["id"]
        for row in rows
    ]

    checkpoint = (
        run_dir / "detail_checkpoint_500.json"
    )

    output = (
        run_dir / "artifact_details_500.jsonl"
    )

    summary_path = (
        args.result_dir
        / "detail_collection_summary_500.json"
    )

    # 6-1. 기존 체크포인트 불러오기
    state = (
        read_json(checkpoint)
        if checkpoint.exists()
        else {
            "run_id": validation["run_id"],
            "source_data_sha256": validation["data_sha256"],
            "entries": {}
        }
    )

    validate_cache(
        state,
        validation,
        set(ids)
    )

    entries = state["entries"]

    before = sum(
        entry["detail_status"] == "AVAILABLE"
        for entry in entries.values()
    )

    resolved_before = sum(
        entry["detail_status"] in TERMINAL
        for entry in entries.values()
    )

    calls = 0

    run_status = "RUNNING"

    # 6-2. 미수집 및 재시도 대상 선정
    pending = [
        row for row in rows
        if entries.get(
            row["id"], {}
        ).get("detail_status") not in TERMINAL
    ]

    # 처음 수집하는 유물 ID 우선 처리
    pending.sort(
        key=lambda row: row["id"] in entries
    )

    save_json(
        summary_path,
        {
            "run_id": validation["run_id"],
            "status": "RUNNING",
            "overall_passed": False
        }
    )

    print("=" * 65)
    print("유물살롱 V2 초기 표본 상세 정보 수집")
    print("=" * 65)

    print(
        f"이전 처리: {resolved_before}/{TARGET}"
    )

    print(
        f"기존 상세 확보: {before}건"
    )

    print("=" * 65)

    # 6-3. 상세 API 호출
    try:

        for row in pending:

            artifact_id = row["id"]

            attempts = entries.get(
                artifact_id, {}
            ).get("attempts", 0)

            for attempt in range(1, 4):

                if calls >= args.max_calls:

                    break

                calls += 1

                attempts += 1

                try:

                    items = get_artifact_detail(
                        artifact_id
                    )

                    (
                        status,
                        detail,
                        reason,
                        differences
                    ) = classify_detail(
                        row,
                        items
                    )

                except Exception as exc:

                    (
                        status,
                        detail,
                        reason,
                        differences
                    ) = (
                        "RETRY_PENDING",
                        None,
                        type(exc).__name__,
                        []
                    )

                finally:

                    time.sleep(0.5)

                # 6-4. 유물 단위 결과 저장
                entries[artifact_id] = {
                    "artifact_id": artifact_id,
                    "detail_status": status,
                    "detail": detail,
                    "reason": reason,
                    "code_differences": differences,
                    "attempts": attempts,
                    "last_request_at": datetime.now(
                        timezone.utc
                    ).isoformat()
                }

                save_json(
                    checkpoint,
                    state
                )

                if status in TERMINAL:

                    resolved = sum(
                        entry["detail_status"] in TERMINAL
                        for entry in entries.values()
                    )

                    print(
                        f"[{resolved}/{TARGET}] "
                        f"{artifact_id} {status}"
                    )

                    break

                print(
                    f"[FAIL {attempt}/3] "
                    f"{artifact_id} {reason}"
                )

                if (
                    attempt < 3
                    and calls < args.max_calls
                ):

                    time.sleep(2 ** (attempt - 1))

            # API 실패 또는 호출 한도 도달
            if entries.get(
                artifact_id, {}
            ).get("detail_status") not in TERMINAL:

                run_status = (
                    "PAUSED_BUDGET"
                    if calls >= args.max_calls
                    else "PAUSED_API"
                )

                break

    except KeyboardInterrupt:

        run_status = "PAUSED_INTERRUPT"

    # 7. 최종 상세 수집 검증
    validate_cache(
        state,
        validation,
        set(ids)
    )

    counts = Counter(
        entry["detail_status"]
        for entry in entries.values()
    )

    resolved = sum(
        counts[status]
        for status in TERMINAL
    )

    available = counts["AVAILABLE"]

    # 모든 유물의 상세 조회 처리가 끝난 경우
    if resolved == TARGET:

        run_status = "COMPLETE"

        tmp = output.with_suffix(".tmp")

        with tmp.open(
            "w",
            encoding="utf-8"
        ) as file:

            for artifact_id in ids:

                file.write(
                    json.dumps(
                        entries[artifact_id],
                        ensure_ascii=False
                    ) + "\n"
                )

        tmp.replace(output)

    # 8. 상세 응답 필드 품질 분석
    fields = [
        "nameKr",
        "nationalityName2",
        "materialName1",
        "purposeName1",
        "museumName2",
        "desc",
        "indexWord"
    ]

    quality = {}

    for field in fields:

        valid = sum(
            bool(text(entry["detail"].get(field)))
            for entry in entries.values()
            if entry["detail_status"] == "AVAILABLE"
        )

        quality[field] = {
            "valid_count": valid,
            "coverage_of_target_pct": round(
                valid / TARGET * 100,
                4
            ),
            "coverage_of_available_pct": (
                round(
                    valid / available * 100,
                    4
                )
                if available else 0
            )
        }

    # 9. 수집 결과 저장
    summary = {
        "run_id": validation["run_id"],
        "source_data_sha256": validation["data_sha256"],
        "target_count": TARGET,
        "resolved_count": resolved,
        "available_count": available,
        "no_detail_count": counts["NO_DETAIL"],
        "conflict_count": counts["CONFLICT"],
        "retry_pending_count": counts["RETRY_PENDING"],
        "unattempted_count": TARGET - len(entries),
        "new_available_count": available - before,
        "api_client_invocations": calls,
        "max_calls_this_run": args.max_calls,
        "detail_coverage_pct": round(
            available / TARGET * 100,
            4
        ),
        "field_quality": quality,
        "status": run_status,
        "output_sha256": (
            sha256(output)
            if run_status == "COMPLETE"
            else None
        ),
        "overall_passed": (
            run_status == "COMPLETE"
        )
    }

    save_json(
        checkpoint,
        state
    )

    save_json(
        summary_path,
        summary
    )

    print()
    print("=" * 65)
    print("상세 정보 수집 결과")
    print("=" * 65)

    print(f"처리 완료: {resolved}/{TARGET}")
    print(f"상세 확보: {available}/{TARGET}")
    print(f"상세 없음: {counts['NO_DETAIL']}")
    print(f"불일치: {counts['CONFLICT']}")
    print(f"이번 API 호출: {calls}/{args.max_calls}")
    print(f"미시도: {TARGET - len(entries)}")
    print(f"재시도 대기: {counts['RETRY_PENDING']}")

    print("\n[상세 필드 품질]")

    for field, info in quality.items():

        print(
            f"{field}: "
            f"{info['valid_count']}/{TARGET} "
            f"({info['coverage_of_target_pct']:.2f}%)"
        )

    print()
    print(f"수집 상태: {run_status}")

    print("=" * 65)

    return (
        1 if run_status == "PAUSED_API"
        else 0
    )


if __name__ == "__main__":

    raise SystemExit(main())
