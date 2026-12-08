import argparse
import json
import random
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

from emuseum_client import get_artifact_detail


BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
RESULT_DIR = BASE_DIR / "results"

CACHE_FILE = RAW_DIR / "artifact_details.sqlite3"

RANDOM_SEED = 42
REQUEST_INTERVAL = 0.5
MAX_CONSECUTIVE_FAILURES = 3


# JSONL 데이터 불러오기
def load_artifacts(target):

    path = RAW_DIR / f"artifacts_{target}.jsonl"

    with path.open("r", encoding="utf-8") as file:
        artifacts = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    ids = [item.get("id") for item in artifacts]

    if len(artifacts) != target:
        raise RuntimeError("원본 데이터 건수 불일치")

    if not all(ids) or len(set(ids)) != target:
        raise RuntimeError("원본 데이터 ID 검증 실패")

    return artifacts


# 상세 정보 캐시 초기화
def initialize_cache():

    connection = sqlite3.connect(CACHE_FILE)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS artifact_details (
            artifact_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL
        )
    """)

    connection.commit()

    return connection


# 기존 상세 정보 조회
def get_cached_detail(connection, artifact_id):

    cursor = connection.execute(
        """
        SELECT payload
        FROM artifact_details
        WHERE artifact_id = ?
        """,
        (artifact_id,)
    )

    row = cursor.fetchone()

    return json.loads(row[0]) if row else None


# 상세 정보 캐시 저장
def save_cached_detail(connection, artifact_id, detail):

    connection.execute(
        """
        INSERT OR REPLACE INTO artifact_details
        (artifact_id, payload)
        VALUES (?, ?)
        """,
        (
            artifact_id,
            json.dumps(detail, ensure_ascii=False)
        )
    )

    connection.commit()


# 재질별 교차 추출 순서 생성
def create_collection_order(artifacts):

    groups = defaultdict(list)

    for item in artifacts:

        material_code = item["_sampling"]["stratum_code"]

        groups[material_code].append(item)

    for code, items in groups.items():

        rng = random.Random(f"{RANDOM_SEED}:{code}")

        rng.shuffle(items)

    codes = sorted(groups)

    ordered = []

    max_count = max(len(items) for items in groups.values())

    # 재질별로 한 건씩 순차적으로 선택
    for index in range(max_count):

        for code in codes:

            if index < len(groups[code]):
                ordered.append(groups[code][index])

    return ordered


# 이미지 및 인증 관련 필드 제외
def filter_fields(item):

    return {
        key: value
        for key, value in item.items()
        if "img" not in key.lower()
        and "image" not in key.lower()
        and "servicekey" not in key.lower()
    }


# 상세 정보 조회 및 ID 검증
def fetch_detail(artifact_id):

    details = get_artifact_detail(artifact_id)

    matched = [
        item for item in details
        if item.get("id") == artifact_id
    ]

    if len(matched) != 1:
        raise RuntimeError("상세 정보 ID 불일치")

    return filter_fields(matched[0])


# 목록 데이터와 상세 정보 병합
def merge_artifact(artifact, detail):

    merged = filter_fields(artifact)

    for key, value in detail.items():

        if value is None or not str(value).strip():
            continue

        if key == "_sampling":
            continue

        merged[key] = value

    return merged


# 상세 설명 및 주요 필드 품질 분석
def analyze_details(artifacts):

    total = len(artifacts)

    fields = [
        "nameKr",
        "nationalityName2",
        "materialName1",
        "purposeName1",
        "museumName2",
        "desc",
        "indexWord"
    ]

    field_quality = {}

    for field in fields:

        valid_count = sum(
            1 for item in artifacts
            if item.get(field) is not None
            and str(item[field]).strip()
        )

        missing_count = total - valid_count

        field_quality[field] = {
            "valid_count": valid_count,
            "missing_count": missing_count,
            "coverage_ratio": round(
                valid_count / total * 100, 4
            ) if total else 0
        }

    descriptions = [
        str(item["desc"]).strip()
        for item in artifacts
        if item.get("desc") and str(item["desc"]).strip()
    ]

    average_length = (
        sum(map(len, descriptions)) / len(descriptions)
        if descriptions else 0
    )

    return {
        "total_count": total,
        "fields": field_quality,
        "description_count": len(descriptions),
        "average_description_length": round(average_length, 2)
    }


# JSONL 저장
def export_jsonl(artifacts, path):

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

    parser.add_argument(
        "--limit",
        type=int,
        default=100
    )

    parser.add_argument(
        "--max-calls",
        type=int,
        default=120
    )

    args = parser.parse_args()

    if not 0 < args.limit <= args.target:
        parser.error("--limit 설정이 올바르지 않습니다.")

    if args.max_calls <= 0:
        parser.error("--max-calls는 양수여야 합니다.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    artifacts = load_artifacts(args.target)

    selected = create_collection_order(artifacts)[:args.limit]

    connection = initialize_cache()

    api_calls = 0
    cache_hits = 0
    success_count = 0
    failed_ids = []
    consecutive_failures = 0

    print("=" * 65)
    print("유물살롱 상세 정보 수집")
    print("=" * 65)

    print(f"원본 데이터 수: {args.target:,}")
    print(f"상세 수집 목표: {args.limit:,}")
    print(f"최대 API 호출: {args.max_calls}")

    try:

        for index, artifact in enumerate(selected, start=1):

            artifact_id = artifact["id"]

            detail = get_cached_detail(connection, artifact_id)

            if detail is not None:

                cache_hits += 1
                success_count += 1

                print(f"[{index}/{args.limit}] CACHE HIT")

                continue

            if api_calls >= args.max_calls:

                print("[INFO] API 호출 한도 도달")

                break

            api_calls += 1

            try:

                detail = fetch_detail(artifact_id)

                save_cached_detail(
                    connection, artifact_id, detail
                )

                success_count += 1
                consecutive_failures = 0

                name = detail.get("nameKr") or artifact.get("name")

                print(
                    f"[{index}/{args.limit}] "
                    f"{name} PASS"
                )

            except RuntimeError:

                failed_ids.append(artifact_id)
                consecutive_failures += 1

                print(
                    f"[{index}/{args.limit}] "
                    f"{artifact_id} FAIL"
                )

                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:

                    print("[WARNING] 연속 API 오류로 수집 중단")

                    break

            finally:

                time.sleep(REQUEST_INTERVAL)

    except KeyboardInterrupt:

        print("\n[INFO] 사용자에 의해 수집 중단")

    # 캐시에 저장된 데이터 기준으로 결과 생성
    merged_artifacts = []

    for artifact in selected:

        detail = get_cached_detail(
            connection, artifact["id"]
        )

        if detail is not None:

            merged_artifacts.append(
                merge_artifact(artifact, detail)
            )

    connection.close()

    summary = {
        "target_count": args.limit,
        "actual_count": len(merged_artifacts),
        "api_calls": api_calls,
        "cache_hits": cache_hits,
        "failed_count_this_run": len(failed_ids),
        "failed_ids_this_run": failed_ids,
        "completed": len(merged_artifacts) == args.limit,
        "quality": analyze_details(merged_artifacts)
    }

    report_path = (
        RESULT_DIR
        / f"detail_validation_{args.target}_{args.limit}.json"
    )

    with report_path.open("w", encoding="utf-8") as file:

        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("상세 정보 수집 결과")
    print("=" * 65)

    print(f"목표 수집 건수: {args.limit}")
    print(f"실제 확보 건수: {len(merged_artifacts)}")
    print(f"이번 실행 API 호출: {api_calls}")
    print(f"캐시 활용 건수: {cache_hits}")
    print(f"이번 실행 실패 건수: {len(failed_ids)}")

    print("\n[주요 필드 품질 분석]")

    for field, stats in summary["quality"]["fields"].items():

        print(
            f"{field}: "
            f"유효={stats['valid_count']}, "
            f"누락={stats['missing_count']}, "
            f"충족률={stats['coverage_ratio']}%"
        )

    print(
        "\n평균 상세 설명 길이:",
        summary["quality"]["average_description_length"]
    )

    if summary["completed"]:

        filename = (
            f"artifact_details_{args.target}.jsonl"
            if args.limit == args.target
            else f"artifact_details_{args.target}_pilot{args.limit}.jsonl"
        )

        export_jsonl(
            merged_artifacts,
            RAW_DIR / filename
        )

        print(f"\n파일 저장 완료: {filename}")
        print("최종 수집 결과: PASS")

    else:

        print("\n최종 수집 결과: INCOMPLETE")
        print("동일한 명령어로 재실행하면 이어서 수집합니다.")

    print(f"검증 결과 저장: {report_path.name}")

    print("=" * 65)

    return 0 if summary["completed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())