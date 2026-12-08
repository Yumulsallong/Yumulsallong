import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd

from emuseum_client import get_artifacts


BASE_DIR = Path(__file__).resolve().parent.parent

PLAN_FILE = BASE_DIR / "results" / "sampling_plan.csv"
RAW_DIR = BASE_DIR / "data" / "raw"
CHECKPOINT_FILE = RAW_DIR / "collection_checkpoint.json"

NATIONALITY_CODE = "PS06001"

PAGE_SIZE = 10
SAMPLES_PER_PAGE = 5

REQUEST_INTERVAL = 0.5
MAX_RETRIES = 3

TARGET_SIZES = (1000, 2000, 4000)


class RequestBudgetExceeded(Exception):
    pass


# API 호출 횟수 관리
class RequestBudget:

    def __init__(self, max_calls):
        self.max_calls = max_calls
        self.calls = 0

    def fetch(self, material_code, page_no):

        for attempt in range(1, MAX_RETRIES + 1):

            if self.calls >= self.max_calls:
                raise RequestBudgetExceeded()

            self.calls += 1

            try:
                return get_artifacts(
                    page_no=page_no,
                    num_of_rows=PAGE_SIZE,
                    nationalityCode=NATIONALITY_CODE,
                    materialCode=material_code
                )

            except RuntimeError:

                print(
                    f"[재시도] {material_code} "
                    f"page={page_no} "
                    f"attempt={attempt}/{MAX_RETRIES}"
                )

                if attempt == MAX_RETRIES:
                    raise RuntimeError(
                        f"API 조회 실패: {material_code}, page={page_no}"
                    ) from None

                time.sleep(2 ** (attempt - 1))

            finally:
                time.sleep(REQUEST_INTERVAL)


# JSON 파일 읽기
def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


# 체크포인트 안전 저장
def save_checkpoint(state):
    temp_path = CHECKPOINT_FILE.with_suffix(".tmp")

    with temp_path.open("w", encoding="utf-8") as file:
        json.dump(state, file, ensure_ascii=False, indent=2)

    temp_path.replace(CHECKPOINT_FILE)


# 표본 추출 계획 불러오기
def load_sampling_plan():

    df = pd.read_csv(PLAN_FILE, encoding="utf-8-sig")

    required_columns = {
        "code", "name", "count",
        "sample_1000", "sample_2000", "sample_4000",
        "random_seed"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("표본 추출 계획 필수 컬럼 누락")

    if len(df) != 18 or df["code"].duplicated().any():
        raise ValueError("재질 분류 개수 또는 중복 오류")

    if df["random_seed"].nunique(dropna=False) != 1:
        raise ValueError("Random Seed 설정 불일치")

    random_seed = int(df["random_seed"].iloc[0])

    plan = []

    for _, row in df.sort_values("code").iterrows():

        population = int(row["count"])

        targets = {
            str(size): int(row[f"sample_{size}"])
            for size in TARGET_SIZES
        }

        quotas = list(targets.values())

        if not 0 < quotas[0] <= quotas[1] <= quotas[2] <= population:
            raise ValueError(f"잘못된 표본 배정: {row['code']}")

        plan.append({
            "code": row["code"],
            "name": row["name"],
            "population": population,
            "targets": targets
        })

    for size in TARGET_SIZES:

        total = sum(item["targets"][str(size)] for item in plan)

        if total != size:
            raise ValueError(f"표본 배정 합계 오류: {size}")

    return plan, random_seed


# 기존 체크포인트 로딩 또는 초기화
def initialize_state(plan, random_seed):

    config = {
        "plan": plan,
        "random_seed": random_seed,
        "page_size": PAGE_SIZE,
        "samples_per_page": SAMPLES_PER_PAGE,
        "nationality_code": NATIONALITY_CODE
    }

    if CHECKPOINT_FILE.exists():

        state = load_json(CHECKPOINT_FILE)

        if state["config"] != config:
            raise RuntimeError(
                "기존 체크포인트와 현재 수집 설정이 다릅니다."
            )

        print("[INFO] 기존 체크포인트 불러오기 완료")

        return state

    state = {
        "config": config,
        "strata": {
            item["code"]: {
                "next_page_index": 0,
                "records": []
            }
            for item in plan
        }
    }

    save_checkpoint(state)

    return state


# 재질별 무작위 페이지 순서 생성
def create_page_order(population, material_code, random_seed):

    total_pages = (population + PAGE_SIZE - 1) // PAGE_SIZE

    pages = list(range(1, total_pages + 1))

    rng = random.Random(f"{random_seed}:{material_code}")

    rng.shuffle(pages)

    return pages


# 기존 수집 데이터의 ID 검사
def load_seen_ids(state):

    seen_ids = set()

    for stratum in state["strata"].values():

        for item in stratum["records"]:

            artifact_id = item["id"]

            if artifact_id in seen_ids:
                raise RuntimeError("체크포인트 내부 중복 ID 발견")

            seen_ids.add(artifact_id)

    return seen_ids


# API 응답 검증
def validate_response(result, material_code, page_no, population):

    if result["total_count"] != population:
        raise RuntimeError("수집 중 모집단 건수가 변경되었습니다.")

    if result["page_no"] != page_no:
        raise RuntimeError("요청 페이지와 반환 페이지 불일치")

    expected_count = min(
        PAGE_SIZE,
        population - (page_no - 1) * PAGE_SIZE
    )

    items = result["items"]

    if len(items) != expected_count:
        raise RuntimeError("페이지 반환 건수 불일치")

    page_ids = set()

    for item in items:

        artifact_id = item.get("id")

        material = item.get("materialCode") or ""
        nationality = item.get("nationalityCode") or ""

        if not artifact_id:
            raise RuntimeError("유물 ID 누락")

        if artifact_id in page_ids:
            raise RuntimeError("페이지 내부 ID 중복")

        if not material.startswith(material_code):
            raise RuntimeError("재질 코드 불일치")

        if not nationality.startswith(NATIONALITY_CODE):
            raise RuntimeError("국적 코드 불일치")

        page_ids.add(artifact_id)


# 이미지 및 인증 관련 필드 제외
def filter_artifact(item):

    return {
        key: value
        for key, value in item.items()
        if "img" not in key.lower()
        and "image" not in key.lower()
        and "servicekey" not in key.lower()
    }


# 페이지 내부 무작위 표본 추출
def sample_page(items, material_code, page_no, random_seed):

    rng = random.Random(
        f"{random_seed}:{material_code}:{page_no}"
    )

    # 실제 페이지 내 행 위치 유지
    positions = list(range(PAGE_SIZE))

    rng.shuffle(positions)

    sampled = []

    for position in positions[:SAMPLES_PER_PAGE]:

        if position >= len(items):
            continue

        item = filter_artifact(items[position])

        item["_sampling"] = {
            "stratum_code": material_code,
            "source_page": page_no,
            "source_row": position + 1,
            "random_seed": random_seed
        }

        sampled.append(item)

    return sampled


# 재질별 유물 데이터 수집
def collect_material(
    row, target_size, state, seen_ids, budget, random_seed
):

    material_code = row["code"]
    material_name = row["name"]
    population = row["population"]

    target = row["targets"][str(target_size)]

    stratum = state["strata"][material_code]
    records = stratum["records"]

    pages = create_page_order(
        population, material_code, random_seed
    )

    print(f"\n[{material_name}] {material_code}")
    print(f"목표 표본 수: {target}")
    print(f"기존 수집 수: {len(records)}")

    while len(records) < target:

        page_index = stratum["next_page_index"]

        if page_index >= len(pages):
            raise RuntimeError(
                f"{material_name}: 수집 가능한 페이지 소진"
            )

        page_no = pages[page_index]

        result = budget.fetch(material_code, page_no)

        validate_response(
            result, material_code, page_no, population
        )

        candidates = sample_page(
            result["items"],
            material_code,
            page_no,
            random_seed
        )

        added_count = 0

        for item in candidates:

            artifact_id = item["id"]

            if artifact_id in seen_ids:
                continue

            records.append(item)
            seen_ids.add(artifact_id)

            added_count += 1

        stratum["next_page_index"] += 1

        # 페이지 단위 저장
        save_checkpoint(state)

        print(
            f"page={page_no:,} | "
            f"추가={added_count} | "
            f"확보={len(records)}/{target} | "
            f"API 호출={budget.calls}"
        )

    print(
        f"[PASS] {material_name}: "
        f"목표 표본 {target}건 확보"
    )


# 목표 규모별 데이터셋 저장
def export_dataset(plan, state, target_size):

    artifacts = []

    for row in plan:

        code = row["code"]
        target = row["targets"][str(target_size)]

        records = state["strata"][code]["records"]

        if len(records) < target:
            raise RuntimeError(f"{row['name']} 수집 목표 미달")

        artifacts.extend(records[:target])

    ids = [item["id"] for item in artifacts]

    if len(artifacts) != target_size:
        raise RuntimeError("최종 데이터 건수 불일치")

    if len(set(ids)) != target_size:
        raise RuntimeError("최종 데이터 ID 중복")

    output_file = RAW_DIR / f"artifacts_{target_size}.jsonl"

    temp_file = output_file.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:

        for item in artifacts:

            line = json.dumps(item, ensure_ascii=False)

            file.write(line + "\n")

    temp_file.replace(output_file)

    print("\n" + "=" * 65)
    print("유물 데이터 저장 검증")
    print("=" * 65)

    print(f"목표 데이터 건수: {target_size:,}")
    print(f"실제 데이터 건수: {len(artifacts):,}")
    print(f"고유 ID 수: {len(set(ids)):,}")
    print(f"중복 건수: {len(ids) - len(set(ids)):,}")

    print("검증 결과: PASS")
    print(f"파일 저장 완료: {output_file.name}")

    print("=" * 65)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        choices=TARGET_SIZES,
        default=1000
    )

    parser.add_argument(
        "--max-calls",
        type=int,
        default=250
    )

    args = parser.parse_args()

    if args.max_calls <= 0:
        parser.error("--max-calls는 양수여야 합니다.")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    plan, random_seed = load_sampling_plan()

    state = initialize_state(plan, random_seed)

    seen_ids = load_seen_ids(state)

    budget = RequestBudget(args.max_calls)

    print("=" * 65)
    print("유물살롱 무작위 층화 표본 수집")
    print("=" * 65)

    print(f"목표 표본 수: {args.target:,}")
    print(f"재질 분류 수: {len(plan)}")
    print(f"Random Seed: {random_seed}")
    print(f"이번 실행 최대 API 호출: {args.max_calls}")

    try:

        for row in plan:

            collect_material(
                row,
                args.target,
                state,
                seen_ids,
                budget,
                random_seed
            )

        export_dataset(plan, state, args.target)

    except RequestBudgetExceeded:

        print("\n[INFO] 설정한 API 호출 한도에 도달했습니다.")
        print("기존 체크포인트를 유지합니다.")
        print("동일한 명령어로 재실행하면 이어서 수집합니다.")
        return 2

    except KeyboardInterrupt:

        print("\n[INFO] 사용자에 의해 수집이 중단됐습니다.")
        print("마지막 저장된 페이지부터 재개할 수 있습니다.")
        return 130

    except RuntimeError as error:

        print(f"\n[ERROR] {error}")
        print("마지막으로 저장된 체크포인트를 유지합니다.")
        return 1

    finally:

        print(f"이번 실행 API 호출 횟수: {budget.calls}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())