import time
from pathlib import Path

import pandas as pd

from emuseum_client import get_artifacts


BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results"

PLAN_FILE = RESULT_DIR / "sampling_plan.csv"
OUTPUT_FILE = RESULT_DIR / "sampling_api_probe.csv"

NATIONALITY_CODE = "PS06001"

PAGE_SIZE = 10
REQUEST_INTERVAL = 0.5


# 전체 페이지 수 계산
def calculate_total_pages(total_count):
    return (total_count + PAGE_SIZE - 1) // PAGE_SIZE


# 유물 페이지 조회
def fetch_page(material_code, page_no):
    return get_artifacts(
        page_no=page_no,
        num_of_rows=PAGE_SIZE,
        nationalityCode=NATIONALITY_CODE,
        materialCode=material_code
    )


# 반환 데이터 검증
def validate_page(result, material_code, page_no, total_count, seen_ids):
    items = result["items"]
    errors = []

    expected_count = min(
        PAGE_SIZE,
        total_count - (page_no - 1) * PAGE_SIZE
    )

    if len(items) != expected_count:
        errors.append(
            f"반환 건수 불일치: {len(items)}/{expected_count}"
        )

    if result["total_count"] != total_count:
        errors.append("조회 중 전체 건수 변경")

    if result["page_no"] != page_no:
        errors.append("요청 페이지와 반환 페이지 불일치")

    page_ids = set()

    for item in items:
        artifact_id = item.get("id")
        returned_material = item.get("materialCode") or ""
        returned_nationality = item.get("nationalityCode") or ""

        if not artifact_id:
            errors.append("유물 ID 누락")
            continue

        if not returned_material.startswith(material_code):
            errors.append("재질 코드 불일치")

        if not returned_nationality.startswith(NATIONALITY_CODE):
            errors.append("국적 코드 불일치 또는 누락")

        if artifact_id in page_ids:
            errors.append("페이지 내부 ID 중복")

        if artifact_id in seen_ids:
            errors.append("페이지 간 ID 중복")

        page_ids.add(artifact_id)

    seen_ids.update(page_ids)

    return list(dict.fromkeys(errors))


# 재질별 페이지 접근 테스트
def probe_material(row):
    material_code = row["code"]
    material_name = row["name"]
    planned_count = int(row["count"])

    records = []
    seen_ids = set()

    print(f"\n[{material_name}] {material_code}")
    print("-" * 50)

    # 첫 페이지에서 현재 모집단 건수 확인
    try:
        first_result = fetch_page(material_code, 1)
        total_count = first_result["total_count"]

    except Exception as error:
        print("첫 페이지 조회 실패:", type(error).__name__)

        records.append({
            "material_code": material_code,
            "material_name": material_name,
            "page_type": "first",
            "page_no": 1,
            "total_count": None,
            "returned_count": 0,
            "status": "FAIL",
            "error": f"API 요청 실패: {type(error).__name__}"
        })

        time.sleep(REQUEST_INTERVAL)

        return records

    total_pages = calculate_total_pages(total_count)

    print(f"계획 모집단 건수: {planned_count:,}")
    print(f"현재 모집단 건수: {total_count:,}")
    print(f"전체 페이지 수: {total_pages:,}")

    if planned_count != total_count:
        print("[WARNING] 분포 조사 당시와 전체 건수가 달라졌습니다.")

    if total_count <= 0:
        records.append({
            "material_code": material_code,
            "material_name": material_name,
            "page_type": "first",
            "page_no": 1,
            "total_count": total_count,
            "returned_count": 0,
            "status": "FAIL",
            "error": "현재 모집단 데이터 없음"
        })

        time.sleep(REQUEST_INTERVAL)
        return records

    target_pages = {
        "first": 1,
        "middle": (total_pages + 1) // 2,
        "last": total_pages
    }

    tested_pages = set()

    for page_type, page_no in target_pages.items():

        if page_no in tested_pages:
            continue

        tested_pages.add(page_no)

        record = {
            "material_code": material_code,
            "material_name": material_name,
            "page_type": page_type,
            "page_no": page_no,
            "total_count": total_count
        }

        try:
            # 첫 페이지는 앞서 조회한 결과 재사용
            if page_type == "first":
                result = first_result
            else:
                result = fetch_page(material_code, page_no)

            items = result["items"]

            errors = validate_page(
                result,
                material_code,
                page_no,
                total_count,
                seen_ids
            )

            record["returned_count"] = len(items)
            record["status"] = "FAIL" if errors else "PASS"
            record["error"] = "; ".join(errors)

            print(
                f"[{page_type.upper()}] "
                f"page={page_no:,} "
                f"rows={len(items)} "
                f"{record['status']}"
            )

            if errors:
                print("오류:", record["error"])

        except Exception as error:

            record["returned_count"] = 0
            record["status"] = "FAIL"
            record["error"] = f"API 요청 실패: {type(error).__name__}"

            print(
                f"[{page_type.upper()}] "
                f"page={page_no:,} FAIL"
            )

            print("오류:", record["error"])

        records.append(record)

        time.sleep(REQUEST_INTERVAL)

    return records


# 전체 재질 페이지 접근 검증
def main():

    plan = pd.read_csv(PLAN_FILE, encoding="utf-8-sig")

    print("=" * 65)
    print("유물살롱 API 페이지 접근 범위 검증")
    print("=" * 65)

    print(f"재질 분류: {len(plan)}개")
    print(f"페이지당 조회 건수: {PAGE_SIZE}")

    all_records = []

    for _, row in plan.iterrows():
        records = probe_material(row)

        all_records.extend(records)

    result_df = pd.DataFrame(all_records)

    result_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    total_tests = len(result_df)
    passed = int(result_df["status"].eq("PASS").sum())
    failed = int(result_df["status"].eq("FAIL").sum())

    print("\n" + "=" * 65)
    print("API 페이지 접근 검증 결과")
    print("=" * 65)

    print(f"전체 테스트: {total_tests}")
    print(f"성공: {passed}")
    print(f"실패: {failed}")

    if failed > 0:

        print("\n[실패 항목]")

        fail_df = result_df[result_df["status"] == "FAIL"]

        print(
            fail_df[
                ["material_name", "page_type", "page_no", "error"]
            ].to_string(index=False)
        )

    print(f"\n파일 저장 완료: {OUTPUT_FILE.name}")
    print("=" * 65)


if __name__ == "__main__":
    main()