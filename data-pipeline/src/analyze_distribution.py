import time
import pandas as pd

from pathlib import Path
from emuseum_client import get_codes, get_artifacts


# 1. 결과 저장 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

REQUEST_INTERVAL = 0.5


# 2. 한국 유물 전체 건수 조회
def get_total_count():

    result = get_artifacts(
        page_no=1,
        num_of_rows=1,
        nationalityCode="PS06001"
    )

    return result["total_count"]


# 3. 분류별 데이터 건수 조사
def analyze_distribution(
    parent_code,
    filter_name,
    category,
    total_count
):

    codes = get_codes(parent_code)

    if not codes:
        raise RuntimeError(f"{category} 분류 코드 조회 실패")

    records = []

    print(f"\n[{category} 데이터 분포 조사]")
    print("전체 분류 수:", len(codes))
    print("-" * 50)

    for index, item in enumerate(codes, start=1):

        code = item["code"]
        name = item.get("nameKr") or item.get("name")

        filters = {
            "nationalityCode": "PS06001"
        }

        filters[filter_name] = code

        try:
            result = get_artifacts(
                page_no=1,
                num_of_rows=1,
                **filters
            )

            count = result["total_count"]

            # 반환된 표본의 필터 일치 여부 검증
            items = result["items"]

            if count > 0 and not items:
                raise RuntimeError("조회 건수와 반환 데이터 불일치")

            for artifact in items:
                for key, value in filters.items():
                    if not artifact.get(key, "").startswith(value):
                        raise RuntimeError("분류 필터 불일치")

            ratio = (
                round(count / total_count * 100, 4)
                if total_count > 0 else 0
            )

            records.append({
                "category": category,
                "code": code,
                "name": name,
                "count": count,
                "ratio": ratio,
                "status": "SUCCESS"
            })

            print(
                f"[{index}/{len(codes)}] "
                f"{name}: {count:,}건 ({ratio:.4f}%)"
            )

        except Exception as e:

            records.append({
                "category": category,
                "code": code,
                "name": name,
                "count": None,
                "ratio": None,
                "status": "FAIL"
            })

            print(f"[FAIL] {name}: {e}")

        finally:
            time.sleep(REQUEST_INTERVAL)

    df = pd.DataFrame(records)

    df = df.sort_values(
        by="count",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    return df


# 4. CSV 파일 저장
def save_distribution(df, filename):

    output_path = RESULT_DIR / filename

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\n파일 저장 완료: {filename}")


# 5. 전체 분포 조사 실행
def main():

    total_count = get_total_count()

    if total_count <= 0:
        raise RuntimeError("전체 데이터 건수 확인 필요")

    print("=" * 50)
    print("유물살롱 데이터 분포 조사")
    print("=" * 50)
    print(f"한국 유물 전체 건수: {total_count:,}건")

    # 시대별 분포
    era_df = analyze_distribution(
        parent_code="PS06001",
        filter_name="nationalityCode",
        category="시대",
        total_count=total_count
    )

    save_distribution(
        era_df,
        "era_distribution.csv"
    )

    # 재질별 분포
    material_df = analyze_distribution(
        parent_code="PS08",
        filter_name="materialCode",
        category="재질",
        total_count=total_count
    )

    save_distribution(
        material_df,
        "material_distribution.csv"
    )

    # 용도별 분포
    purpose_df = analyze_distribution(
        parent_code="PS09",
        filter_name="purposeCode",
        category="용도",
        total_count=total_count
    )

    save_distribution(
        purpose_df,
        "purpose_distribution.csv"
    )

    # 최종 요약
    all_df = pd.concat(
        [era_df, material_df, purpose_df],
        ignore_index=True
    )

    success = (all_df["status"] == "SUCCESS").sum()
    failed = (all_df["status"] == "FAIL").sum()

    print("\n" + "=" * 50)
    print("데이터 분포 조사 결과")
    print("=" * 50)
    print("전체 조사 분류:", len(all_df))
    print("성공:", success)
    print("실패:", failed)
    print("=" * 50)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())