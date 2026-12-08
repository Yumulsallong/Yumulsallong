from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent
RESULT_DIR = BASE_DIR / "results"

MATERIAL_FILE = RESULT_DIR / "material_distribution.csv"
OUTPUT_FILE = RESULT_DIR / "sampling_plan.csv"

RANDOM_SEED = 42

EXPERIMENTS = {
    1000: 20,
    2000: 40,
    4000: 80
}


# 재질별 분포 데이터 불러오기
def load_material_distribution():
    df = pd.read_csv(MATERIAL_FILE, encoding="utf-8-sig")

    required_columns = {"code", "name", "count", "status"}

    if not required_columns.issubset(df.columns):
        raise ValueError("재질 분포 파일에 필수 컬럼이 없습니다.")

    if len(df) != 18:
        raise ValueError("재질 분류 수가 18개가 아닙니다.")

    if df["code"].duplicated().any():
        raise ValueError("중복된 재질 코드가 존재합니다.")

    if not df["status"].eq("SUCCESS").all():
        raise ValueError("조회에 실패한 재질 데이터가 존재합니다.")

    counts = pd.to_numeric(df["count"], errors="raise")

    if counts.isna().any() or (counts <= 0).any() or (counts % 1 != 0).any():
        raise ValueError("유효하지 않은 모집단 건수가 존재합니다.")

    df["count"] = counts.astype("int64")

    return df[["code", "name", "count"]].copy()


# 혼합 층화 표본 수 계산
def allocate_samples(df, total_samples, min_samples):
    result = df.copy()

    num_strata = len(result)
    population = int(result["count"].sum())

    # 1. 재질별 최소 표본 배정
    base_samples = num_strata * min_samples

    if base_samples > total_samples:
        raise ValueError("최소 배정 표본 수가 전체 목표를 초과합니다.")

    # 2. 나머지 표본을 모집단 크기에 비례하여 배정
    remaining_samples = total_samples - base_samples

    # 정수 연산으로 몫과 나머지 계산
    allocations = result["count"].map(
        lambda count: divmod(remaining_samples * int(count), population)
    )

    result["sample_count"] = min_samples + allocations.map(lambda item: item[0])
    result["remainder"] = allocations.map(lambda item: item[1])

    # 3. 최대 나머지 방식으로 표본 수 보정
    shortage = total_samples - int(result["sample_count"].sum())

    ranked = result.sort_values(
        ["remainder", "code"],
        ascending=[False, True]
    )

    selected_indices = ranked.head(shortage).index
    result.loc[selected_indices, "sample_count"] += 1

    # 4. 배정 결과 검증
    if result["sample_count"].sum() != total_samples:
        raise RuntimeError("전체 표본 수가 일치하지 않습니다.")

    if (result["sample_count"] < min_samples).any():
        raise RuntimeError("최소 표본 수 조건을 충족하지 못했습니다.")

    if (result["sample_count"] > result["count"]).any():
        raise RuntimeError("배정된 표본 수가 모집단 크기를 초과합니다.")

    return result.drop(columns=["remainder"])


# 실험 규모별 표본 추출 계획 생성
def create_sampling_plan(df):
    plan = df.copy()

    population = int(plan["count"].sum())

    plan["population_ratio"] = (
        plan["count"] / population * 100
    ).round(4)

    for total_samples, min_samples in EXPERIMENTS.items():
        allocated = allocate_samples(df, total_samples, min_samples)

        column_name = f"sample_{total_samples}"

        plan[column_name] = allocated["sample_count"]

    plan["random_seed"] = RANDOM_SEED

    return plan.sort_values(
        "count",
        ascending=False
    ).reset_index(drop=True)


# 표본 추출 계획 출력
def print_sampling_plan(plan):
    print("=" * 65)
    print("유물살롱 혼합 층화 표본 추출 계획")
    print("=" * 65)

    print(f"전체 재질 분류: {len(plan)}개")
    print(f"재질별 모집단 합계: {plan['count'].sum():,}건")
    print(f"Random Seed: {RANDOM_SEED}")

    columns = [
        "name",
        "count",
        "sample_1000",
        "sample_2000",
        "sample_4000"
    ]

    print()
    print(plan[columns].to_string(index=False))

    print("\n" + "=" * 65)
    print("표본 배정 검증")
    print("=" * 65)

    for total_samples, min_samples in EXPERIMENTS.items():
        column = f"sample_{total_samples}"

        actual_total = int(plan[column].sum())
        actual_min = int(plan[column].min())
        actual_max = int(plan[column].max())

        print(f"\n[표본 {total_samples:,}건 실험]")
        print(f"전체 배정 건수: {actual_total:,}")
        print(f"최소 배정 건수: {actual_min:,}")
        print(f"최대 배정 건수: {actual_max:,}")

        passed = (
            actual_total == total_samples
            and actual_min >= min_samples
            and plan[column].le(plan["count"]).all()
        )

        print("검증 결과:", "PASS" if passed else "FAIL")


def main():
    df = load_material_distribution()

    plan = create_sampling_plan(df)

    print_sampling_plan(plan)

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    plan.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print(f"파일 저장 완료: {OUTPUT_FILE.name}")
    print("=" * 65)


if __name__ == "__main__":
    main()