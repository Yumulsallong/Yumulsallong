
import argparse
import csv
import json

from pathlib import Path


# 1. 경로 및 실험 설정
BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "results/v2/sampling"

METHOD = "HYBRID_10"
TARGETS = [500, 1000, 1500, 2000, 3000]

MINIMUM = 10
RANDOM_SEED = 42


# 2. CSV 불러오기
def read_csv(path):

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        return list(csv.DictReader(file))


# 3. 단계별 표본 수집 계획 생성
def build_plan(input_dir):

    summary = json.loads(
        (input_dir / "allocation_summary.json").read_text(
            encoding="utf-8"
        )
    )

    if not summary["overall_passed"]:
        raise ValueError("표본 배정 실험 검증 실패")

    comparisons = read_csv(
        input_dir / "allocation_comparison.csv"
    )

    allocations = read_csv(
        input_dir / "allocation_by_material.csv"
    )

    plan = []
    stages = []

    previous = {}
    reference = None

    for stage_no, target in enumerate(TARGETS, start=1):

        # 해당 표본 크기의 배정 실험 결과 조회
        matching = [
            row for row in comparisons
            if row["method"] == METHOD
            and int(row["target"]) == target
        ]

        if (
            len(matching) != 1
            or matching[0]["passed"] != "True"
            or int(matching[0]["minimum_guarantee"])
            != MINIMUM
        ):
            raise ValueError(
                f"{target}건 실험 검증 실패"
            )

        # 재질별 표본 배정량 조회
        rows = [
            row for row in allocations
            if row["method"] == METHOD
            and int(row["target"]) == target
        ]

        current = {
            row["material_code"]: int(row["sample_count"])
            for row in rows
        }

        population = {
            row["material_code"]: (
                row["material_name"],
                int(row["population_count"])
            )
            for row in rows
        }

        # 4. 배정 결과 검증
        if (
            len(rows) != 18
            or len(current) != 18
            or sum(current.values()) != target
            or sum(n for _, n in population.values())
            != summary["material_count_sum"]
            or any(
                population[code][1] <= 0
                or not min(MINIMUM, population[code][1])
                <= current[code] <= population[code][1]
                for code in current
            )
        ):
            raise ValueError(
                f"{target}건 배정량 검증 실패"
            )

        # 단계별 모집단 기준 일치 확인
        if reference is None:
            reference = population

        elif population != reference:
            raise ValueError("단계별 모집단 불일치")

        additional_total = 0

        # 5. 재질별 추가 수집량 계산
        for code in sorted(current):

            planned_before = previous.get(code, 0)

            additional = (
                current[code] - planned_before
            )

            if additional < 0:
                raise ValueError(
                    f"{target}건에서 누적 배정량 감소: {code}"
                )

            plan.append({
                "stage": stage_no,
                "target": target,
                "method": METHOD,
                "material_code": code,
                "material_name": population[code][0],
                "reference_population_count": population[code][1],
                "previous_target_count": planned_before,
                "target_count": current[code],
                "additional_count": additional,
                "random_seed": RANDOM_SEED
            })

            additional_total += additional

        previous_target = (
            TARGETS[stage_no - 2]
            if stage_no > 1 else 0
        )

        expected = target - previous_target

        if additional_total != expected:
            raise ValueError(
                "단계별 추가 배정 합계 오류"
            )

        stages.append({
            "stage": stage_no,
            "target": target,
            "additional_total": additional_total,
            "min_allocation": min(current.values()),
            "max_allocation": max(current.values()),
            "tv_distance": float(
                matching[0]["tv_distance"]
            ),
            "status": "PLANNED"
        })

        previous = current

    return plan, stages, summary


# 6. 결과 저장
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RESULT_DIR
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULT_DIR
    )

    args = parser.parse_args()

    plan, stages, source = build_plan(
        args.input_dir
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    csv_path = (
        args.output_dir / "sampling_stage_plan.csv"
    )

    with csv_path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(plan[0])
        )

        writer.writeheader()
        writer.writerows(plan)

    result = {
        "analysis": "V2_STAGE_SAMPLING_PLAN",
        "sampling_method": METHOD,
        "minimum_guarantee": MINIMUM,
        "initial_target": TARGETS[0],
        "first_expansion_target": TARGETS[1],
        "maximum_planned_target": TARGETS[-1],
        "random_seed": RANDOM_SEED,
        "reference_population": source["population"],
        "reference_finished_at": source["source_finished_at"],
        "reference_material_count_sum": source["material_count_sum"],
        "stage_count": len(stages),
        "stages": stages,
        "plan_row_count": len(plan),
        "live_population_checked": False,
        "collection_started": False,
        "overall_passed": True
    }

    summary_path = (
        args.output_dir
        / "sampling_stage_plan_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("=" * 65)
    print("유물살롱 V2 단계별 표본 수집 계획")
    print("=" * 65)

    for stage in stages:

        print(
            f"단계 {stage['stage']}: "
            f"누적 {stage['target']:,}건 / "
            f"추가 {stage['additional_total']:,}건 / "
            f"TV={stage['tv_distance']:.4f}"
        )

    print()
    print(f"계획 행 수: {len(plan)}")
    print("최종 계획 검증: PASS")
    print("실제 API 모집단 및 수집 검증: PENDING")

    print("=" * 65)


if __name__ == "__main__":
    main()
