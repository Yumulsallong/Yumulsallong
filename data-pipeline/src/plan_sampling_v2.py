
import argparse
import csv
import json
import math

from pathlib import Path


# 1. 파일 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE = (
    BASE_DIR
    / "results/v2/cross_distribution"
    / "era_material_distribution_summary.json"
)

OUTPUT_DIR = BASE_DIR / "results/v2/sampling"


# 2. 검증된 재질별 모집단 정보 불러오기
def load_materials(path):

    summary = json.loads(
        path.read_text(encoding="utf-8")
    )

    if (
        summary["pair_type"] != "era_material"
        or not summary["validation"]["overall_passed"]
        or not summary["population"]["count_consistent"]
    ):
        raise ValueError(
            "검증된 교차 분포 결과가 필요합니다."
        )

    rows = summary["right_axis_summary"]

    materials = {
        row["code"]: {
            "name": row["name"],
            "count": int(row["marginal_count"])
        }
        for row in rows
    }

    if (
        len(rows) != 18
        or len(materials) != 18
        or any(
            row["category"] != "material"
            or not row["complete"]
            or materials[row["code"]]["count"] <= 0
            for row in rows
        )
    ):
        raise ValueError("재질 분류 또는 건수 오류")

    return summary, materials


# 3. 표본 배정
def allocate(counts, target, method, minimum=0):

    if not 0 < target <= sum(counts.values()):
        raise ValueError(
            "표본 크기가 모집단 범위를 벗어났습니다."
        )

    # 최소 표본 보장
    quota = {
        code: min(minimum, count)
        for code, count in counts.items()
    }

    if sum(quota.values()) > target:
        raise ValueError(
            "최소 보장량보다 표본 크기가 작습니다."
        )

    # 배정 방식별 가중치
    weights = {
        code: (
            1.0 if method == "EQUAL"
            else math.sqrt(count) if method == "SQRT"
            else float(count)
        )
        for code, count in counts.items()
    }

    remaining = target - sum(quota.values())

    while remaining:

        active = [
            code for code in counts
            if quota[code] < counts[code]
        ]

        weight_sum = sum(
            weights[code] for code in active
        )

        ideal = {
            code: remaining * weights[code] / weight_sum
            for code in active
        }

        # 모집단 건수를 초과하지 않도록 제한
        saturated = [
            code for code in active
            if ideal[code] >= counts[code] - quota[code]
        ]

        if saturated:

            for code in saturated:

                added = counts[code] - quota[code]

                quota[code] += added
                remaining -= added

            continue

        # 이론적 배정량을 정수로 변환
        floors = {
            code: math.floor(ideal[code])
            for code in active
        }

        for code, count in floors.items():
            quota[code] += count

        remaining -= sum(floors.values())

        # 최대 나머지 방식
        order = sorted(
            active,
            key=lambda code: (
                -(ideal[code] - floors[code]),
                code
            )
        )

        for code in order[:remaining]:
            quota[code] += 1

        remaining = 0

    # 배정 결과 검증
    if (
        sum(quota.values()) != target
        or any(
            not 0 <= quota[code] <= counts[code]
            for code in counts
        )
    ):
        raise ValueError("표본 배정 검증 실패")

    return quota


# 4. CSV 저장
def save_csv(path, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


# 5. 표본 배정 비교 실험
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--targets",
        nargs="+",
        type=int,
        default=[500, 1000, 1500, 2000, 3000]
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=SOURCE
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR
    )

    args = parser.parse_args()

    source, materials = load_materials(args.source)

    counts = {
        code: material["count"]
        for code, material in materials.items()
    }

    total = sum(counts.values())

    methods = [
        ("PROPORTIONAL", 0),
        ("EQUAL", 0),
        ("SQRT", 0),
        ("HYBRID_10", 10),
        ("HYBRID_20", 20)
    ]

    details = []
    comparison = []

    print("=" * 65)
    print("유물살롱 V2 표본 배정 방식 비교")
    print("=" * 65)

    print(f"재질별 모집단 건수 합계: {total:,}")
    print(f"재질 분류: {len(counts)}개")
    print(f"배정 실험: {len(methods)}개")
    print()

    for target in sorted(set(args.targets)):

        for method, minimum in methods:

            quota = allocate(
                counts,
                target,
                method,
                minimum
            )

            # 모집단과 표본 분포의 차이 계산
            tv = 0.5 * sum(
                abs(
                    quota[code] / target
                    - counts[code] / total
                )
                for code in counts
            )

            row = {
                "target": target,
                "method": method,
                "minimum_guarantee": minimum,
                "allocated_total": sum(quota.values()),
                "covered_strata": sum(
                    n > 0 for n in quota.values()
                ),
                "under_5_strata": sum(
                    n < 5 for n in quota.values()
                ),
                "min_allocation": min(quota.values()),
                "max_allocation": max(quota.values()),
                "max_share_pct": round(
                    max(quota.values()) / target * 100,
                    4
                ),
                "tv_distance": round(tv, 6),
                "passed": True
            }

            comparison.append(row)

            print(
                f"{target:5,} / {method:12} | "
                f"층={row['covered_strata']:2}/18 | "
                f"최소={row['min_allocation']:3} | "
                f"최대={row['max_allocation']:4} | "
                f"5건 미만={row['under_5_strata']:2} | "
                f"TV={tv:.4f}"
            )

            for code in sorted(counts):

                details.append({
                    "target": target,
                    "method": method,
                    "material_code": code,
                    "material_name": materials[code]["name"],
                    "population_count": counts[code],
                    "population_share_pct": round(
                        counts[code] / total * 100,
                        6
                    ),
                    "sample_count": quota[code],
                    "sample_share_pct": round(
                        quota[code] / target * 100,
                        6
                    )
                })

    # 6. 실험 결과 저장
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        args.output_dir / "allocation_comparison.csv",
        comparison
    )

    save_csv(
        args.output_dir / "allocation_by_material.csv",
        details
    )

    summary = {
        "analysis": "V2_SAMPLING_ALLOCATION_COMPARISON",
        "source_finished_at": source["finished_at"],
        "population": source["population"],
        "material_count_sum": total,
        "material_strata": len(counts),
        "experiment_count": len(comparison),
        "experiments": comparison,
        "overall_passed": all(
            row["passed"] for row in comparison
        )
    }

    summary_path = (
        args.output_dir / "allocation_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print()
    print("=" * 65)
    print("파일 저장 완료")
    print("allocation_comparison.csv")
    print("allocation_by_material.csv")
    print("allocation_summary.json")
    print()
    print("최종 배정 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
