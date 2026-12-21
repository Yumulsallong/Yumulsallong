
import argparse
import csv
import json
from itertools import product
from pathlib import Path


# ============================================================
# 1. 기본 설정
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    BASE_DIR / "results" / "v2" / "cross_distribution"
)

OUTPUT_DIR = (
    BASE_DIR / "results" / "v2" / "sampling"
)


# ============================================================
# 2. 기존 교차 분포 데이터 무결성 검증
# ============================================================

def load_verified_data(input_dir):

    summary_path = (
        input_dir
        / "era_material_distribution_summary.json"
    )

    csv_path = (
        input_dir
        / "era_material_distribution.csv"
    )

    with summary_path.open(
        encoding="utf-8"
    ) as file:

        summary = json.load(file)

    validation = summary["validation"]

    population = summary["population"]["start_count"]

    if not validation["overall_passed"]:
        raise ValueError(
            "교차 분포 검증 미완료"
        )

    if (
        summary["pair_type"] != "era_material"
        or population <= 0
        or population != summary["population"]["end_count"]
    ):
        raise ValueError(
            "교차 분포 모집단 검증 실패"
        )

    dimensions = {
        "era": {},
        "material": {},
    }

    for row in summary["marginals"]:

        category = row["left_category"]
        code = row["left_code"]
        count = int(row["count"])

        if (
            category not in dimensions
            or code in dimensions[category]
            or row["status"] != "SUCCESS"
            or not 0 <= count <= population
        ):
            raise ValueError(
                f"개별 분류 검증 실패: {code}"
            )

        dimensions[category][code] = {
            "name": row["left_name"],
            "count": count,
        }

    eras = dimensions["era"]
    materials = dimensions["material"]

    if (
        len(eras) != summary["left_class_count"]
        or len(materials) != summary["right_class_count"]
    ):
        raise ValueError(
            "분류 개수 불일치"
        )

    expected = set(
        product(eras, materials)
    )

    records = {}

    with csv_path.open(
        encoding="utf-8-sig",
        newline="",
    ) as file:

        for row in csv.DictReader(file):

            era = row["left_code"]
            material = row["right_code"]

            key = (
                era,
                material,
            )

            if (
                key not in expected
                or key in records
                or row["status"] != "SUCCESS"
                or row["pair_type"] != "era_material"
                or row["left_category"] != "era"
                or row["right_category"] != "material"
            ):
                raise ValueError(
                    f"조합 검증 실패: {key}"
                )

            count = int(row["count"])

            if (
                int(row["left_marginal"]) != eras[era]["count"]
                or int(row["right_marginal"]) != materials[material]["count"]
                or row["left_name"] != eras[era]["name"]
                or row["right_name"] != materials[material]["name"]
                or not 0 <= count <= min(
                    eras[era]["count"],
                    materials[material]["count"],
                )
            ):
                raise ValueError(
                    f"교차 건수 검증 실패: {key}"
                )

            records[key] = count

    if (
        set(records) != expected
        or len(records) != validation["expected_count"]
        or sum(records.values()) != summary["joint_count_sum"]
    ):
        raise ValueError(
            "교차 분포 CSV와 JSON 불일치"
        )

    return summary, eras, materials, records


# ============================================================
# 3. 비율 계산
# ============================================================

def ratio(numerator, denominator):

    return (
        round(
            numerator / denominator * 100,
            6,
        )
        if denominator
        else None
    )


# ============================================================
# 4. 재질별 시대 집중도 분석
# ============================================================

def analyze_material_concentration(
    eras,
    materials,
    records,
):

    results = []

    for material_code, material in materials.items():

        counts = [
            (
                era_code,
                records[(era_code, material_code)],
            )
            for era_code in eras
        ]

        counts.sort(
            key=lambda item: (
                -item[1],
                item[0],
            )
        )

        total = sum(
            count for _, count in counts
        )

        positive = sum(
            count > 0
            for _, count in counts
        )

        # HHI 계산
        hhi = (
            sum(
                (count / total) ** 2
                for _, count in counts
            )
            if total
            else None
        )

        dominant_code, dominant_count = counts[0]

        unknown_count = sum(
            count
            for code, count in counts
            if eras[code]["name"] == "시대미상"
        )

        results.append({
            "material_code": material_code,
            "material_name": material["name"],
            "material_count": material["count"],
            "joint_count_sum": total,
            "marginal_difference": (
                material["count"] - total
            ),
            "joint_sum_ratio": ratio(
                total,
                material["count"],
            ),
            "positive_era_count": positive,
            "zero_era_count": (
                len(eras) - positive
            ),
            "dominant_era": (
                eras[dominant_code]["name"]
                if total else None
            ),
            "dominant_era_count": dominant_count,
            "top1_ratio": ratio(
                dominant_count,
                total,
            ),
            "top3_ratio": ratio(
                sum(
                    count
                    for _, count in counts[:3]
                ),
                total,
            ),
            "unknown_era_ratio": ratio(
                unknown_count,
                total,
            ),
            "hhi": (
                round(hhi, 6)
                if hhi is not None
                else None
            ),
            "effective_era_count": (
                round(1 / hhi, 6)
                if hhi else None
            ),
        })

    return sorted(
        results,
        key=lambda row: (
            -row["material_count"],
            row["material_code"],
        ),
    )


# ============================================================
# 5. 표본 크기별 층화 배정 가능성 분석
# ============================================================

def analyze_allocation(
    strata,
    targets,
    strategy,
):

    total = sum(strata)

    positive = [
        count
        for count in strata
        if count > 0
    ]

    if not positive:

        raise ValueError(
            "양의 건수를 가진 층 없음"
        )

    results = []

    for target in targets:

        # 이론적 비례 배정량이 1건 미만
        lt1 = [
            count for count in positive
            if target * count < total
        ]

        # 이론적 비례 배정량이 5건 미만
        lt5 = [
            count for count in positive
            if target * count < 5 * total
        ]

        results.append({
            "strategy": strategy,
            "target": target,
            "total_strata": len(strata),
            "positive_strata": len(positive),
            "zero_strata": (
                len(strata) - len(positive)
            ),
            "count_sum": total,
            "expected_lt_1_strata": len(lt1),
            "expected_lt_5_strata": len(lt5),
            "expected_lt_1_count_share_pct": ratio(
                sum(lt1),
                total,
            ),
            "min_expected_allocation": round(
                target * min(positive) / total,
                6,
            ),
            "max_expected_allocation": round(
                target * max(positive) / total,
                6,
            ),
        })

    return results


# ============================================================
# 6. CSV 파일 저장
# ============================================================

def write_csv(path, rows):

    with path.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0]),
        )

        writer.writeheader()
        writer.writerows(rows)


# ============================================================
# 7. 전체 분석 실행
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--targets",
        nargs="+",
        type=int,
        default=[500, 1000, 2000],
    )

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )

    args = parser.parse_args()

    targets = sorted(
        set(args.targets)
    )

    if any(
        target <= 0
        for target in targets
    ):
        raise ValueError(
            "표본 크기는 양의 정수여야 합니다."
        )

    source, eras, materials, records = (
        load_verified_data(
            args.input_dir
        )
    )

    concentration = analyze_material_concentration(
        eras,
        materials,
        records,
    )

    # 재질 단일 층화 및 복합 층화 비교
    allocation = analyze_allocation(
        [
            item["count"]
            for item in materials.values()
        ],
        targets,
        "MATERIAL",
    ) + analyze_allocation(
        list(records.values()),
        targets,
        "ERA_MATERIAL",
    )

    population = source["population"]["start_count"]

    summary = {
        "analysis": "V2_STRATIFICATION_DIAGNOSTICS",
        "source": "era_material_distribution.csv",
        "source_finished_at": source["finished_at"],
        "population": population,
        "era_class_count": len(eras),
        "material_class_count": len(materials),
        "joint_strata_count": len(records),
        "positive_joint_strata_count": sum(
            count > 0
            for count in records.values()
        ),
        "zero_joint_strata_count": sum(
            count == 0
            for count in records.values()
        ),
        "material_count_sum": sum(
            item["count"]
            for item in materials.values()
        ),
        "joint_count_sum": sum(
            records.values()
        ),
        "material_era_concentration": concentration,
        "proportional_allocation_diagnostics": allocation,
        "notes": [
            "비율은 조회 건수 합계로 정규화한 탐색적 지표입니다.",
            "분류의 상호 배타성 및 완전성은 보장되지 않습니다.",
            "표본 배정량은 실제 정수 배정값이 아니라 이론적 기대 배정량입니다.",
            "미완료 재질-용도 교차 분포는 사용하지 않습니다.",
        ],
        "validation": {
            "input_passed": True,
            "overall_passed": True,
        },
    }

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_csv(
        args.output_dir
        / "material_era_concentration.csv",
        concentration,
    )

    write_csv(
        args.output_dir
        / "strata_feasibility.csv",
        allocation,
    )

    with (
        args.output_dir
        / "strata_analysis_summary.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

        file.write("\n")

    print("=" * 65)
    print("유물살롱 V2 모집단 편중 및 층화 기준 분석")
    print("=" * 65)

    print(f"모집단: {population:,}건")

    print(
        f"양의 교차 조합: "
        f"{summary['positive_joint_strata_count']}개"
    )

    print("\n[재질별 시대 집중도]")

    for row in concentration:

        print(
            f"{row['material_name']}: "
            f"{row['dominant_era']}, "
            f"상위 1개 비율={row['top1_ratio']}%, "
            f"HHI={row['hhi']}, "
            f"유효 시대 수={row['effective_era_count']}"
        )

    print("\n[표본 크기별 비례 추출 진단]")

    for row in allocation:

        print(
            f"{row['strategy']} / "
            f"{row['target']:,}건: "
            f"양의 층={row['positive_strata']}, "
            f"1건 미만={row['expected_lt_1_strata']}, "
            f"5건 미만={row['expected_lt_5_strata']}"
        )

    print("\n최종 검증: PASS")


if __name__ == "__main__":

    try:
        main()

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:

        print(f"[FAIL] 분석 중단: {exc}")

        raise SystemExit(1)
