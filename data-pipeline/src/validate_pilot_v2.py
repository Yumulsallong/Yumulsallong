
import argparse
import csv
import hashlib
import json

from collections import Counter, defaultdict
from pathlib import Path


# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data/raw/v2/collection"
INDEX_DIR = BASE_DIR / "results/v2/sampling/indices"
RESULT_DIR = BASE_DIR / "results/v2/collection"

TARGET = 500


# 2. 공통 함수
def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def text(value):

    return (
        value.strip()
        if isinstance(value, str)
        else ""
    )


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


# 3. 전체 검증 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR
    )

    parser.add_argument(
        "--index-dir",
        type=Path,
        default=INDEX_DIR
    )

    parser.add_argument(
        "--result-dir",
        type=Path,
        default=RESULT_DIR
    )

    args = parser.parse_args()

    # 3-1. 수집 결과 및 추출 계획 조회
    collection = read_json(
        args.result_dir / "collection_summary_500.json"
    )

    index = read_json(
        args.index_dir / "sampling_index_summary.json"
    )

    manifest_path = (
        args.index_dir / "sampling_indices.csv"
    )

    run_id = collection["run_id"]

    if (
        collection["status"] != "COMPLETE"
        or not collection["overall_passed"]
        or not collection["end_population_verified"]
        or collection["collected_count"] != TARGET
        or not index["overall_passed"]
        or index["status"] != "PASS"
        or index["run_id"] != run_id
        or not run_id.isalnum()
        or sha256(manifest_path)
        != index["indices_sha256"]
    ):

        raise ValueError(
            "수집 결과 또는 추출 계획 검증 실패"
        )

    # 3-2. 최초 추출 계획 불러오기
    with manifest_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        manifest = [
            row for row in csv.DictReader(file)
            if int(row["stage"]) == 1
        ]

    expected = {
        row["sample_key"]: row
        for row in manifest
    }

    if (
        len(manifest) != TARGET
        or len(expected) != TARGET
        or any(
            row["run_id"] != run_id
            for row in manifest
        )
    ):

        raise ValueError(
            "초기 표본 계획 오류"
        )

    # 3-3. 실제 수집 데이터 불러오기
    run_dir = args.raw_dir / run_id

    data_path = (
        run_dir / "artifacts_500.jsonl"
    )

    records = [
        json.loads(line)
        for line in data_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    checkpoint = read_json(
        run_dir / "checkpoint_500.json"
    )

    # 4. 데이터 무결성 검증
    sample_keys = [
        row.get("_sampling", {}).get("sample_key")
        for row in records
    ]

    ids = [
        text(row.get("id"))
        for row in records
    ]

    metadata_errors = 0
    filter_errors = 0
    image_fields = 0

    mapping = {
        "stage": "stage",
        "position": "position",
        "source_page": "page_no",
        "source_row": "row_index",
        "draw_rank": "draw_rank",
        "random_seed": "random_seed"
    }

    for record in records:

        info = record.get("_sampling", {})

        exp = expected.get(
            info.get("sample_key")
        )

        # 표본 추출 메타데이터 일치 검증
        if (
            exp is None
            or info.get("run_id") != run_id
            or info.get("stratum_code")
            != exp["material_code"]
            or any(
                info.get(k) != int(exp[v])
                for k, v in mapping.items()
            )
        ):

            metadata_errors += 1

        # 국적 및 재질 필터 검증
        if (
            not text(
                record.get("nationalityCode")
            ).startswith("PS06001")
            or exp is None
            or not text(
                record.get("materialCode")
            ).startswith(exp["material_code"])
        ):

            filter_errors += 1

        # 이미지 및 인증키 관련 필드 검증
        image_fields += sum(
            any(
                token in key.lower()
                for token in (
                    "img",
                    "image",
                    "servicekey"
                )
            )
            for key in record
        )

    # 5. 재질별 표본 배정량 검증
    planned_counts = Counter(
        row["material_code"]
        for row in manifest
    )

    actual_counts = Counter(
        text(row.get("materialCode"))[:7]
        or "MISSING"
        for row in records
    )

    validation = {
        "target_count": TARGET,
        "actual_count": len(records),
        "unique_id_count": len(set(ids) - {""}),
        "missing_id_count": ids.count(""),
        "duplicate_id_count": (
            len([value for value in ids if value])
            - len(set(ids) - {""})
        ),
        "unique_sample_key_count": len(
            set(sample_keys) - {None, ""}
        ),
        "sample_keys_passed": (
            set(sample_keys) == set(expected)
        ),
        "order_passed": (
            sample_keys
            == [
                row["sample_key"]
                for row in manifest
            ]
        ),
        "metadata_error_count": metadata_errors,
        "filter_error_count": filter_errors,
        "image_field_count": image_fields,
        "material_allocation_passed": (
            planned_counts == actual_counts
        ),
        "checkpoint_passed": (
            checkpoint["status"] == "COMPLETE"
            and checkpoint["run_id"] == run_id
            and checkpoint["indices_sha256"]
            == index["indices_sha256"]
            and checkpoint["records"] == {
                row["_sampling"]["sample_key"]: row
                for row in records
                if row.get(
                    "_sampling", {}
                ).get("sample_key")
            }
        )
    }

    validation["passed"] = (
        len(records) == TARGET
        and validation["unique_id_count"] == TARGET
        and validation["unique_sample_key_count"] == TARGET
        and validation["sample_keys_passed"]
        and validation["order_passed"]
        and metadata_errors == 0
        and filter_errors == 0
        and image_fields == 0
        and validation["material_allocation_passed"]
        and validation["checkpoint_passed"]
    )

    # 6. 필드별 데이터 품질 분석
    fields = [
        "nameKr",
        "name",
        "nationalityCode",
        "nationalityName2",
        "materialCode",
        "materialName1",
        "purposeCode",
        "purposeName1",
        "museumName2",
        "desc",
        "indexWord"
    ]

    quality = {}

    for field in fields:

        valid = sum(
            bool(text(row.get(field)))
            for row in records
        )

        quality[field] = {
            "valid_count": valid,
            "missing_count": len(records) - valid,
            "coverage_pct": (
                round(valid / len(records) * 100, 4)
                if records else 0
            )
        }

    # 7. 유물명 중복 분석
    names = [
        " ".join(
            (
                text(row.get("nameKr"))
                or text(row.get("name"))
            ).split()
        )
        for row in records
    ]

    name_counts = Counter(
        name for name in names
        if name
    )

    # 8. 재질/시대/용도 분포 분석
    axes = [
        (
            "material",
            "materialCode",
            "materialName1",
            7
        ),
        (
            "era",
            "nationalityCode",
            "nationalityName2",
            10
        ),
        (
            "purpose",
            "purposeCode",
            "purposeName1",
            7
        )
    ]

    distributions = []

    for axis, code_field, name_field, size in axes:

        counts = Counter()

        labels = defaultdict(Counter)

        for row in records:

            raw_code = text(
                row.get(code_field)
            )

            code = (
                raw_code[:size]
                if len(raw_code) >= size
                else "MISSING"
            )

            counts[code] += 1

            name = text(
                row.get(name_field)
            )

            if name:

                labels[code][name] += 1

        for code, count in counts.most_common():

            label = labels[code].most_common(1)

            distributions.append({
                "axis": axis,
                "code": code,
                "observed_name": (
                    label[0][0] if label else ""
                ),
                "count": count,
                "ratio_pct": round(
                    count / len(records) * 100,
                    4
                )
            })

    # 9. 계획 및 실제 배정 비교
    allocations = [
        {
            "material_code": code,
            "planned": planned_counts[code],
            "actual": actual_counts[code],
            "difference": (
                actual_counts[code]
                - planned_counts[code]
            )
        }
        for code in sorted(
            set(planned_counts)
            | set(actual_counts)
        )
    ]

    # 10. 최종 검증 결과 저장
    summary = {
        "run_id": run_id,
        "data_sha256": sha256(data_path),
        "indices_sha256": index["indices_sha256"],
        "validation": validation,
        "field_quality": quality,
        "name_quality": {
            "missing_name_count": names.count(""),
            "unique_name_count": len(name_counts),
            "duplicate_name_count": (
                sum(name_counts.values())
                - len(name_counts)
            ),
            "top_duplicate_names": [
                {
                    "name": name,
                    "count": count
                }
                for name, count
                in name_counts.most_common(10)
                if count > 1
            ]
        }
    }

    save_csv(
        args.result_dir / "pilot_material_validation_500.csv",
        allocations
    )

    if distributions:

        save_csv(
            args.result_dir / "pilot_distribution_500.csv",
            distributions
        )

    summary_path = (
        args.result_dir / "pilot_validation_500.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print("=" * 65)
    print("유물살롱 V2 초기 표본 무결성 및 품질 검증")
    print("=" * 65)

    print("\n[무결성]")

    for key, value in validation.items():

        print(f"{key}: {value}")

    print("\n[필드 품질]")

    for field, result in quality.items():

        print(
            f"{field}: "
            f"유효={result['valid_count']}, "
            f"누락={result['missing_count']}, "
            f"충족률={result['coverage_pct']:.2f}%"
        )

    print("\n[유물명]")

    print(
        f"유효 고유 명칭: {len(name_counts)}"
    )

    print(
        f"유물명 누락: {names.count('')}"
    )

    print(
        f"중복 유물명 초과 건수: "
        f"{sum(name_counts.values()) - len(name_counts)}"
    )

    print()

    print(
        "최종 무결성 검증: "
        f"{'PASS' if validation['passed'] else 'FAIL'}"
    )

    print("=" * 65)

    return 0 if validation["passed"] else 1


if __name__ == "__main__":

    raise SystemExit(main())
