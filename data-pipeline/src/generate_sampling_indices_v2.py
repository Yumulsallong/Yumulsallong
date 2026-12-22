
import argparse
import csv
import hashlib
import json
import math
import random
import sys

from collections import defaultdict
from pathlib import Path

from build_sampling_plan_v2 import (
    METHOD,
    TARGETS,
    MINIMUM,
    RANDOM_SEED
)


# 1. 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "results/v2/sampling/live"
OUTPUT_DIR = BASE_DIR / "results/v2/sampling/indices"


# 2. 파일 해시 계산
def sha256(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


# 3. CSV 파일 저장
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


# 4. 최신 표본 수집 계획 불러오기
def load_plan(directory):

    summary_path = (
        directory / "sampling_live_summary.json"
    )

    plan_path = (
        directory / "sampling_live_plan.csv"
    )

    summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    if (
        summary["status"] != "PASS"
        or not summary["overall_passed"]
        or not summary["population_count_consistent"]
        or summary["start_population_count"]
        != summary["end_population_count"]
        or summary["method"] != METHOD
        or summary["probes_passed"]
        != summary["probes_total"]
    ):
        raise ValueError(
            "최신 API 검증을 먼저 완료하세요."
        )

    with plan_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    codes = sorted({
        row["material_code"]
        for row in rows
    })

    if (
        len(codes) != 18
        or len(rows) != 18 * len(TARGETS)
    ):
        raise ValueError(
            "재질 또는 계획 행 수 오류"
        )

    lookup = {
        (
            int(row["stage"]),
            row["material_code"]
        ): row
        for row in rows
    }

    expected = {
        (stage, code)
        for stage in range(1, len(TARGETS) + 1)
        for code in codes
    }

    if set(lookup) != expected:

        raise ValueError(
            "단계별 재질 조합 중복 또는 누락"
        )

    # 단계별 표본 수 검증
    for stage, target in enumerate(
        TARGETS,
        start=1
    ):

        if sum(
            int(lookup[stage, code]["target_count"])
            for code in codes
        ) != target:

            raise ValueError(
                "단계별 목표 건수 불일치"
            )

    # 재질별 누적 배정량 및 모집단 검증
    for code in codes:

        first = lookup[1, code]

        count = int(first["population_count"])
        size = int(first["page_size"])

        previous = 0

        for stage, target in enumerate(
            TARGETS,
            start=1
        ):

            row = lookup[stage, code]

            quota = int(row["target_count"])

            if (
                count <= 0
                or size <= 0
                or row["run_id"] != summary["run_id"]
                or int(row["target"]) != target
                or int(row["population_count"]) != count
                or row["material_name"]
                != first["material_name"]
                or int(row["page_size"]) != size
                or size != int(summary["page_size"])
                or int(row["page_count"])
                != math.ceil(count / size)
                or int(row["random_seed"]) != RANDOM_SEED
                or int(row["previous_target_count"])
                != previous
                or int(row["additional_count"])
                != quota - previous
                or not max(
                    previous,
                    min(MINIMUM, count)
                ) <= quota <= count
            ):

                raise ValueError(
                    f"수집 계획 불일치: "
                    f"{code}, 단계 {stage}"
                )

            previous = quota

    return (
        summary,
        lookup,
        codes,
        sha256(plan_path),
        sha256(summary_path)
    )


# 5. 재질별 무작위 추출 위치 생성
def create_indices(summary, lookup, codes):

    rows = []

    for code in codes:

        first = lookup[1, code]

        count = int(first["population_count"])
        size = int(first["page_size"])

        max_quota = int(
            lookup[len(TARGETS), code]["target_count"]
        )

        # 재질별 독립적인 난수 시드 생성
        seed = int.from_bytes(
            hashlib.sha256(
                f"{RANDOM_SEED}:{code}".encode("utf-8")
            ).digest()[:8],
            "big"
        )

        rng = random.Random(seed)

        # 비복원 무작위 표본 추출
        positions = rng.sample(
            range(count),
            max_quota
        )

        previous = 0

        for stage, target in enumerate(
            TARGETS,
            start=1
        ):

            quota = int(
                lookup[stage, code]["target_count"]
            )

            # 현재 단계에서 추가할 위치만 선택
            for k in range(previous, quota):

                position = positions[k]

                page, row_index = divmod(
                    position,
                    size
                )

                rows.append({
                    "run_id": summary["run_id"],
                    "stage": stage,
                    "target": target,
                    "material_code": code,
                    "material_name": first["material_name"],
                    "population_count": count,
                    "page_size": size,
                    "draw_rank": k + 1,
                    "position": position,
                    "page_no": page + 1,
                    "row_index": row_index,
                    "sample_key": f"{code}:{position}",
                    "random_seed": RANDOM_SEED,
                    "stratum_seed": seed
                })

            previous = quota

    # 수집 순서 정렬
    rows.sort(
        key=lambda row: (
            row["stage"],
            row["material_code"],
            row["draw_rank"]
        )
    )

    # 전체 추출 건수 및 중복 검증
    if (
        len(rows) != TARGETS[-1]
        or len({
            row["sample_key"]
            for row in rows
        }) != len(rows)
    ):

        raise ValueError(
            "추출 인덱스 건수 또는 중복 오류"
        )

    # 페이지 번호 및 내부 행 인덱스 검증
    for row in rows:

        position = (
            (row["page_no"] - 1)
            * row["page_size"]
            + row["row_index"]
        )

        if (
            position != row["position"]
            or not 0 <= position < row["population_count"]
            or not 0 <= row["row_index"] < row["page_size"]
        ):

            raise ValueError(
                "페이지 위치 변환 오류"
            )

    return rows


# 6. 동일한 페이지의 API 요청 그룹화
def group_pages(rows):

    grouped = defaultdict(list)

    for row in rows:

        key = (
            row["stage"],
            row["material_code"],
            row["page_no"]
        )

        grouped[key].append(row)

    requests = []

    for (stage, code, page), items in sorted(
        grouped.items()
    ):

        first = items[0]

        requests.append({
            "run_id": first["run_id"],
            "stage": stage,
            "target": first["target"],
            "material_code": code,
            "material_name": first["material_name"],
            "population_count": first["population_count"],
            "page_size": first["page_size"],
            "page_no": page,
            "row_indices": json.dumps(
                sorted(
                    row["row_index"]
                    for row in items
                )
            ),
            "sample_count": len(items)
        })

    return requests


# 7. 전체 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR
    )

    args = parser.parse_args()

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_path = (
        args.output_dir / "sampling_index_summary.json"
    )

    # 이전 실행 결과의 잘못된 재사용 방지
    summary_path.write_text(
        json.dumps({
            "overall_passed": False,
            "status": "RUNNING"
        }),
        encoding="utf-8"
    )

    source, lookup, codes, plan_hash, source_hash = (
        load_plan(args.input_dir)
    )

    indices = create_indices(
        source,
        lookup,
        codes
    )

    requests = group_pages(indices)

    stages = []
    previous = 0

    print("=" * 65)
    print("유물살롱 V2 무작위 표본 추출 인덱스 생성")
    print("=" * 65)

    # 8. 단계별 검증
    for stage, target in enumerate(
        TARGETS,
        start=1
    ):

        selected = [
            row for row in indices
            if row["stage"] == stage
        ]

        pages = [
            row for row in requests
            if row["stage"] == stage
        ]

        if (
            len(selected) != target - previous
            or sum(
                row["sample_count"]
                for row in pages
            ) != len(selected)
            or any(
                sum(
                    row["material_code"] == code
                    for row in selected
                ) != int(
                    lookup[stage, code]["additional_count"]
                )
                for code in codes
            )
        ):

            raise ValueError(
                f"단계 {stage} 추출량 불일치"
            )

        stages.append({
            "stage": stage,
            "target": target,
            "additional_samples": len(selected),
            "planned_page_requests": len(pages)
        })

        print(
            f"단계 {stage}: "
            f"누적 {target:,}건 / "
            f"추가 {len(selected):,}건 / "
            f"목록 API 예정 {len(pages):,}회"
        )

        previous = target

    # 9. 결과 저장
    index_path = (
        args.output_dir / "sampling_indices.csv"
    )

    request_path = (
        args.output_dir / "sampling_page_requests.csv"
    )

    save_csv(index_path, indices)
    save_csv(request_path, requests)

    result = {
        "run_id": source["run_id"],
        "method": METHOD,
        "sampling_mode": (
            "NESTED_STRATIFIED_POSITION_SAMPLING"
        ),
        "random_seed": RANDOM_SEED,
        "python_version": sys.version.split()[0],
        "source_plan_sha256": plan_hash,
        "source_summary_sha256": source_hash,
        "indices_sha256": sha256(index_path),
        "page_requests_sha256": sha256(request_path),
        "index_count": len(indices),
        "unique_sample_key_count": len({
            row["sample_key"]
            for row in indices
        }),
        "page_request_count": len(requests),
        "stages": stages,
        "api_called": False,
        "collection_started": False,
        "overall_passed": True,
        "status": "PASS"
    }

    summary_path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    print()
    print(f"전체 추출 위치: {len(indices):,}건")

    print(
        f"고유 추출 키: "
        f"{result['unique_sample_key_count']:,}개"
    )

    print("최종 인덱스 검증: PASS")
    print("실제 유물 수집: PENDING")
    print("=" * 65)


if __name__ == "__main__":

    main()
