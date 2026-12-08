
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "results"

MODEL_ID = "E_B"
EXPECTED_DIMENSION = 384
TOLERANCE = 1e-5


def load_artifacts(target):
    path = PROCESSED_DIR / f"artifacts_{target}_processed.jsonl"

    with path.open("r", encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    return [
        record for record in records
        if record["analysis_eligible"]
    ]


def load_embeddings(target):
    directory = PROCESSED_DIR / f"embeddings_{target}"

    matrix = np.load(
        directory / f"{MODEL_ID}_matrix.npy",
        allow_pickle=False
    )

    index = pd.read_csv(
        directory / "artifact_index.csv",
        dtype={"artifact_id": str}
    )

    return matrix, index


def validate_input(matrix, index, artifacts, target):
    artifact_ids = [artifact["id"] for artifact in artifacts]
    index_ids = index["artifact_id"].tolist()

    checks = {
        "document_count_passed": bool(
            len(artifacts) == target
        ),
        "shape_passed": bool(
            matrix.shape == (target, EXPECTED_DIMENSION)
        ),
        "index_count_passed": bool(
            len(index) == target
        ),
        "index_order_passed": bool(
            index["row_index"].tolist() == list(range(target))
        ),
        "artifact_id_order_passed": bool(
            artifact_ids == index_ids
        ),
        "unique_id_passed": bool(
            len(set(index_ids)) == target
        ),
        "finite_passed": bool(
            np.isfinite(matrix).all()
        )
    }

    if matrix.ndim == 2:
        norms = np.linalg.norm(matrix, axis=1)

        checks["normalization_passed"] = bool(
            np.allclose(norms, 1.0, atol=TOLERANCE, rtol=0)
        )
    else:
        checks["normalization_passed"] = False

    checks["passed"] = all(checks.values())

    return checks


def calculate_similarity(matrix):
    matrix = matrix.astype(np.float32, copy=False)
    return matrix @ matrix.T


def validate_similarity(similarity, target):
    diagonal = np.diag(similarity)

    checks = {
        "shape_passed": bool(
            similarity.shape == (target, target)
        ),
        "finite_passed": bool(
            np.isfinite(similarity).all()
        ),
        "range_passed": bool(
            similarity.min() >= -1.0 - TOLERANCE
            and similarity.max() <= 1.0 + TOLERANCE
        ),
        "symmetry_passed": bool(
            np.allclose(
                similarity,
                similarity.T,
                atol=TOLERANCE,
                rtol=0
            )
        ),
        "diagonal_passed": bool(
            np.allclose(
                diagonal,
                1.0,
                atol=TOLERANCE,
                rtol=0
            )
        ),
        "maximum_symmetry_error": float(
            np.max(np.abs(similarity - similarity.T))
        ),
        "maximum_diagonal_error": float(
            np.max(np.abs(diagonal - 1.0))
        )
    }

    checks["passed"] = all([
        checks["shape_passed"],
        checks["finite_passed"],
        checks["range_passed"],
        checks["symmetry_passed"],
        checks["diagonal_passed"]
    ])

    return checks


def analyze_distribution(similarity):
    row_count = similarity.shape[0]

    # 자기 자신 및 대칭 중복 제거
    upper_indices = np.triu_indices(row_count, k=1)
    values = similarity[upper_indices]

    summary = {
        "unique_pair_count": int(values.size),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "standard_deviation": float(values.std()),
        "median": float(np.median(values)),
        "percentile_05": float(np.percentile(values, 5)),
        "percentile_25": float(np.percentile(values, 25)),
        "percentile_75": float(np.percentile(values, 75)),
        "percentile_95": float(np.percentile(values, 95)),
        "percentile_99": float(np.percentile(values, 99)),
        "negative_count": int(np.sum(values < 0)),
        "above_090_count": int(np.sum(values >= 0.9)),
        "above_095_count": int(np.sum(values >= 0.95)),
        "near_identical_count": int(
            np.sum(values >= 1.0 - TOLERANCE)
        )
    }

    bins = np.linspace(-1.0, 1.0, 21)
    counts, edges = np.histogram(values, bins=bins)

    distribution = pd.DataFrame({
        "lower_bound": edges[:-1].round(2),
        "upper_bound": edges[1:].round(2),
        "count": counts,
        "ratio": (counts / values.size * 100).round(6)
    })

    return summary, distribution


def find_neighbors(similarity, artifacts, top_k=5):
    results = []

    for i, anchor in enumerate(artifacts):
        order = np.argsort(
            -similarity[i],
            kind="stable"
        )

        # 자기 자신과 동일한 정규화 유물명 제외
        seen_names = {anchor["normalized_name"]}
        rank = 0

        for j in order:
            if i == j:
                continue

            candidate = artifacts[j]
            name = candidate["normalized_name"]

            if name in seen_names:
                continue

            seen_names.add(name)
            rank += 1

            results.append({
                "anchor_id": anchor["id"],
                "anchor_name": anchor["name"],
                "anchor_era": anchor["era"],
                "anchor_material": anchor["material"],
                "anchor_purpose": anchor["purpose"],
                "candidate_id": candidate["id"],
                "candidate_name": candidate["name"],
                "candidate_era": candidate["era"],
                "candidate_material": candidate["material"],
                "candidate_purpose": candidate["purpose"],
                "rank": rank,
                "cosine_similarity": round(
                    float(similarity[i, j]), 6
                )
            })

            if rank == top_k:
                break

    return pd.DataFrame(results)


def print_checks(title, checks):
    print(f"\n[{title}]")

    for key, value in checks.items():
        print(f"{key}: {value}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1000)
    args = parser.parse_args()

    target = args.target

    if target < 6:
        parser.error("--target must be at least 6")

    print("=" * 65)
    print("유물살롱 코사인 유사도 행렬 생성")
    print("=" * 65)

    artifacts = load_artifacts(target)
    matrix, index = load_embeddings(target)

    print(f"선택 모델: {MODEL_ID}")
    print(f"분석 대상: {len(artifacts):,}건")
    print(f"임베딩 행렬 크기: {matrix.shape}")

    input_checks = validate_input(
        matrix, index, artifacts, target
    )

    print_checks("입력 데이터 검증", input_checks)

    if not input_checks["passed"]:
        raise ValueError("입력 데이터 검증 실패")

    similarity = calculate_similarity(matrix)

    similarity_checks = validate_similarity(
        similarity, target
    )

    print_checks("유사도 행렬 검증", similarity_checks)

    if not similarity_checks["passed"]:
        raise ValueError("유사도 행렬 검증 실패")

    # 부동소수점 연산으로 인한 미세한 범위 초과 보정
    similarity = np.clip(similarity, -1.0, 1.0)
    np.fill_diagonal(similarity, 1.0)

    summary, distribution = analyze_distribution(similarity)

    print_checks("전체 유사도 분포", summary)

    print("\n[구간별 유사도 분포]")
    print(distribution.to_string(index=False))

    neighbors = find_neighbors(
        similarity, artifacts, top_k=5
    )

    neighbor_checks = {
        "expected_count": target * 5,
        "actual_count": int(len(neighbors)),
        "self_match_count": int(
            (neighbors["anchor_id"] ==
             neighbors["candidate_id"]).sum()
        ),
        "duplicate_pair_count": int(
            neighbors.duplicated(
                ["anchor_id", "candidate_id"]
            ).sum()
        )
    }

    neighbor_checks["passed"] = (
        neighbor_checks["expected_count"]
        == neighbor_checks["actual_count"]
        and neighbor_checks["self_match_count"] == 0
        and neighbor_checks["duplicate_pair_count"] == 0
    )

    print_checks("유사 유물 검색 검증", neighbor_checks)

    if not neighbor_checks["passed"]:
        raise ValueError("유사 유물 검색 검증 실패")

    print("\n[유사 유물 검색 예시]")

    sample_names = index["artifact_id"].head(3)

    for artifact_id in sample_names:
        sample = neighbors[
            neighbors["anchor_id"] == artifact_id
        ]

        print(f"\n기준 유물: {sample.iloc[0]['anchor_name']}")

        print(sample[
            [
                "rank",
                "candidate_name",
                "candidate_material",
                "cosine_similarity"
            ]
        ].to_string(index=False))

    output_dir = PROCESSED_DIR / f"similarity_{target}"
    output_dir.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    matrix_path = output_dir / f"{MODEL_ID}_similarity.npy"

    np.save(matrix_path, similarity)

    index.to_csv(
        output_dir / "artifact_index.csv",
        index=False,
        encoding="utf-8"
    )

    distribution.to_csv(
        RESULTS_DIR / f"similarity_distribution_{target}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    neighbors.to_csv(
        RESULTS_DIR / f"similarity_neighbors_{target}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    report = {
        "target_count": target,
        "model_id": MODEL_ID,
        "model_name": "intfloat/multilingual-e5-small",
        "embedding_dimension": int(matrix.shape[1]),
        "similarity_shape": list(similarity.shape),
        "similarity_matrix_size_bytes": int(similarity.nbytes),
        "input_validation": input_checks,
        "similarity_validation": similarity_checks,
        "similarity_distribution": summary,
        "neighbor_validation": neighbor_checks,
        "overall_passed": True
    }

    report_path = (
        RESULTS_DIR / f"similarity_summary_{target}.json"
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 65)
    print("코사인 유사도 행렬 생성 결과")
    print("=" * 65)

    print(f"행렬 크기: {similarity.shape}")
    print(f"행렬 자료형: {similarity.dtype}")
    print(f"고유 유물 쌍: {summary['unique_pair_count']:,}개")
    print(f"행렬 저장 완료: {matrix_path.name}")
    print(f"검증 결과 저장: {report_path.name}")
    print("최종 유사도 행렬 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()