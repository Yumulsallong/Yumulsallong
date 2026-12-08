import argparse
import json
import time

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from vectorize_embeddings import (
    load_artifacts,
    load_model,
    create_artifact_index,
    validate_tfidf_index,
    EXPECTED_DIMENSION,
    BATCH_SIZE,
    TEXT_PREFIX
)


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

FIELDS = [
    "name",
    "era",
    "material",
    "purpose",
    "description"
]

GENERIC_LABELS = {
    "미상",
    "시대미상",
    "국적미상",
    "기타",
    "기타자료"
}

WEIGHT_PROFILES = {
    "W1": {
        "name": 0.60,
        "era": 0.10,
        "material": 0.15,
        "purpose": 0.05,
        "description": 0.10
    },
    "W2": {
        "name": 0.40,
        "era": 0.10,
        "material": 0.15,
        "purpose": 0.10,
        "description": 0.25
    },
    "W3": {
        "name": 0.25,
        "era": 0.10,
        "material": 0.15,
        "purpose": 0.10,
        "description": 0.40
    }
}


# 필드별 입력값 정리
def get_field_value(item, field):

    value = str(item.get(field) or "").strip()

    if field in {"era", "material", "purpose"}:
        if value in GENERIC_LABELS:
            return ""

    return value


# 필드별 임베딩 생성
def create_field_embeddings(model, artifacts, field):

    values = [
        get_field_value(item, field)
        for item in artifacts
    ]

    # 동일한 값은 한 번만 벡터화
    unique_values = sorted({
        value for value in values
        if value
    })

    matrix = np.zeros(
        (len(artifacts), EXPECTED_DIMENSION),
        dtype=np.float32
    )

    start = time.perf_counter()

    if unique_values:

        texts = [
            TEXT_PREFIX + value
            for value in unique_values
        ]

        vectors = model.encode(
            texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        vector_lookup = dict(
            zip(unique_values, vectors)
        )

        for index, value in enumerate(values):

            if value:
                matrix[index] = vector_lookup[value]

    elapsed = time.perf_counter() - start

    valid_count = sum(bool(value) for value in values)

    norms = np.linalg.norm(matrix, axis=1)
    valid_mask = np.array([bool(value) for value in values])

    passed = bool(
        matrix.shape == (
            len(artifacts), EXPECTED_DIMENSION
        )
        and np.isfinite(matrix).all()
        and np.allclose(
            norms[valid_mask], 1.0, atol=1e-5
        )
        and np.all(norms[~valid_mask] == 0)
    )

    summary = {
        "field": field,
        "valid_count": valid_count,
        "missing_count": len(values) - valid_count,
        "unique_value_count": len(unique_values),
        "embedding_dimension": EXPECTED_DIMENSION,
        "elapsed_seconds": round(elapsed, 2),
        "passed": passed
    }

    print(f"\n[{field.upper()}]")
    print(f"유효 데이터: {valid_count}")
    print(f"고유 값: {len(unique_values)}")
    print(f"결측 데이터: {summary['missing_count']}")
    print(f"벡터 생성 시간: {elapsed:.2f}초")
    print("검증:", "PASS" if passed else "FAIL")

    if not passed:
        raise RuntimeError(f"{field} 벡터 검증 실패")

    return matrix, summary


# 가중치 기반 벡터 결합
def combine_weighted_embeddings(field_matrices, weights):

    if not np.isclose(sum(weights.values()), 1.0):
        raise ValueError("필드별 가중치 합이 1이 아닙니다.")

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("음수 가중치는 사용할 수 없습니다.")

    weighted_parts = []

    for field in FIELDS:

        matrix = field_matrices[field]

        weighted = matrix * np.sqrt(weights[field])

        weighted_parts.append(weighted)

    combined = np.concatenate(
        weighted_parts,
        axis=1
    ).astype(np.float32)

    norms = np.linalg.norm(
        combined,
        axis=1,
        keepdims=True
    )

    if np.any(norms == 0):
        raise RuntimeError("결합 벡터에 제로 벡터 존재")

    normalized = combined / norms

    return normalized


# 결합 벡터 품질 검증
def validate_weighted_matrix(matrix, expected_count):

    norms = np.linalg.norm(matrix, axis=1)

    expected_dimension = (
        EXPECTED_DIMENSION * len(FIELDS)
    )

    result = {
        "document_count": int(matrix.shape[0]),
        "dimension": int(matrix.shape[1]),
        "zero_vector_count": int(
            np.count_nonzero(norms == 0)
        ),
        "finite_passed": bool(
            np.isfinite(matrix).all()
        ),
        "normalization_passed": bool(
            np.allclose(norms, 1.0, atol=1e-5)
        ),
        "shape_passed": matrix.shape == (
            expected_count,
            expected_dimension
        )
    }

    result["passed"] = (
        result["zero_vector_count"] == 0
        and result["finite_passed"]
        and result["normalization_passed"]
        and result["shape_passed"]
    )

    return result


# 동일 유물명 반복 영향 보정 가중치
def create_selection_weights(artifacts):

    names = [
        item["normalized_name"]
        for item in artifacts
    ]

    if not all(names):
        raise RuntimeError("유물명 가중치 계산 대상 오류")

    frequency = Counter(names)

    counts = np.array([
        frequency[name] for name in names
    ], dtype=np.float64)

    uniform = np.ones(
        len(names), dtype=np.float64
    )

    sqrt_inverse = 1.0 / np.sqrt(counts)

    inverse = 1.0 / counts

    # 전체 가중치 합을 1로 정규화
    uniform /= uniform.sum()

    sqrt_inverse /= sqrt_inverse.sum()

    inverse /= inverse.sum()

    df = pd.DataFrame({
        "row_index": range(len(artifacts)),
        "artifact_id": [
            item["id"] for item in artifacts
        ],
        "normalized_name": names,
        "name_frequency": counts.astype(int),
        "uniform_weight": uniform,
        "sqrt_inverse_weight": sqrt_inverse,
        "inverse_weight": inverse
    })

    group_weights = df.groupby(
        "normalized_name"
    )["inverse_weight"].sum()

    uniform_passed = bool(
        np.isclose(uniform.sum(), 1.0)
    )

    sqrt_inverse_passed = bool(
        np.isclose(sqrt_inverse.sum(), 1.0)
    )

    inverse_passed = bool(
        np.isclose(inverse.sum(), 1.0)
    )

    group_balance_passed = bool(
        np.allclose(
            group_weights.to_numpy(),
            1.0 / len(frequency)
        )
    )

    summary = {
        "total_artifacts": len(artifacts),
        "unique_names": len(frequency),
        "max_name_frequency": int(counts.max()),
        "uniform_weight_sum": float(uniform.sum()),
        "sqrt_inverse_weight_sum": float(
            sqrt_inverse.sum()
        ),
        "inverse_weight_sum": float(inverse.sum()),
        "uniform_passed": uniform_passed,
        "sqrt_inverse_passed": sqrt_inverse_passed,
        "inverse_passed": inverse_passed,
        "group_balance_passed": group_balance_passed
    }

    summary["passed"] = (
        uniform_passed
        and sqrt_inverse_passed
        and inverse_passed
        and group_balance_passed
    )

    return df, summary


# 기존 E_A 임베딩과 유물명 벡터 일치 확인
def validate_name_embeddings(matrix, target):

    existing_file = (
        PROCESSED_DIR
        / f"embeddings_{target}"
        / "E_A_matrix.npy"
    )

    existing = np.load(
        existing_file, allow_pickle=False
    )

    if existing.shape != matrix.shape:
        raise RuntimeError("기존 E_A 벡터 크기 불일치")

    if not np.isfinite(existing).all():
        raise RuntimeError("기존 E_A 벡터 유한성 검증 실패")

    similarities = np.sum(
        existing * matrix,
        axis=1
    )

    minimum_similarity = float(
        similarities.min()
    )

    passed = minimum_similarity >= 0.9999

    return {
        "minimum_similarity": minimum_similarity,
        "average_similarity": float(
            similarities.mean()
        ),
        "passed": passed
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        choices=[1000, 2000, 4000],
        default=1000
    )

    args = parser.parse_args()

    target = args.target

    artifacts = load_artifacts(target)

    output_dir = (
        PROCESSED_DIR / f"weighted_{target}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("유물살롱 필드별 가중치 기반 임베딩")
    print("=" * 65)

    print(f"분석 유물: {len(artifacts):,}건")
    print(f"필드 수: {len(FIELDS)}")
    print(f"가중치 실험: {len(WEIGHT_PROFILES)}개")

    # 1. 유물 ID 순서 검증
    index_df = create_artifact_index(artifacts)

    validate_tfidf_index(index_df, target)

    embedding_index = pd.read_csv(
        PROCESSED_DIR
        / f"embeddings_{target}"
        / "artifact_index.csv",
        encoding="utf-8-sig",
        dtype={"artifact_id": str},
        keep_default_na=False
    )

    if (
        index_df["artifact_id"].tolist()
        != embedding_index["artifact_id"].tolist()
        or index_df["row_index"].tolist()
        != embedding_index["row_index"].tolist()
    ):
        raise RuntimeError("기존 임베딩 인덱스 불일치")

    index_df.to_csv(
        output_dir / "artifact_index.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 2. 기존 임베딩 모델 설정 불러오기
    report_path = (
        RESULT_DIR
        / f"embedding_validation_{target}.json"
    )

    with report_path.open(encoding="utf-8") as file:
        previous_report = json.load(file)

    model = load_model(
        previous_report.get("requested_revision")
    )

    # 3. 필드별 벡터 생성
    field_matrices = {}
    field_results = []

    for field in FIELDS:

        matrix, summary = create_field_embeddings(
            model, artifacts, field
        )

        field_matrices[field] = matrix

        field_results.append(summary)

        np.save(
            output_dir / f"{field}_matrix.npy",
            matrix
        )

    # 4. 기존 유물명 벡터 일관성 검증
    name_validation = validate_name_embeddings(
        field_matrices["name"],
        target
    )

    print("\n[E_A 유물명 벡터 비교]")
    print(name_validation)

    if not name_validation["passed"]:
        raise RuntimeError("기존 E_A 임베딩과 불일치")

    # 5. 가중치별 결합 실험
    experiment_results = []

    for experiment_id, weights in WEIGHT_PROFILES.items():

        matrix = combine_weighted_embeddings(
            field_matrices,
            weights
        )

        validation = validate_weighted_matrix(
            matrix,
            len(artifacts)
        )

        result = {
            "experiment_id": experiment_id,
            "weights": weights,
            **validation
        }

        if not validation["passed"]:
            raise RuntimeError(
                f"{experiment_id} 검증 실패"
            )

        np.save(
            output_dir / f"{experiment_id}_matrix.npy",
            matrix
        )

        experiment_results.append(result)

        print(f"\n[{experiment_id}]")
        print(f"가중치: {weights}")
        print(f"행렬 크기: {matrix.shape}")
        print(f"제로 벡터: {result['zero_vector_count']}")
        print("검증 결과: PASS")

    # 6. 동일 유물명 영향 보정
    selection_df, selection_summary = (
        create_selection_weights(artifacts)
    )

    if not selection_summary["passed"]:
        raise RuntimeError("유물명 가중치 검증 실패")

    selection_df.to_csv(
        output_dir / "selection_weights.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 7. 결과 저장
    summary_df = pd.DataFrame(experiment_results)

    summary_df.to_csv(
        RESULT_DIR / f"weighted_embedding_summary_{target}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    overall_passed = (
        all(item["passed"] for item in field_results)
        and all(
            item["passed"]
            for item in experiment_results
        )
        and name_validation["passed"]
        and selection_summary["passed"]
    )

    report = {
        "target_count": target,
        "field_embeddings": field_results,
        "name_embedding_validation": name_validation,
        "weighted_experiments": experiment_results,
        "selection_weight_validation": selection_summary,
        "overall_passed": overall_passed
    }

    with (
        RESULT_DIR
        / f"weighted_embedding_validation_{target}.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("가중치 기반 임베딩 실험 결과")
    print("=" * 65)

    print(summary_df[
        [
            "experiment_id",
            "document_count",
            "dimension",
            "zero_vector_count",
            "passed"
        ]
    ].to_string(index=False))

    print("\n[동일 유물명 영향 보정 검증]")

    for key, value in selection_summary.items():
        print(f"{key}: {value}")

    print(
        "\n최종 검증:",
        "PASS" if overall_passed else "FAIL"
    )

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())