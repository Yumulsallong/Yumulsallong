import argparse
import json

from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from text_features import extract_char_ngrams


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

TEXT_FIELDS = {
    "A": "text_a",
    "B": "text_b",
    "C": "text_c"
}

NGRAM_RANGES = [
    (1, 3),
    (1, 4),
    (2, 4)
]


# 전처리 데이터 불러오기
def load_artifacts(target):

    path = PROCESSED_DIR / f"artifacts_{target}_processed.jsonl"

    with path.open("r", encoding="utf-8") as file:

        artifacts = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    ids = [item["id"] for item in artifacts]

    if len(artifacts) != target:
        raise RuntimeError("전처리 데이터 건수 불일치")

    if not all(ids) or len(set(ids)) != target:
        raise RuntimeError("유물 ID 검증 실패")

    eligible = [
        item for item in artifacts
        if item["analysis_eligible"]
    ]

    if not eligible:
        raise RuntimeError("분석 가능한 유물이 없습니다.")

    return eligible


# TF-IDF 벡터화
def create_tfidf_matrix(texts, ngram_range):

    min_n, max_n = ngram_range

    analyzer = partial(
        extract_char_ngrams,
        min_n=min_n,
        max_n=max_n
    )

    vectorizer = TfidfVectorizer(
        analyzer=analyzer,
        lowercase=False,
        min_df=1,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32
    )

    matrix = vectorizer.fit_transform(texts)

    return vectorizer, matrix


# 벡터 품질 검증
def validate_matrix(matrix, expected_count):

    rows, columns = matrix.shape

    nonzero_counts = np.asarray(
        matrix.getnnz(axis=1)
    ).ravel()

    zero_vector_count = int(
        np.sum(nonzero_counts == 0)
    )

    row_norms = np.sqrt(
        np.asarray(
            matrix.multiply(matrix).sum(axis=1)
        ).ravel()
    )

    nonzero_norms = row_norms[nonzero_counts > 0]

    finite_passed = bool(
        np.isfinite(matrix.data).all()
    )

    normalization_passed = bool(
        np.allclose(nonzero_norms, 1.0, atol=1e-5)
    )

    shape_passed = (
        rows == expected_count
        and columns > 0
    )

    density = (
        matrix.nnz / (rows * columns) * 100
        if rows and columns else 0
    )

    result = {
        "document_count": rows,
        "feature_count": columns,
        "nonzero_count": int(matrix.nnz),
        "density_percent": round(density, 6),
        "zero_vector_count": zero_vector_count,
        "average_features_per_document": round(
            float(nonzero_counts.mean()), 2
        ),
        "shape_passed": bool(shape_passed),
        "finite_passed": finite_passed,
        "normalization_passed": normalization_passed
    }

    result["passed"] = (
        shape_passed
        and finite_passed
        and normalization_passed
        and zero_vector_count == 0
    )

    return result


# 유물 ID와 벡터 행 번호 매핑 저장
def save_artifact_index(artifacts, output_dir):

    records = [
        {
            "row_index": index,
            "artifact_id": item["id"],
            "name": item["name"]
        }
        for index, item in enumerate(artifacts)
    ]

    pd.DataFrame(records).to_csv(
        output_dir / "artifact_index.csv",
        index=False,
        encoding="utf-8-sig"
    )


# 단일 벡터화 실험 실행
def run_experiment(
    artifacts,
    experiment_type,
    text_field,
    ngram_range,
    output_dir
):

    min_n, max_n = ngram_range

    experiment_id = (
        f"{experiment_type}{min_n}{max_n}"
    )

    texts = [
        item[text_field]
        for item in artifacts
    ]

    if not all(texts):
        raise RuntimeError(
            f"{experiment_id}: 빈 텍스트 존재"
        )

    vectorizer, matrix = create_tfidf_matrix(
        texts,
        ngram_range
    )

    validation = validate_matrix(
        matrix,
        len(artifacts)
    )

    matrix_file = (
        output_dir / f"{experiment_id}_matrix.npz"
    )

    model_file = (
        output_dir / f"{experiment_id}_vectorizer.joblib"
    )

    # 희소 행렬 저장
    save_npz(matrix_file, matrix)

    # TF-IDF 어휘 및 가중치 정보 저장
    joblib.dump(vectorizer, model_file)

    # 제로 벡터 유물 확인
    zero_indices = np.flatnonzero(
        matrix.getnnz(axis=1) == 0
    )

    zero_vector_ids = [
        artifacts[index]["id"]
        for index in zero_indices
    ]

    result = {
        "experiment_id": experiment_id,
        "text_field": text_field,
        "ngram_range": f"{min_n}-{max_n}",
        **validation,
        "zero_vector_ids": zero_vector_ids,
        "matrix_file": matrix_file.name,
        "model_file": model_file.name
    }

    print(f"\n[{experiment_id}]")
    print(f"입력 텍스트: {text_field}")
    print(f"N-gram 범위: {min_n}~{max_n}")
    print(f"행렬 크기: {matrix.shape}")
    print(f"제로 벡터: {validation['zero_vector_count']}")
    print(f"행렬 밀도: {validation['density_percent']}%")

    print(
        "검증 결과:",
        "PASS" if validation["passed"] else "FAIL"
    )

    return result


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

    output_dir = PROCESSED_DIR / f"tfidf_{target}"

    output_dir.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("유물살롱 문자 N-gram 기반 TF-IDF 벡터화")
    print("=" * 65)

    print(f"분석 대상: {len(artifacts):,}건")
    print("실험 구성: 9개")

    save_artifact_index(artifacts, output_dir)

    experiments = []

    for experiment_type, text_field in TEXT_FIELDS.items():

        for ngram_range in NGRAM_RANGES:

            result = run_experiment(
                artifacts,
                experiment_type,
                text_field,
                ngram_range,
                output_dir
            )

            experiments.append(result)

    # 1-gram을 포함하는 실험은 필수 검증 대상
    required_experiments = [
        item for item in experiments
        if item["ngram_range"].startswith("1-")
    ]

    overall_passed = all(
        item["passed"]
        for item in required_experiments
    )

    columns = [
        "experiment_id",
        "text_field",
        "ngram_range",
        "document_count",
        "feature_count",
        "nonzero_count",
        "density_percent",
        "zero_vector_count",
        "average_features_per_document",
        "passed"
    ]

    summary_df = pd.DataFrame(experiments)[columns]

    summary_file = (
        RESULT_DIR / f"tfidf_summary_{target}.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig"
    )

    report = {
        "target_count": target,
        "eligible_count": len(artifacts),
        "experiment_count": len(experiments),
        "required_experiment_count": len(required_experiments),
        "experiments": experiments,
        "overall_passed": overall_passed
    }

    validation_file = (
        RESULT_DIR / f"tfidf_validation_{target}.json"
    )

    with validation_file.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("전체 TF-IDF 실험 결과")
    print("=" * 65)

    print(
        summary_df[
            [
                "experiment_id",
                "document_count",
                "feature_count",
                "zero_vector_count",
                "density_percent",
                "passed"
            ]
        ].to_string(index=False)
    )

    print("\n필수 검증 대상: 1-gram 포함 실험 6개")

    print(
        "최종 TF-IDF 검증:",
        "PASS" if overall_passed else "FAIL"
    )

    print(f"결과 저장: {summary_file.name}")
    print(f"결과 저장: {validation_file.name}")

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())