import argparse
import json
import time

from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

MODEL_NAME = "intfloat/multilingual-e5-small"

EXPECTED_DIMENSION = 384

BATCH_SIZE = 16
DEVICE = "cpu"
TEXT_PREFIX = "query: "

TEXT_FIELDS = {
    "E_A": "text_a",
    "E_B": "text_b",
    "E_C": "text_c"
}


# 전처리 유물 데이터 불러오기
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


# 유물 인덱스 생성
def create_artifact_index(artifacts):

    return pd.DataFrame([
        {
            "row_index": index,
            "artifact_id": item["id"],
            "name": item["name"]
        }
        for index, item in enumerate(artifacts)
    ])


# 기존 TF-IDF 벡터 인덱스와 일치하는지 검증
def validate_tfidf_index(index_df, target):

    path = (
        PROCESSED_DIR
        / f"tfidf_{target}"
        / "artifact_index.csv"
    )

    tfidf_index = pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype={"artifact_id": str},
        keep_default_na=False
    )

    same_index = (
        index_df["row_index"].tolist()
        == tfidf_index["row_index"].tolist()
    )

    same_ids = (
        index_df["artifact_id"].tolist()
        == tfidf_index["artifact_id"].tolist()
    )

    if not same_index or not same_ids:

        raise RuntimeError(
            "TF-IDF와 임베딩의 벡터 행 순서가 일치하지 않습니다."
        )

    return True


# 모델 초기화
def load_model(revision=None):

    print(f"\n[MODEL] {MODEL_NAME}")
    print(f"[DEVICE] {DEVICE}")

    model = SentenceTransformer(
        MODEL_NAME,
        device=DEVICE,
        revision=revision
    )

    dimension = model.get_embedding_dimension()

    if dimension != EXPECTED_DIMENSION:

        raise RuntimeError(
            f"임베딩 모델 차원 불일치: {dimension}"
        )

    print(f"[DIMENSION] {dimension}")
    print(f"[MAX SEQUENCE LENGTH] {model.max_seq_length}")

    return model


# 입력 토큰 길이 확인
def analyze_token_lengths(model, texts):

    lengths = []

    for start in range(0, len(texts), BATCH_SIZE):

        batch = texts[start:start + BATCH_SIZE]

        tokenized = model.tokenizer(
            batch,
            add_special_tokens=True,
            truncation=False,
            padding=False
        )

        lengths.extend(
            len(tokens)
            for tokens in tokenized["input_ids"]
        )

    max_length = model.max_seq_length

    truncated_count = sum(
        length > max_length
        for length in lengths
    )

    return {
        "min_token_length": min(lengths),
        "max_token_length": max(lengths),
        "average_token_length": round(
            sum(lengths) / len(lengths), 2
        ),
        "truncated_count": truncated_count
    }


# 의미 기반 임베딩 생성
def create_embeddings(model, texts):

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(
        embeddings,
        dtype=np.float32
    )


# 임베딩 벡터 검증
def validate_embeddings(embeddings, expected_count):

    rows, columns = embeddings.shape

    finite_passed = bool(
        np.isfinite(embeddings).all()
    )

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    zero_vector_count = int(
        np.count_nonzero(norms == 0)
    )

    shape_passed = (
        rows == expected_count
        and columns == EXPECTED_DIMENSION
    )

    normalization_passed = bool(
        np.allclose(
            norms,
            1.0,
            atol=1e-5
        )
    )

    result = {
        "document_count": rows,
        "embedding_dimension": columns,
        "zero_vector_count": zero_vector_count,
        "nan_count": int(
            np.isnan(embeddings).sum()
        ),
        "infinity_count": int(
            np.isinf(embeddings).sum()
        ),
        "average_norm": round(
            float(norms.mean()), 6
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


# 개별 실험 실행
def run_experiment(
    model,
    artifacts,
    experiment_id,
    text_field,
    output_dir
):

    print("\n" + "-" * 65)
    print(f"[{experiment_id}] {text_field}")
    print("-" * 65)

    texts = [
        item[text_field]
        for item in artifacts
    ]

    if not all(texts):
        raise RuntimeError("빈 분석 텍스트 존재")

    # E5 모델 입력 규칙 적용
    prefixed_texts = [
        TEXT_PREFIX + text
        for text in texts
    ]

    token_stats = analyze_token_lengths(
        model,
        prefixed_texts
    )

    start = time.perf_counter()

    embeddings = create_embeddings(
        model,
        prefixed_texts
    )

    elapsed = time.perf_counter() - start

    validation = validate_embeddings(
        embeddings,
        len(artifacts)
    )

    output_file = (
        output_dir / f"{experiment_id}_matrix.npy"
    )

    if not validation["passed"]:
        raise RuntimeError(
            f"{experiment_id}: 임베딩 검증 실패"
        )

    np.save(
        output_file,
        embeddings
    )

    result = {
        "experiment_id": experiment_id,
        "text_field": text_field,
        **validation,
        **token_stats,
        "elapsed_seconds": round(elapsed, 2),
        "matrix_size_bytes": int(
            embeddings.nbytes
        ),
        "matrix_file": output_file.name
    }

    print(f"벡터 행렬 크기: {embeddings.shape}")
    print(f"제로 벡터: {result['zero_vector_count']}")
    print(f"NaN: {result['nan_count']}")
    print(f"Infinity: {result['infinity_count']}")
    print(f"평균 L2 Norm: {result['average_norm']}")

    print(
        f"입력 길이 초과 건수: "
        f"{result['truncated_count']}"
    )

    print(f"소요 시간: {elapsed:.2f}초")

    print("검증 결과: PASS")

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        choices=[1000, 2000, 4000],
        default=1000
    )

    parser.add_argument(
        "--revision",
        type=str,
        default=None
    )

    args = parser.parse_args()

    target = args.target

    artifacts = load_artifacts(target)

    output_dir = (
        PROCESSED_DIR / f"embeddings_{target}"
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
    print("유물살롱 의미 기반 임베딩 벡터화")
    print("=" * 65)

    print(f"전체 분석 대상: {len(artifacts):,}건")
    print("실험 구성: E_A, E_B, E_C")

    # TF-IDF와 동일한 유물 순서 사용
    index_df = create_artifact_index(artifacts)

    index_passed = validate_tfidf_index(
        index_df,
        target
    )

    index_df.to_csv(
        output_dir / "artifact_index.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("TF-IDF 인덱스 일치 검증: PASS")

    # 모델은 한 번만 로딩
    model = load_model(args.revision)

    experiments = []

    for experiment_id, text_field in TEXT_FIELDS.items():

        result = run_experiment(
            model,
            artifacts,
            experiment_id,
            text_field,
            output_dir
        )

        experiments.append(result)

    overall_passed = (
        index_passed
        and all(
            item["passed"]
            for item in experiments
        )
    )

    summary_df = pd.DataFrame(experiments)

    summary_file = (
        RESULT_DIR / f"embedding_summary_{target}.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig"
    )

    report = {
        "target_count": target,
        "eligible_count": len(artifacts),
        "model_name": MODEL_NAME,
        "requested_revision": args.revision,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "embedding_dimension": EXPECTED_DIMENSION,
        "max_sequence_length": model.max_seq_length,
        "text_prefix": TEXT_PREFIX,
        "normalize_embeddings": True,
        "package_versions": {
            "sentence-transformers": version(
                "sentence-transformers"
            ),
            "transformers": version("transformers"),
            "torch": version("torch")
        },
        "tfidf_index_passed": index_passed,
        "experiments": experiments,
        "overall_passed": overall_passed
    }

    validation_file = (
        RESULT_DIR
        / f"embedding_validation_{target}.json"
    )

    with validation_file.open("w", encoding="utf-8") as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("전체 의미 기반 임베딩 실험 결과")
    print("=" * 65)

    print(
        summary_df[
            [
                "experiment_id",
                "document_count",
                "embedding_dimension",
                "zero_vector_count",
                "truncated_count",
                "elapsed_seconds",
                "passed"
            ]
        ].to_string(index=False)
    )

    print(
        "\n최종 임베딩 검증:",
        "PASS" if overall_passed else "FAIL"
    )

    print(f"결과 저장: {summary_file.name}")
    print(f"결과 저장: {validation_file.name}")

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())