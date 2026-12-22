import argparse
import hashlib
import json
import shutil
import time

from importlib.metadata import version
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer

from analyze_pilot_keywords_v2 import (
    load_data,
    read_json,
    read_csv,
    save_csv,
    sha256
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "results/v2/embeddings"

TARGET = 500

MODEL_NAME = "intfloat/multilingual-e5-small"

DIMENSION = 384

PREFIX = "query: "

TEXT_FIELDS = {
    "E_A": "text_a",
    "E_B": "text_b",
    "E_C": "text_c"
}


# 2. JSON 저장

def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )


# 3. 임베딩 입력 텍스트 해시 생성

def input_hash(texts):

    return hashlib.sha256(
        json.dumps(
            texts,
            ensure_ascii=False,
            separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


# 4. TF-IDF 인덱스 일치 검증

def validate_index(
    rows,
    eligible,
    path,
    expected_hash
):

    if sha256(path) != expected_hash:

        raise ValueError(
            "TF-IDF 인덱스 해시 불일치"
        )

    index = read_csv(path)

    eligible_ids = {
        row["id"]
        for row in eligible
    }

    if len(index) != len(rows):

        raise ValueError(
            "TF-IDF 인덱스 행 수 불일치"
        )

    for i, (row, item) in enumerate(
        zip(rows, index)
    ):

        if (
            item["row_index"] != str(i)

            or item["artifact_id"] != row["id"]

            or item["normalized_name"]
            != row["normalized_name"]

            or item["candidate_eligible"]
            != str(row["id"] in eligible_ids)
        ):

            raise ValueError(
                f"TF-IDF 인덱스 불일치: row={i}"
            )


# 5. 메인 실행

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )

    parser.add_argument(
        "--device",
        default="cpu"
    )

    parser.add_argument(
        "--revision",
        default=None
    )

    args = parser.parse_args()

    if args.batch_size <= 0:

        parser.error(
            "--batch-size must be positive"
        )

    # 전처리 데이터 및 후보 정보 불러오기

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    # 이전 TF-IDF 검증 결과 불러오기

    tfidf = read_json(
        BASE_DIR
        / "results/v2/tfidf"
        / "tfidf_validation_500.json"
    )

    # 입력 데이터 무결성 검증

    if (
        len(rows) != TARGET

        or not tfidf["overall_passed"]

        or tfidf["run_id"] != run_id

        or tfidf["source_data_sha256"]
        != source_hash

        or tfidf["candidate_audit_sha256"]
        != audit_hash

        or tfidf["target_count"] != len(rows)

        or tfidf["candidate_count"] != len(eligible)
    ):

        raise ValueError(
            "TF-IDF 검증 결과와 입력 데이터 불일치"
        )

    # 분석용 텍스트 유효성 검증

    for row in rows:

        for field in TEXT_FIELDS.values():

            if (
                not isinstance(row.get(field), str)

                or not row[field].strip()
            ):

                raise ValueError(
                    f"유효하지 않은 텍스트: "
                    f"{row['id']} / {field}"
                )

    # 6. TF-IDF 인덱스 검증

    run_dir = (
        BASE_DIR
        / "data/processed/v2"
        / run_id
    )

    index_path = (
        run_dir
        / "tfidf_500"
        / "artifact_index.csv"
    )

    validate_index(
        rows,

        eligible,

        index_path,

        tfidf["artifact_index_sha256"]
    )

    # 7. 결과 저장 경로 설정

    output_dir = (
        run_dir
        / "embeddings_500"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 기존 TF-IDF 인덱스를 그대로 복사

    saved_index = (
        output_dir
        / "artifact_index.csv"
    )

    shutil.copyfile(
        index_path,
        saved_index
    )

    validate_index(
        rows,

        eligible,

        saved_index,

        tfidf["artifact_index_sha256"]
    )

    print("=" * 65)
    print("유물살롱 V2 의미 기반 임베딩 벡터화")
    print("=" * 65)

    print(
        f"전체 분석 대상: {len(rows)}건 / "
        f"참가 후보: {len(eligible)}건"
    )

    print("TF-IDF 인덱스 검증: PASS")

    # 8. 임베딩 모델 로드

    model = SentenceTransformer(
        MODEL_NAME,

        revision=args.revision,

        device=args.device
    )

    # Prefix 중복 적용 방지

    model.default_prompt_name = None

    max_length = min(
        512,
        int(model.max_seq_length)
    )

    model.max_seq_length = max_length

    # 모델 revision 확인

    config = getattr(
        getattr(
            model[0],
            "auto_model",
            None
        ),
        "config",
        None
    )

    resolved_revision = getattr(
        config,
        "_commit_hash",
        None
    )

    print(f"모델: {MODEL_NAME}")

    print(
        f"모델 revision: {resolved_revision}"
    )

    print(
        f"최대 입력 토큰: {max_length}"
    )

    print(
        f"장치: {model.device}"
    )

    experiments = []

    matrix_hashes = {}

    truncated_rows = []

    eligible_ids = {
        row["id"]
        for row in eligible
    }

    # 9. 입력 텍스트별 임베딩 실험

    for experiment_id, field in TEXT_FIELDS.items():

        texts = [
            PREFIX + row[field]
            for row in rows
        ]

        # 실제 입력 토큰 길이 측정

        tokenized = model.tokenizer(
            texts,

            add_special_tokens=True,

            padding=False,

            truncation=False,

            return_attention_mask=False,

            verbose=False
        )["input_ids"]

        lengths = np.array([
            len(ids)
            for ids in tokenized
        ])

        truncated = (
            lengths > max_length
        )

        # 입력 길이 초과 유물 기록

        for i in np.flatnonzero(truncated):

            row = rows[i]

            truncated_rows.append({
                "experiment_id": experiment_id,

                "row_index": int(i),

                "artifact_id": row["id"],

                "token_length": int(lengths[i]),

                "max_length": max_length,

                "candidate_eligible": (
                    row["id"] in eligible_ids
                )
            })

        print(
            f"\n[{experiment_id}] {field}"
        )

        started = time.perf_counter()

        # 10. 의미 기반 임베딩 생성

        matrix = model.encode(
            texts,

            batch_size=args.batch_size,

            show_progress_bar=True,

            normalize_embeddings=True,

            convert_to_numpy=True

        ).astype(np.float32)

        elapsed = round(
            time.perf_counter() - started,
            2
        )

        # 11. 벡터 품질 검증

        shape_passed = (
            matrix.shape == (
                TARGET,
                DIMENSION
            )
        )

        if not shape_passed:

            raise ValueError(
                f"{experiment_id}: "
                f"행렬 크기 오류 {matrix.shape}"
            )

        finite_passed = bool(
            np.isfinite(matrix).all()
        )

        norms = np.linalg.norm(
            matrix,
            axis=1
        )

        zero_count = int(
            np.count_nonzero(norms == 0)
        )

        normalization_passed = bool(
            np.allclose(
                norms,

                1.0,

                atol=1e-5,

                rtol=0
            )
        )

        passed = (
            shape_passed

            and finite_passed

            and zero_count == 0

            and normalization_passed
        )

        if not passed:

            raise ValueError(
                f"{experiment_id}: "
                "임베딩 품질 검증 실패"
            )

        # 12. 임베딩 행렬 저장

        matrix_path = (
            output_dir
            / f"{experiment_id}_matrix.npy"
        )

        np.save(
            matrix_path,

            matrix,

            allow_pickle=False
        )

        # 저장된 행렬 재검증

        saved = np.load(
            matrix_path,

            allow_pickle=False
        )

        if (
            saved.dtype != np.float32

            or not np.array_equal(
                saved,
                matrix
            )
        ):

            raise ValueError(
                f"{experiment_id}: 행렬 저장 검증 실패"
            )

        # 13. 실험 결과 요약

        report = {
            "experiment_id": experiment_id,

            "text_field": field,

            "document_count": matrix.shape[0],

            "embedding_dimension": matrix.shape[1],

            "min_token_length": int(lengths.min()),

            "max_token_length": int(lengths.max()),

            "average_token_length": round(
                float(lengths.mean()),
                2
            ),

            "truncated_count": int(
                truncated.sum()
            ),

            "zero_vector_count": zero_count,

            "nan_count": int(
                np.isnan(matrix).sum()
            ),

            "infinity_count": int(
                np.isinf(matrix).sum()
            ),

            "average_norm": round(
                float(norms.mean()),
                8
            ),

            "shape_passed": shape_passed,

            "finite_passed": finite_passed,

            "normalization_passed": (
                normalization_passed
            ),

            "elapsed_seconds": elapsed,

            "passed": passed,

            "matrix_file": matrix_path.name,

            "input_text_sha256": input_hash(
                texts
            )
        }

        experiments.append(report)

        matrix_hashes[experiment_id] = sha256(
            matrix_path
        )

        # 콘솔 출력

        print(
            f"행렬 크기: {matrix.shape}"
        )

        print(
            f"제로 벡터: {zero_count}"
        )

        print(
            f"NaN: {report['nan_count']} / "
            f"Infinity: {report['infinity_count']}"
        )

        print(
            f"평균 L2 Norm: "
            f"{report['average_norm']}"
        )

        print(
            f"최대 토큰 길이: "
            f"{report['max_token_length']}"
        )

        print(
            f"입력 길이 초과: "
            f"{report['truncated_count']}"
        )

        print(
            f"소요 시간: {elapsed}초"
        )

        print("검증: PASS")

    # 14. 전체 임베딩 검증

    overall_passed = (
        len(experiments) == len(TEXT_FIELDS)

        and all(
            report["passed"]
            for report in experiments
        )
    )

    # 실험별 요약 저장

    save_csv(
        RESULT_DIR
        / "embedding_summary_500.csv",

        experiments,

        list(experiments[0])
    )

    # 최대 입력 길이 초과 목록 저장

    save_csv(
        RESULT_DIR
        / "embedding_truncation_500.csv",

        truncated_rows,

        [
            "experiment_id",
            "row_index",
            "artifact_id",
            "token_length",
            "max_length",
            "candidate_eligible"
        ]
    )

    # 전체 검증 결과 저장

    write_json(
        RESULT_DIR
        / "embedding_validation_500.json",

        {
            "run_id": run_id,

            "source_data_sha256": source_hash,

            "candidate_audit_sha256": audit_hash,

            "artifact_index_sha256": sha256(
                saved_index
            ),

            "target_count": TARGET,

            "candidate_count": len(eligible),

            "model_name": MODEL_NAME,

            "requested_revision": args.revision,

            "resolved_revision": resolved_revision,

            "device": str(model.device),

            "batch_size": args.batch_size,

            "embedding_dimension": DIMENSION,

            "max_sequence_length": max_length,

            "text_prefix": PREFIX,

            "normalize_embeddings": True,

            "package_versions": {
                package: version(package)

                for package in (
                    "numpy",
                    "sentence-transformers",
                    "transformers",
                    "torch"
                )
            },

            "tfidf_index_passed": True,

            "experiments": experiments,

            "matrix_hashes": matrix_hashes,

            "overall_passed": overall_passed
        }
    )

    print("\n" + "=" * 65)

    print(
        "전체 임베딩 실험:",
        len(experiments)
    )

    print(
        "입력 길이 초과:",

        sum(
            report["truncated_count"]
            for report in experiments
        )
    )

    print(
        "최종 의미 임베딩 검증:",

        "PASS"
        if overall_passed
        else "FAIL"
    )

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":

    raise SystemExit(main())