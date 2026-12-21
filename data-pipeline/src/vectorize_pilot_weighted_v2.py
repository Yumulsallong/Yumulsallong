import argparse
import shutil
import time

from importlib.metadata import version
from pathlib import Path

import numpy as np

from sentence_transformers import SentenceTransformer

from analyze_pilot_keywords_v2 import (
    load_data,
    read_json,
    save_csv,
    sha256
)

from vectorize_pilot_embeddings_v2 import (
    validate_index,
    input_hash,
    write_json
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

RESULT_DIR = BASE_DIR / "results/v2/weighted"

TARGET = 500

DIMENSION = 384

FIELDS = (
    "name",
    "era",
    "material",
    "purpose",
    "description"
)

CONTEXT_FIELDS = (
    "era",
    "material",
    "purpose"
)

WEIGHTS = {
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


# 2. 필드별 임베딩 입력 생성

def make_field_texts(rows):

    texts = {
        field: []
        for field in FIELDS
    }

    for row in rows:

        known = row["context_fields"]

        if (
            not isinstance(known, list)

            or len(set(known)) != len(known)

            or not set(known).issubset(CONTEXT_FIELDS)
        ):

            raise ValueError(
                f"분류 정보 오류: {row['id']}"
            )

        texts["name"].append(
            row["text_a"]
        )

        texts["description"].append(
            row["description_for_analysis"]
        )

        for field in CONTEXT_FIELDS:

            texts[field].append(
                row[field]
                if field in known
                else ""
            )

    # 필드 자료형 확인

    for field in FIELDS:

        if any(
            not isinstance(value, str)
            for value in texts[field]
        ):

            raise ValueError(
                f"필드 자료형 오류: {field}"
            )

    # 유효하다고 지정된 분류값의 누락 검증

    for field in CONTEXT_FIELDS:

        if any(
            field in row["context_fields"]

            and not row[field].strip()

            for row in rows
        ):

            raise ValueError(
                f"유효 분류 정보 누락: {field}"
            )

    if any(
        not name.strip()
        for name in texts["name"]
    ):

        raise ValueError(
            "유효한 유물명이 없는 데이터"
        )

    return texts


# 3. 필드별 독립 임베딩 생성

def encode_field(
    model,
    values,
    prefix,
    batch_size
):

    # 같은 값은 한 번만 임베딩

    unique = list(
        dict.fromkeys(
            value

            for value in values

            if value.strip()
        )
    )

    valid_mask = np.array([
        bool(value.strip())
        for value in values
    ])

    # 결측값은 제로 블록으로 유지

    matrix = np.zeros(
        (len(values), DIMENSION),

        dtype=np.float32
    )

    started = time.perf_counter()

    if unique:

        inputs = [
            prefix + value
            for value in unique
        ]

        token_ids = model.tokenizer(
            inputs,

            add_special_tokens=True,

            padding=False,

            truncation=False,

            return_attention_mask=False,

            verbose=False
        )["input_ids"]

        if any(
            len(ids) > model.max_seq_length
            for ids in token_ids
        ):

            raise ValueError(
                "필드별 입력 최대 토큰 길이 초과"
            )

        encoded = model.encode(
            inputs,

            batch_size=batch_size,

            normalize_embeddings=True,

            convert_to_numpy=True,

            show_progress_bar=True

        ).astype(np.float32)

        if encoded.shape != (
            len(unique),
            DIMENSION
        ):

            raise ValueError(
                "필드 임베딩 차원 불일치"
            )

        # 고유 값과 벡터 인덱스 연결

        mapping = {
            value: i
            for i, value in enumerate(unique)
        }

        # 원본 유물 순서대로 복원

        for i, value in enumerate(values):

            if valid_mask[i]:

                matrix[i] = encoded[
                    mapping[value]
                ]

    # 필드별 정규화 검증

    norms = np.linalg.norm(
        matrix,
        axis=1
    )

    passed = (
        bool(
            np.isfinite(matrix).all()
        )

        and bool(
            np.allclose(
                norms[valid_mask],

                1.0,

                atol=1e-5,

                rtol=0
            )
        )

        and bool(
            np.all(matrix[~valid_mask] == 0)
        )
    )

    if not passed:

        raise ValueError(
            "필드별 임베딩 검증 실패"
        )

    return matrix, valid_mask, {
        "valid_count": int(valid_mask.sum()),

        "missing_count": int(
            (~valid_mask).sum()
        ),

        "unique_value_count": len(unique),

        "embedding_dimension": DIMENSION,

        "elapsed_seconds": round(
            time.perf_counter() - started,
            2
        ),

        "passed": passed
    }


# 4. 벡터 행렬 저장 및 재검증

def save_matrix(path, matrix):

    np.save(
        path,

        matrix,

        allow_pickle=False
    )

    saved = np.load(
        path,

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
            f"행렬 저장 결과 불일치: {path.name}"
        )

    return sha256(path)


# 5. 필드별 가중치 적용 및 결합

def combine_fields(
    matrices,
    masks,
    weights
):

    # 가중치 구성 검증

    if (
        set(weights) != set(FIELDS)

        or not np.isclose(
            sum(weights.values()),
            1.0
        )
    ):

        raise ValueError(
            "필드 가중치 합 또는 구성 오류"
        )

    if any(
        weight <= 0
        for weight in weights.values()
    ):

        raise ValueError(
            "필드 가중치는 양수여야 합니다."
        )

    # 유물별 가용 필드 가중치 합

    mass = sum(
        weights[field] * masks[field]

        for field in FIELDS
    )

    if not np.all(mass > 0):

        raise ValueError(
            "유효한 필드가 없는 유물"
        )

    # sqrt(weight)를 곱한 후 연결

    combined = np.concatenate(
        [
            matrices[field]
            * np.float32(
                np.sqrt(weights[field])
            )

            for field in FIELDS
        ],

        axis=1
    )

    norms = np.linalg.norm(
        combined,
        axis=1
    )

    # 실제 벡터 노름과 가용 가중치 합 검증

    if not np.allclose(
        norms ** 2,

        mass,

        atol=1e-5,

        rtol=0
    ):

        raise ValueError(
            "가용 필드 가중치 검증 실패"
        )

    # 결합 벡터 L2 정규화

    combined = (
        combined / norms[:, None]
    ).astype(np.float32)

    normalized = bool(
        np.allclose(
            np.linalg.norm(
                combined,
                axis=1
            ),

            1.0,

            atol=1e-5,

            rtol=0
        )
    )

    if (
        combined.shape != (
            len(mass),
            DIMENSION * len(FIELDS)
        )

        or not np.isfinite(combined).all()

        or not normalized
    ):

        raise ValueError(
            "가중치 임베딩 품질 검증 실패"
        )

    return combined, mass


# 6. 메인 실행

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

    args = parser.parse_args()

    if args.batch_size <= 0:

        parser.error(
            "--batch-size must be positive"
        )

    # 기존 분석 데이터 불러오기

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    embedding = read_json(
        BASE_DIR
        / "results/v2/embeddings"
        / "embedding_validation_500.json"
    )

    preprocessing = read_json(
        BASE_DIR
        / "results/v2/preprocessing"
        / "preprocessing_summary_500.json"
    )

    # 이전 단계 결과 일치 검증

    if (
        len(rows) != TARGET

        or not embedding["overall_passed"]

        or not embedding["tfidf_index_passed"]

        or embedding["run_id"] != run_id

        or embedding["source_data_sha256"]
        != source_hash

        or embedding["candidate_audit_sha256"]
        != audit_hash

        or embedding["target_count"] != len(rows)

        or embedding["candidate_count"]
        != len(eligible)

        or embedding["embedding_dimension"]
        != DIMENSION

        or embedding["text_prefix"] != "query: "

        or not embedding["normalize_embeddings"]

        or preprocessing["output_sha256"]
        != source_hash
    ):

        raise ValueError(
            "기존 임베딩 및 전처리 결과 불일치"
        )

    run_dir = (
        BASE_DIR
        / "data/processed/v2"
        / run_id
    )

    embedding_dir = (
        run_dir
        / "embeddings_500"
    )

    index_path = (
        embedding_dir
        / "artifact_index.csv"
    )

    validate_index(
        rows,

        eligible,

        index_path,

        embedding["artifact_index_sha256"]
    )

    # 7. 기존 E_A 임베딩 불러오기

    ea_path = (
        embedding_dir
        / "E_A_matrix.npy"
    )

    if sha256(ea_path) != embedding["matrix_hashes"]["E_A"]:

        raise ValueError(
            "기존 E_A 파일 해시 불일치"
        )

    old_name_matrix = np.load(
        ea_path,
        allow_pickle=False
    )

    if (
        old_name_matrix.shape != (
            TARGET,
            DIMENSION
        )

        or not np.isfinite(old_name_matrix).all()

        or not np.allclose(
            np.linalg.norm(
                old_name_matrix,
                axis=1
            ),

            1.0,

            atol=1e-5,

            rtol=0
        )
    ):

        raise ValueError(
            "기존 E_A 행렬 품질 오류"
        )

    # 필드별 입력 데이터 생성

    field_texts = make_field_texts(rows)

    prior_ea = next(
        item

        for item in embedding["experiments"]

        if item["experiment_id"] == "E_A"
    )

    # E_A 입력 텍스트 일치 여부 검증

    if input_hash([
        embedding["text_prefix"] + text

        for text in field_texts["name"]

    ]) != prior_ea["input_text_sha256"]:

        raise ValueError(
            "기존 E_A 입력 텍스트 불일치"
        )

    # 전처리 유효 필드 건수 검증

    for field in CONTEXT_FIELDS:

        actual = sum(
            bool(value.strip())

            for value in field_texts[field]
        )

        if actual != preprocessing["context_coverage"][field]:

            raise ValueError(
                f"유효 분류 정보 건수 불일치: {field}"
            )

    desc_count = sum(
        bool(value.strip())

        for value in field_texts["description"]
    )

    if desc_count != (
        preprocessing["field_quality"]
        ["description_for_analysis"]
        ["valid_count"]
    ):

        raise ValueError(
            "상세 설명 유효 건수 불일치"
        )

    # 8. 결과 저장 경로 설정

    output_dir = (
        run_dir
        / "weighted_500"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copyfile(
        index_path,

        output_dir / "artifact_index.csv"
    )

    validate_index(
        rows,

        eligible,

        output_dir / "artifact_index.csv",

        embedding["artifact_index_sha256"]
    )

    # 9. 기존과 동일한 임베딩 모델 사용

    revision = (
        embedding.get("resolved_revision")

        or embedding.get("requested_revision")
    )

    model = SentenceTransformer(
        embedding["model_name"],

        revision=revision,

        device=args.device
    )

    model.default_prompt_name = None

    model.max_seq_length = min(
        512,

        int(model.max_seq_length)
    )

    if model.max_seq_length != embedding["max_sequence_length"]:

        raise ValueError(
            "기존 모델 최대 입력 길이 불일치"
        )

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

    if (
        embedding.get("resolved_revision")

        and resolved_revision

        and embedding["resolved_revision"]
        != resolved_revision
    ):

        raise ValueError(
            "기존 모델 revision 불일치"
        )

    matrices = {}

    masks = {}

    fields_summary = []

    hashes = {}

    name_validation = {}

    print("=" * 65)
    print("유물살롱 V2 필드별 가중치 기반 임베딩")
    print("=" * 65)

    print(
        f"분석 대상: {TARGET}건 / "
        f"참가 후보: {len(eligible)}건"
    )

    print(
        "기존 임베딩 인덱스 검증: PASS"
    )

    # 10. 필드별 임베딩 생성

    for field in FIELDS:

        print(
            f"\n[{field.upper()}]"
        )

        matrix, mask, report = encode_field(
            model,

            field_texts[field],

            embedding["text_prefix"],

            args.batch_size
        )

        # 기존 E_A와 새 유물명 벡터 비교

        if field == "name":

            similarities = np.sum(
                matrix * old_name_matrix,

                axis=1
            )

            similarities = np.clip(
                similarities,

                -1.0,

                1.0
            )

            name_validation = {
                "minimum_similarity": float(
                    similarities.min()
                ),

                "average_similarity": float(
                    similarities.mean()
                ),

                "passed": bool(
                    np.all(
                        similarities >= 0.9999
                    )
                )
            }

            if not name_validation["passed"]:

                raise ValueError(
                    "현재 모델과 기존 E_A 벡터 불일치"
                )

            print(
                "E_A 일치 검증:",

                name_validation
            )

            # 검증된 기존 E_A 행렬 재사용

            matrix = old_name_matrix.astype(
                np.float32,

                copy=False
            )

        matrices[field] = matrix

        masks[field] = mask

        fields_summary.append({
            "field": field,

            **report
        })

        hashes[field] = save_matrix(
            output_dir / f"{field}_matrix.npy",

            matrix
        )

        print(
            f"유효: {report['valid_count']} / "
            f"결측: {report['missing_count']}"
        )

        print(
            f"고유 값: {report['unique_value_count']}"
        )

        print("검증: PASS")

    # 11. 가중치 조합 실험

    reports = []

    for experiment_id, weights in WEIGHTS.items():

        combined, mass = combine_fields(
            matrices,

            masks,

            weights
        )

        path = (
            output_dir
            / f"{experiment_id}_matrix.npy"
        )

        hashes[experiment_id] = save_matrix(
            path,

            combined
        )

        report = {
            "experiment_id": experiment_id,

            "weights": weights,

            "document_count": combined.shape[0],

            "dimension": combined.shape[1],

            "zero_vector_count": int(
                np.count_nonzero(
                    np.linalg.norm(
                        combined,
                        axis=1
                    ) == 0
                )
            ),

            "min_available_weight": round(
                float(mass.min()),
                6
            ),

            "average_available_weight": round(
                float(mass.mean()),
                6
            ),

            "all_fields_available_count": int(
                np.isclose(
                    mass,
                    1.0
                ).sum()
            ),

            "matrix_file": path.name,

            "passed": True
        }

        reports.append(report)

        print(
            f"\n[{experiment_id}] {weights}"
        )

        print(
            f"행렬 크기: {combined.shape}"
        )

        print(
            f"평균 가용 가중치: "
            f"{report['average_available_weight']}"
        )

        print("검증: PASS")

    # 12. 전체 검증

    overall_passed = (
        len(fields_summary) == len(FIELDS)

        and len(reports) == len(WEIGHTS)

        and name_validation["passed"]

        and all(
            item["passed"]

            for item in fields_summary + reports
        )
    )

    # 필드별 임베딩 결과 저장

    save_csv(
        RESULT_DIR
        / "field_embedding_summary_500.csv",

        fields_summary,

        list(fields_summary[0])
    )

    # 가중치 실험 결과 저장

    save_csv(
        RESULT_DIR
        / "weighted_embedding_summary_500.csv",

        reports,

        list(reports[0])
    )

    # 전체 검증 결과 저장

    write_json(
        RESULT_DIR
        / "weighted_embedding_validation_500.json",

        {
            "run_id": run_id,

            "source_data_sha256": source_hash,

            "candidate_audit_sha256": audit_hash,

            "artifact_index_sha256": (
                embedding["artifact_index_sha256"]
            ),

            "source_E_A_sha256": (
                embedding["matrix_hashes"]["E_A"]
            ),

            "target_count": TARGET,

            "candidate_count": len(eligible),

            "model_name": embedding["model_name"],

            "requested_revision": revision,

            "resolved_revision": resolved_revision,

            "device": str(model.device),

            "batch_size": args.batch_size,

            "max_sequence_length": (
                model.max_seq_length
            ),

            "text_prefix": embedding["text_prefix"],

            "package_versions": {
                package: version(package)

                for package in (
                    "numpy",
                    "sentence-transformers",
                    "transformers",
                    "torch"
                )
            },

            "field_order": list(FIELDS),

            "combination": (
                "sqrt-weight concatenation "
                "with row-wise L2 normalization"
            ),

            "missing_policy": (
                "zero block; normalize over "
                "available field weights"
            ),

            "field_embeddings": fields_summary,

            "name_embedding_validation": (
                name_validation
            ),

            "weighted_experiments": reports,

            "matrix_hashes": hashes,

            "overall_passed": overall_passed
        }
    )

    print("\n" + "=" * 65)

    print(
        "전체 가중치 실험:",

        len(reports)
    )

    print(
        "최종 검증:",

        "PASS" if overall_passed else "FAIL"
    )

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":

    raise SystemExit(main())