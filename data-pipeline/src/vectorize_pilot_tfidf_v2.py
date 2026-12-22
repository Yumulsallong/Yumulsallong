import json

from functools import partial
from pathlib import Path

import numpy as np
import scipy
import sklearn

from scipy import sparse

from sklearn.feature_extraction.text import TfidfVectorizer

from analyze_pilot_keywords_v2 import (
    load_data,
    read_json,
    save_csv,
    sha256,
    tokenize
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

TARGET = 500

RESULT_DIR = BASE_DIR / "results/v2/tfidf"

TEXT_FIELDS = {
    "A": "text_a",
    "B": "text_b",
    "C": "text_c"
}

RANGES = (
    (1, 3),
    (1, 4),
    (2, 4)
)


# 2. 문자 N-gram 생성

def char_ngrams(text, limits):

    lower, upper = limits

    return [
        token[i:i+n]

        for token in tokenize(text)

        for n in range(lower, upper + 1)

        for i in range(
            len(token) - n + 1
        )
    ]


# 3. JSON 저장

def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )


# 4. 메인 실행

def main():

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    # 이전 키워드 분석 결과 확인

    keywords = read_json(
        BASE_DIR
        / "results/v2/keywords"
        / "keyword_analysis_summary_500.json"
    )

    if (
        not keywords["overall_passed"]

        or keywords["run_id"] != run_id

        or keywords["source_data_sha256"] != source_hash

        or keywords["candidate_audit_sha256"] != audit_hash

        or keywords["scopes"]["ALL"]["document_count"]
        != TARGET

        or keywords["scopes"]["ELIGIBLE"]["document_count"]
        != len(eligible)
    ):

        raise ValueError(
            "키워드 분석 결과와 입력 데이터 불일치"
        )

    # 분석용 텍스트 검증

    for row in rows:

        if row["text_a"] != row["normalized_name"]:

            raise ValueError(
                "text_a와 정규화 유물명 불일치"
            )

        for field in TEXT_FIELDS.values():

            if (
                not isinstance(row.get(field), str)
                or not row[field].strip()
            ):

                raise ValueError(
                    f"유효하지 않은 분석용 텍스트: {field}"
                )

    # 5. 결과 저장 경로 설정

    output_dir = (
        BASE_DIR
        / "data/processed/v2"
        / run_id
        / "tfidf_500"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # 참가 후보 식별

    eligible_ids = {
        row["id"]
        for row in eligible
    }

    candidate_mask = np.array(
        [
            row["id"] in eligible_ids
            for row in rows
        ],
        dtype=bool
    )

    # 6. 유물 인덱스 생성

    index_rows = [
        {
            "row_index": i,

            "artifact_id": row["id"],

            "name": row["name"],

            "normalized_name": row["normalized_name"],

            "era": row["era"],

            "material": row["material"],

            "purpose": row["purpose"],

            "candidate_eligible": row["id"] in eligible_ids
        }

        for i, row in enumerate(rows)
    ]

    index_path = (
        output_dir
        / "artifact_index.csv"
    )

    save_csv(
        index_path,
        index_rows,
        list(index_rows[0])
    )

    summaries = []

    artifacts = {}

    zero_rows = []

    print("=" * 65)
    print("유물살롱 V2 문자 N-gram 기반 TF-IDF 벡터화")
    print("=" * 65)

    print(
        f"전체 분석 대상: {len(rows)}건 / "
        f"참가 후보: {len(eligible)}건"
    )

    # 7. 텍스트 및 N-gram 범위별 실험

    for prefix, field in TEXT_FIELDS.items():

        texts = [
            row[field]
            for row in rows
        ]

        for n_min, n_max in RANGES:

            experiment_id = (
                f"{prefix}{n_min}{n_max}"
            )

            analyzer = partial(
                char_ngrams,
                limits=(n_min, n_max)
            )

            # TF-IDF 벡터화 모델 설정

            vectorizer = TfidfVectorizer(
                analyzer=analyzer,

                lowercase=False,

                min_df=1,

                max_df=1.0,

                use_idf=True,

                smooth_idf=True,

                sublinear_tf=True,

                norm="l2",

                dtype=np.float32
            )

            # TF-IDF 행렬 생성

            matrix = vectorizer.fit_transform(
                texts
            ).tocsr()

            names = vectorizer.get_feature_names_out()

            # 8. 제로 벡터 확인

            nnz_by_row = matrix.getnnz(
                axis=1
            )

            zero_mask = nnz_by_row == 0

            expected_zero = np.array(
                [
                    not analyzer(text)
                    for text in texts
                ],
                dtype=bool
            )

            # L2 정규화 검증

            norms = np.sqrt(
                np.asarray(
                    matrix.multiply(matrix).sum(
                        axis=1
                    )
                ).ravel()
            )

            # 9. 데이터 무결성 검증

            shape_passed = (
                matrix.shape == (
                    len(rows),
                    len(names)
                )

                and len(names) == len(set(names))

                and len(names) == len(vectorizer.idf_)

                and len(names) > 0
            )

            finite_passed = (
                bool(
                    np.isfinite(matrix.data).all()
                )

                and bool(
                    np.isfinite(vectorizer.idf_).all()
                )
            )

            normalization_passed = bool(
                np.allclose(
                    norms[~zero_mask],

                    1.0,

                    atol=1e-5,

                    rtol=0
                )
            )

            zero_match_passed = bool(
                np.array_equal(
                    zero_mask,
                    expected_zero
                )
            )

            # 이전 N-gram 분석 결과와 교차 검증

            keyword_check_passed = True

            if (
                field == "text_a"
                and (n_min, n_max) == (2, 4)
            ):

                expected = (
                    TARGET
                    - keywords["scopes"]["ALL"]
                    ["ngram_stats"]["2"]
                    ["documents_with_features"]
                )

                keyword_check_passed = (
                    int(zero_mask.sum()) == expected
                )

            # 구조 검증 결과

            structural_passed = bool(
                shape_passed

                and finite_passed

                and bool(
                    (matrix.data > 0).all()
                )

                and normalization_passed

                and zero_match_passed

                and keyword_check_passed
            )

            if not structural_passed:

                raise ValueError(
                    f"{experiment_id}: "
                    "벡터 무결성 검증 실패"
                )

            zero_count = int(
                zero_mask.sum()
            )

            # 후속 모델 비교 가능 여부

            comparison_eligible = (
                zero_count == 0
            )

            # 10. 행렬 및 특징 정보 저장

            matrix_path = (
                output_dir
                / f"{experiment_id}_matrix.npz"
            )

            feature_path = (
                output_dir
                / f"{experiment_id}_features.json"
            )

            sparse.save_npz(
                matrix_path,
                matrix,
                compressed=True
            )

            write_json(
                feature_path,
                {
                    "terms": names.tolist(),

                    "idf": vectorizer.idf_.tolist()
                }
            )

            # 저장 데이터 재검증

            saved = sparse.load_npz(
                matrix_path
            ).tocsr()

            saved_features = read_json(
                feature_path
            )

            if (
                saved.shape != matrix.shape

                or saved.dtype != matrix.dtype

                or (saved != matrix).nnz != 0

                or saved_features["terms"]
                != names.tolist()

                or saved_features["idf"]
                != vectorizer.idf_.tolist()
            ):

                raise ValueError(
                    f"{experiment_id}: 저장 결과 불일치"
                )

            # 11. 제로 벡터 발생 유물 기록

            for i in np.flatnonzero(zero_mask):

                zero_rows.append({
                    "experiment_id": experiment_id,

                    "row_index": int(i),

                    "artifact_id": rows[i]["id"],

                    "name": rows[i]["name"],

                    "text": texts[i],

                    "candidate_eligible": bool(
                        candidate_mask[i]
                    )
                })

            # 12. 실험별 결과 요약

            summary = {
                "experiment_id": experiment_id,

                "text_field": field,

                "ngram_min": n_min,

                "ngram_max": n_max,

                "document_count": matrix.shape[0],

                "feature_count": matrix.shape[1],

                "nnz": int(matrix.nnz),

                "density_pct": round(
                    matrix.nnz
                    / (
                        matrix.shape[0]
                        * matrix.shape[1]
                    )
                    * 100,

                    6
                ),

                "zero_vector_count": zero_count,

                "zero_candidate_count": int(
                    (
                        zero_mask
                        & candidate_mask
                    ).sum()
                ),

                "shape_passed": shape_passed,

                "finite_passed": finite_passed,

                "normalization_passed": (
                    normalization_passed
                ),

                "zero_match_passed": zero_match_passed,

                "keyword_check_passed": (
                    keyword_check_passed
                ),

                "structural_passed": structural_passed,

                "comparison_eligible": (
                    comparison_eligible
                ),

                "matrix_file": matrix_path.name,

                "feature_file": feature_path.name
            }

            summaries.append(summary)

            artifacts[experiment_id] = {
                "matrix_sha256": sha256(
                    matrix_path
                ),

                "features_sha256": sha256(
                    feature_path
                )
            }

            # 콘솔 출력

            print(
                f"\n[{experiment_id}] "
                f"{field} / "
                f"{n_min}~{n_max}-gram"
            )

            print(
                f"행렬 크기: {matrix.shape}"
            )

            print(
                f"제로 벡터: {zero_count} / "
                f"참가 후보: "
                f"{summary['zero_candidate_count']}"
            )

            print(
                f"희소 행렬 밀도: "
                f"{summary['density_pct']}%"
            )

            print("구조 검증: PASS")

            print(
                "모델 비교 대상:",

                "YES"
                if comparison_eligible
                else "NO"
            )

    # 13. 전체 실험 검증

    overall_passed = (
        len(summaries)
        == len(TEXT_FIELDS) * len(RANGES)

        and all(
            summary["structural_passed"]
            for summary in summaries
        )

        and all(
            any(
                summary["text_field"] == field

                and summary["comparison_eligible"]

                for summary in summaries
            )

            for field in TEXT_FIELDS.values()
        )
    )

    # 14. 실험 요약 및 제로 벡터 결과 저장

    save_csv(
        RESULT_DIR / "tfidf_summary_500.csv",

        summaries,

        list(summaries[0])
    )

    save_csv(
        RESULT_DIR / "tfidf_zero_vectors_500.csv",

        zero_rows,

        [
            "experiment_id",
            "row_index",
            "artifact_id",
            "name",
            "text",
            "candidate_eligible"
        ]
    )

    # 전체 검증 결과 저장

    write_json(
        RESULT_DIR / "tfidf_validation_500.json",

        {
            "run_id": run_id,

            "source_data_sha256": source_hash,

            "candidate_audit_sha256": audit_hash,

            "artifact_index_sha256": sha256(
                index_path
            ),

            "target_count": TARGET,

            "candidate_count": len(eligible),

            "package_versions": {
                "numpy": np.__version__,

                "scipy": scipy.__version__,

                "scikit-learn": sklearn.__version__
            },

            "vectorizer_config": {
                "analyzer": (
                    "within-token character ngrams"
                ),

                "min_df": 1,

                "max_df": 1.0,

                "use_idf": True,

                "smooth_idf": True,

                "sublinear_tf": True,

                "norm": "l2",

                "dtype": "float32"
            },

            "experiments": summaries,

            "artifact_hashes": artifacts,

            "comparison_eligible_ids": [
                summary["experiment_id"]

                for summary in summaries

                if summary["comparison_eligible"]
            ],

            "overall_passed": overall_passed
        }
    )

    print("\n" + "=" * 65)

    print(
        "전체 실험:",
        len(summaries)
    )

    print(
        "모델 비교 가능:",

        sum(
            summary["comparison_eligible"]

            for summary in summaries
        )
    )

    print(
        "최종 TF-IDF 검증:",

        "PASS"
        if overall_passed
        else "FAIL"
    )

    print("=" * 65)

    return 0 if overall_passed else 1


if __name__ == "__main__":

    raise SystemExit(main())