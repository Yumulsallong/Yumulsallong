
import hashlib
import json
import random
from collections import defaultdict

import numpy as np
from scipy.sparse import load_npz

from analyze_pilot_keywords_v2 import (
    BASE_DIR, TARGET, load_data, read_json,
    read_csv, save_csv, sha256
)


# 1. 평가 환경 설정
RESULT_DIR = BASE_DIR / "results/v2/model_evaluation"

SEED = 42
TOP_K = 2

TFIDF_IDS = ("A13", "A14", "B13", "B14", "C13", "C14")
EMBEDDING_IDS = ("E_A", "E_B", "E_C")
WEIGHTED_IDS = ("W1", "W2", "W3")

REVIEW_FIELDS = (
    "name", "era", "material", "purpose", "description"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


# 2. 이전 벡터화 실험 결과 검증
def validate_summary(
    report, run_id, source_hash, audit_hash, candidate_count
):
    require(
        report["overall_passed"]
        and report["run_id"] == run_id
        and report["source_data_sha256"] == source_hash
        and report["candidate_audit_sha256"] == audit_hash
        and report["target_count"] == TARGET
        and report["candidate_count"] == candidate_count,
        "이전 벡터화 결과와 현재 데이터 불일치"
    )


# 3. 유물 인덱스 검증
def validate_index(path, rows, eligible_ids, expected_hash):
    require(
        sha256(path) == expected_hash,
        "인덱스 해시 불일치"
    )

    index = read_csv(path)

    require(
        len(index) == len(rows),
        "인덱스 건수 불일치"
    )

    for i, (item, row) in enumerate(zip(index, rows)):
        require(
            item["row_index"] == str(i)
            and item["artifact_id"] == row["id"]
            and item["normalized_name"] == row["normalized_name"]
            and item["candidate_eligible"]
            == str(row["id"] in eligible_ids),
            f"인덱스 행 불일치: {i}"
        )


# 4. 코사인 유사도 행렬 생성 및 검증
def similarity_matrix(path, expected_hash, dimension):

    require(
        sha256(path) == expected_hash,
        f"해시 불일치: {path.name}"
    )

    is_sparse = path.suffix == ".npz"

    # 계산 정밀도 향상을 위해 float64 사용
    if is_sparse:
        matrix = load_npz(path).tocsr().astype(np.float64)
        finite = np.isfinite(matrix.data).all()

    else:
        matrix = np.load(
            path,
            allow_pickle=False
        ).astype(np.float64)

        finite = np.isfinite(matrix).all()

    # 원본 벡터 구조 검증
    require(
        matrix.shape == (TARGET, dimension),
        f"벡터 차원 불일치: {path.name}"
    )

    require(
        finite,
        f"NaN 또는 Infinity 발견: {path.name}"
    )

    # 실제 L2 Norm 계산
    if is_sparse:
        norms = np.sqrt(
            np.asarray(
                matrix.multiply(matrix).sum(axis=1)
            ).ravel()
        )

    else:
        norms = np.linalg.norm(matrix, axis=1)

    # 제로 벡터 검증
    require(
        np.isfinite(norms).all()
        and (norms > 0).all(),
        f"제로 벡터 또는 유효하지 않은 norm: {path.name}"
    )

    # 원본 벡터 정규화 검증
    norm_error = float(
        np.max(np.abs(norms - 1.0))
    )

    print(
        f"[{path.stem}] "
        f"최대 원본 L2 Norm 오차: {norm_error:.3e}"
    )

    require(
        norm_error <= 1e-5,
        f"원본 정규화 검증 실패: {path.name}"
    )

    # 벡터 내적 계산
    if is_sparse:
        gram = (matrix @ matrix.T).toarray()

    else:
        gram = matrix @ matrix.T

    # 정확한 코사인 유사도 계산
    similarity = gram / np.outer(norms, norms)

    # 유사도 행렬 구조 검증
    require(
        similarity.shape == (TARGET, TARGET),
        f"유사도 행렬 크기 오류: {path.name}"
    )

    require(
        np.isfinite(similarity).all(),
        f"유사도 NaN 또는 Infinity: {path.name}"
    )

    # 대각 원소 및 대칭성 오차 계산
    diagonal_error = float(
        np.max(
            np.abs(np.diag(similarity) - 1.0)
        )
    )

    symmetry_error = float(
        np.max(
            np.abs(similarity - similarity.T)
        )
    )

    print(f"  대각 오차: {diagonal_error:.3e}")
    print(f"  대칭 오차: {symmetry_error:.3e}")

    require(
        diagonal_error <= 1e-10,
        f"대각 검증 실패: {path.name}"
    )

    require(
        symmetry_error <= 1e-10,
        f"대칭 검증 실패: {path.name}"
    )

    require(
        similarity.min() >= -1.0 - 1e-10
        and similarity.max() <= 1.0 + 1e-10,
        f"유사도 범위 검증 실패: {path.name}"
    )

    # 검증을 통과한 미세 연산 오차만 보정
    return np.clip(similarity, -1.0, 1.0)


# 5. 재질별 기준 유물 추출
def choose_anchors(rows, eligible_ids, rng):

    groups = defaultdict(list)

    for i, row in enumerate(rows):
        if row["id"] in eligible_ids:
            code = row["_sampling"]["stratum_code"]
            groups[code].append(i)

    anchors = []
    used_names = set()

    for code in sorted(groups):

        names = defaultdict(list)

        for i in groups[code]:
            name = rows[i]["normalized_name"]

            if name not in used_names:
                names[name].append(i)

        require(
            bool(names),
            f"고유 기준 유물 부족: {code}"
        )

        name = rng.choice(sorted(names))
        i = rng.choice(names[name])

        anchors.append(i)
        used_names.add(name)

    return anchors


# 6. 기준 유물별 상위 유사 유물 검색
def top_neighbors(similarity, rows, anchor):

    used_names = {
        rows[anchor]["normalized_name"]
    }

    candidates = sorted(
        range(len(rows)),
        key=lambda i: (
            -float(similarity[anchor, i]),
            rows[i]["id"]
        )
    )

    selected = []

    for i in candidates:
        name = rows[i]["normalized_name"]

        if name in used_names:
            continue

        selected.append(i)
        used_names.add(name)

        if len(selected) == TOP_K:
            break

    require(
        len(selected) == TOP_K,
        "상위 검색 결과 부족"
    )

    return selected


# 7. 수동 평가용 유물 쌍 생성
def review_record(anchor, candidate):

    result = {
        "pair_id": f'{anchor["id"]}:{candidate["id"]}',
        "anchor_id": anchor["id"]
    }

    for field in REVIEW_FIELDS:
        result[f"anchor_{field}"] = anchor[field]

    result["candidate_id"] = candidate["id"]

    for field in REVIEW_FIELDS:
        result[f"candidate_{field}"] = candidate[field]

    result.update(relevance="", reason="")

    return result


# 8. 평가 대상 변경 여부 검증용 해시
def review_metadata_hash(reviews):

    records = [
        {
            k: v
            for k, v in row.items()
            if k not in ("relevance", "reason")
        }
        for row in sorted(
            reviews,
            key=lambda r: r["pair_id"]
        )
    ]

    payload = json.dumps(
        records,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":")
    )

    return hashlib.sha256(
        payload.encode("utf-8")
    ).hexdigest()


# 9. 전체 평가 데이터 생성
def main():

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    eligible_ids = {
        row["id"] for row in eligible
    }

    run_dir = BASE_DIR / "data/processed/v2" / run_id

    review_path = RESULT_DIR / "review_pairs_500.csv"
    ranking_path = RESULT_DIR / "model_rankings_500.csv"
    config_path = RESULT_DIR / "evaluation_config_500.json"

    # 기존 평가 파일 보호
    require(
        not any(
            p.exists()
            for p in (
                review_path,
                ranking_path,
                config_path
            )
        ),
        "기존 평가 파일이 있습니다. 채점 데이터 보호를 위해 중단합니다."
    )

    print("=" * 65)
    print("유물살롱 V2 유사도 모델 평가 데이터 생성")
    print("=" * 65)
    print("전체 분석 유물:", len(rows))
    print("월드컵 참가 후보:", len(eligible))

    sources = [
        (
            "tfidf",
            "tfidf_validation_500.json",
            TFIDF_IDS,
            "experiments"
        ),
        (
            "embeddings",
            "embedding_validation_500.json",
            EMBEDDING_IDS,
            "experiments"
        ),
        (
            "weighted",
            "weighted_embedding_validation_500.json",
            WEIGHTED_IDS,
            "weighted_experiments"
        )
    ]

    matrices = {}
    hashes = {}
    index_hash = None

    # 모델별 벡터 행렬 로드
    for folder, filename, model_ids, experiment_key in sources:

        report = read_json(
            BASE_DIR / "results/v2" / folder / filename
        )

        validate_summary(
            report,
            run_id,
            source_hash,
            audit_hash,
            len(eligible)
        )

        current_hash = report["artifact_index_sha256"]

        if index_hash is None:
            index_hash = current_hash

        require(
            current_hash == index_hash,
            "모델 간 인덱스 해시 불일치"
        )

        matrix_dir = run_dir / f"{folder}_500"

        validate_index(
            matrix_dir / "artifact_index.csv",
            rows,
            eligible_ids,
            index_hash
        )

        if folder == "tfidf":
            require(
                set(report["comparison_eligible_ids"])
                == set(model_ids),
                "TF-IDF 비교 대상 변경 감지"
            )

        experiments = {
            r["experiment_id"]: r
            for r in report[experiment_key]
        }

        for model_id in model_ids:

            exp = experiments[model_id]

            if folder == "tfidf":

                require(
                    exp["comparison_eligible"]
                    and exp["structural_passed"],
                    f"{model_id}: 비교 불가"
                )

                digest = report["artifact_hashes"][
                    model_id
                ]["matrix_sha256"]

                dimension = exp["feature_count"]

            else:

                require(
                    exp["passed"],
                    f"{model_id}: 비교 불가"
                )

                digest = report["matrix_hashes"][model_id]

                dimension = exp.get(
                    "embedding_dimension",
                    exp.get("dimension")
                )

            path = matrix_dir / exp["matrix_file"]

            matrices[model_id] = similarity_matrix(
                path,
                digest,
                dimension
            )

            hashes[model_id] = digest

            print(f"[{model_id}] 유사도 행렬 검증: PASS")

    # 기준 유물 추출
    rng = random.Random(SEED)

    anchors = choose_anchors(
        rows, eligible_ids, rng
    )

    require(bool(anchors), "기준 유물 없음")

    anchor_records = []
    rankings = []
    pair_map = {}

    for i in anchors:

        row = rows[i]

        anchor_records.append({
            "artifact_id": row["id"],
            "name": row["name"],
            "material": row["material"],
            "era": row["era"],
            "stratum_code": row["_sampling"]["stratum_code"]
        })

    # 모델별 상위 유사 유물 검색
    for model_id, similarity in matrices.items():

        for i in anchors:

            neighbors = top_neighbors(
                similarity, rows, i
            )

            for rank, j in enumerate(neighbors, 1):

                review = review_record(
                    rows[i], rows[j]
                )

                pair_id = review["pair_id"]

                pair_map[pair_id] = review

                rankings.append({
                    "model_id": model_id,
                    "pair_id": pair_id,
                    "anchor_id": rows[i]["id"],
                    "candidate_id": rows[j]["id"],
                    "rank": rank,
                    "cosine_similarity": float(
                        similarity[i, j]
                    )
                })

    # 평가 순서 무작위 배치
    reviews = []

    for i in anchors:

        group = [
            r for r in pair_map.values()
            if r["anchor_id"] == rows[i]["id"]
        ]

        group.sort(key=lambda r: r["pair_id"])
        rng.shuffle(group)
        reviews.extend(group)

    # 평가 데이터 무결성 검증
    expected = len(matrices) * len(anchors) * TOP_K

    require(
        len(rankings) == expected
        and len({
            (r["model_id"], r["pair_id"])
            for r in rankings
        }) == expected
        and len({
            r["pair_id"]
            for r in reviews
        }) == len(reviews)
        and {
            r["pair_id"]
            for r in rankings
        } == {
            r["pair_id"]
            for r in reviews
        }
        and all(
            r["anchor_id"] != r["candidate_id"]
            for r in rankings
        ),
        "평가 데이터 검증 실패"
    )

    # 10. 평가 파일 저장
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        ranking_path,
        rankings,
        list(rankings[0])
    )

    save_csv(
        review_path,
        reviews,
        list(reviews[0])
    )

    config = {
        "run_id": run_id,
        "source_data_sha256": source_hash,
        "candidate_audit_sha256": audit_hash,
        "artifact_index_sha256": index_hash,
        "target_count": TARGET,
        "candidate_count": len(eligible),
        "random_seed": SEED,
        "anchor_policy": "one eligible unique name per material stratum",
        "search_scope": "ALL",
        "exclude_same_normalized_name": True,
        "unique_neighbor_names": True,
        "anchor_count": len(anchors),
        "anchors": anchor_records,
        "top_k": TOP_K,
        "model_ids": list(matrices),
        "matrix_hashes": hashes,
        "ranking_count": len(rankings),
        "review_pair_count": len(reviews),
        "rankings_sha256": sha256(ranking_path),
        "review_metadata_sha256": review_metadata_hash(reviews),
        "relevance_labels": {
            "0": "unrelated",
            "1": "partially related",
            "2": "highly related",
            "U": "insufficient information"
        },
        "primary_metric": "pooled_nDCG@2",
        "similarity_method": (
            "float64 cosine with explicit L2 norm denominator"
        ),
        "overall_passed": True
    }

    config_path.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2
        ) + "\n",
        encoding="utf-8"
    )

    # 11. 최종 결과 출력
    print("\n[기준 유물]")

    for anchor in anchor_records:
        print(
            f'{anchor["material"]}: '
            f'{anchor["name"]} ({anchor["era"]})'
        )

    print("\n" + "=" * 65)
    print("평가 데이터 생성 결과")
    print("=" * 65)
    print("비교 모델:", len(matrices))
    print("기준 유물:", len(anchors))
    print("모델별 검색 결과:", len(rankings))
    print("중복 제거 후 평가 쌍:", len(reviews))

    print("\n[파일 저장 완료]")
    print(ranking_path.name)
    print(review_path.name)
    print(config_path.name)

    print("\n최종 평가 데이터 구조 검증: PASS")
    print("수동 유사도 평가: PENDING")
    print("=" * 65)


if __name__ == "__main__":
    main()
