import json
import shutil
from pathlib import Path

import numpy as np

from analyze_pilot_keywords_v2 import (
    load_data,
    read_json,
    read_csv,
    save_csv,
    sha256,
)

from prepare_pilot_evaluation_v2 import (
    similarity_matrix,
    validate_index,
)


# 1. 기본 설정

BASE_DIR = Path(__file__).resolve().parent.parent

EVALUATION_DIR = BASE_DIR / "results/v2/model_evaluation"
EMBEDDING_RESULT_DIR = BASE_DIR / "results/v2/embeddings"
RESULT_DIR = BASE_DIR / "results/v2/similarity"

TARGET = 500
TOP_K = 5
TOLERANCE = 1e-10


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 선정 모델 및 평가 결과 검증

def load_selected_model(
    run_id,
    rows,
    eligible_ids,
    source_hash,
    audit_hash,
):

    selection_path = EVALUATION_DIR / "model_selection_500.json"

    summary_path = (
        EVALUATION_DIR / "model_evaluation_summary_500.json"
    )

    config_path = (
        EVALUATION_DIR / "evaluation_config_500.json"
    )

    ranking_path = (
        EVALUATION_DIR / "model_rankings_500.csv"
    )

    review_path = (
        EVALUATION_DIR / "review_pairs_500.csv"
    )

    selection = read_json(selection_path)
    config = read_json(config_path)

    require(
        selection["overall_passed"],
        "모델 선정 검증 실패"
    )

    require(
        config["overall_passed"],
        "평가 구성 검증 실패"
    )

    require(
        selection["run_id"] == run_id
        and config["run_id"] == run_id,
        "실행 ID 불일치"
    )

    require(
        selection["target_count"] == len(rows) == TARGET,
        "분석 대상 건수 불일치"
    )

    require(
        selection["candidate_count"] == len(eligible_ids),
        "참가 후보 건수 불일치"
    )

    require(
        selection["source_data_sha256"] == source_hash
        and config["source_data_sha256"] == source_hash,
        "전처리 데이터 해시 불일치"
    )

    require(
        selection["candidate_audit_sha256"] == audit_hash
        and config["candidate_audit_sha256"] == audit_hash,
        "참가 후보 판정 데이터 불일치"
    )

    require(
        sha256(summary_path)
        == selection["evaluation_summary_sha256"],
        "모델 평가 결과 변경 감지"
    )

    require(
        sha256(config_path)
        == selection["evaluation_config_sha256"],
        "평가 설정 변경 감지"
    )

    require(
        sha256(ranking_path) == config["rankings_sha256"],
        "평가 순위 데이터 변경 감지"
    )

    require(
        sha256(review_path) == selection["review_sha256"],
        "수동 평가 데이터 변경 감지"
    )

    model_id = selection["selected_model_id"]

    require(
        model_id in config["model_ids"],
        "선정 모델이 비교 실험에 존재하지 않음"
    )

    require(
        selection["matrix_sha256"]
        == config["matrix_hashes"][model_id],
        "평가 모델과 선정 모델의 행렬 불일치"
    )

    require(
        selection["artifact_index_sha256"]
        == config["artifact_index_sha256"],
        "평가 인덱스와 선정 모델 인덱스 불일치"
    )

    require(
        selection["model_family"] == "semantic_embedding",
        "의미 기반 임베딩 모델이 아님"
    )

    embedding_validation_path = (
        EMBEDDING_RESULT_DIR / "embedding_validation_500.json"
    )

    embedding_validation = read_json(
        embedding_validation_path
    )

    require(
        embedding_validation["overall_passed"],
        "임베딩 검증 실패"
    )

    require(
        sha256(embedding_validation_path)
        == selection["vectorization_validation_sha256"],
        "임베딩 검증 파일 변경 감지"
    )

    require(
        embedding_validation["matrix_hashes"][model_id]
        == selection["matrix_sha256"],
        "임베딩 행렬 해시 불일치"
    )

    matrix_path = BASE_DIR / selection["matrix_path"]

    index_path = BASE_DIR / selection["artifact_index_path"]

    require(
        sha256(matrix_path) == selection["matrix_sha256"],
        "선정 모델 파일 변경 감지"
    )

    require(
        sha256(index_path)
        == selection["artifact_index_sha256"],
        "선정 모델 인덱스 변경 감지"
    )

    validate_index(
        index_path,
        rows,
        eligible_ids,
        selection["artifact_index_sha256"],
    )

    print("선정 모델 및 평가 결과 무결성 검증: PASS")

    return (
        selection,
        config,
        matrix_path,
        index_path,
        ranking_path,
        sha256(selection_path),
    )


# 3. 유사도 행렬 구조 검증

def validate_similarity(matrix, document_count):

    shape_passed = (
        matrix.shape == (document_count, document_count)
    )

    finite_passed = bool(
        np.isfinite(matrix).all()
    )

    require(
        shape_passed and finite_passed,
        "유사도 행렬 크기 또는 유한성 검증 실패"
    )

    minimum = float(matrix.min())
    maximum = float(matrix.max())

    symmetry_error = float(
        np.max(np.abs(matrix - matrix.T))
    )

    diagonal_error = float(
        np.max(np.abs(np.diag(matrix) - 1.0))
    )

    validation = {
        "shape_passed": bool(shape_passed),
        "finite_passed": finite_passed,
        "range_passed": (
            minimum >= -1.0 - TOLERANCE
            and maximum <= 1.0 + TOLERANCE
        ),
        "symmetry_passed": symmetry_error <= TOLERANCE,
        "diagonal_passed": diagonal_error <= TOLERANCE,
        "maximum_symmetry_error": symmetry_error,
        "maximum_diagonal_error": diagonal_error,
    }

    validation["passed"] = all(
        validation[key]
        for key in (
            "shape_passed",
            "finite_passed",
            "range_passed",
            "symmetry_passed",
            "diagonal_passed",
        )
    )

    require(
        validation["passed"],
        "유사도 행렬 구조 검증 실패"
    )

    return validation


# 4. 기존 모델 평가 결과 재현 검증

def validate_evaluation_replay(
    matrix,
    rows,
    model_id,
    config,
    ranking_path,
):

    index_by_id = {
        row["id"]: index
        for index, row in enumerate(rows)
    }

    rankings = [
        row
        for row in read_csv(ranking_path)
        if row["model_id"] == model_id
    ]

    anchor_ids = [
        anchor["artifact_id"]
        for anchor in config["anchors"]
    ]

    top_k = int(config["top_k"])

    expected_count = len(anchor_ids) * top_k

    require(
        len(rankings) == expected_count,
        "선정 모델 평가 순위 건수 불일치"
    )

    require(
        {row["anchor_id"] for row in rankings}
        == set(anchor_ids),
        "평가 기준 유물 불일치"
    )

    checked_count = 0
    max_score_error = 0.0

    for anchor_id in anchor_ids:

        anchor_index = index_by_id[anchor_id]

        anchor_name = rows[anchor_index]["normalized_name"]

        evaluated = sorted(
            [
                row
                for row in rankings
                if row["anchor_id"] == anchor_id
            ],
            key=lambda row: int(row["rank"]),
        )

        require(
            [int(row["rank"]) for row in evaluated]
            == list(range(1, top_k + 1)),
            f"평가 순위 불일치: {anchor_id}"
        )

        used_names = {anchor_name}

        for result in evaluated:

            candidate_id = result["candidate_id"]
            candidate_index = index_by_id[candidate_id]

            candidate_name = (
                rows[candidate_index]["normalized_name"]
            )

            require(
                candidate_name not in used_names,
                f"동일 유물명 검색 결과 발견: {candidate_id}"
            )

            available_indices = [
                index
                for index, row in enumerate(rows)
                if index != anchor_index
                and row["normalized_name"] not in used_names
            ]

            require(
                bool(available_indices),
                "재현 가능한 검색 후보 부족"
            )

            best_score = float(
                matrix[anchor_index, available_indices].max()
            )

            actual_score = float(
                matrix[anchor_index, candidate_index]
            )

            recorded_score = float(
                result["cosine_similarity"]
            )

            score_error = abs(
                actual_score - recorded_score
            )

            # 동점 후보는 허용하되,
            # 해당 순위에서 가장 높은 유사도인지 검증한다.

            require(
                abs(best_score - actual_score) <= TOLERANCE,
                f"기존 평가 순위 재현 실패: {candidate_id}"
            )

            # CSV에 저장된 소수점 반올림 오차 허용

            require(
                score_error <= 1e-6,
                f"기존 평가 유사도 재현 실패: {candidate_id}"
            )

            max_score_error = max(
                max_score_error,
                score_error,
            )

            used_names.add(candidate_name)
            checked_count += 1

    return {
        "anchor_count": len(anchor_ids),
        "top_k": top_k,
        "expected_count": expected_count,
        "checked_count": checked_count,
        "maximum_score_error": max_score_error,
        "passed": checked_count == expected_count,
    }


# 5. 고유 유물 쌍 유사도 추출

def extract_unique_pairs(matrix):

    indices = np.triu_indices(
        matrix.shape[0],
        k=1,
    )

    return matrix[indices]


# 6. 유사도 분포 통계

def calculate_statistics(values):

    require(
        len(values) > 0,
        "유사도 분석 대상 없음"
    )

    return {
        "unique_pair_count": int(len(values)),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
        "mean": float(np.mean(values)),
        "standard_deviation": float(np.std(values)),
        "median": float(np.median(values)),
        "percentile_05": float(np.percentile(values, 5)),
        "percentile_25": float(np.percentile(values, 25)),
        "percentile_75": float(np.percentile(values, 75)),
        "percentile_95": float(np.percentile(values, 95)),
        "percentile_99": float(np.percentile(values, 99)),
        "negative_count": int(np.sum(values < 0)),
        "above_090_count": int(np.sum(values >= 0.90)),
        "above_095_count": int(np.sum(values >= 0.95)),
        "near_identical_count": int(
            np.sum(values >= 0.999999)
        ),
    }


# 7. 구간별 유사도 분포

def calculate_histogram(values, scope):

    bins = np.linspace(-1.0, 1.0, 21)

    counts, edges = np.histogram(
        values,
        bins=bins,
    )

    require(
        int(counts.sum()) == len(values),
        f"유사도 구간 건수 불일치: {scope}"
    )

    records = []

    for index, count in enumerate(counts):

        records.append({
            "scope": scope,
            "lower_bound": round(float(edges[index]), 1),
            "upper_bound": round(float(edges[index + 1]), 1),
            "count": int(count),
            "ratio_pct": round(
                int(count) / len(values) * 100,
                6,
            ),
        })

    return records


# 8. 전체 유물 → 참가 가능 유물 검색

def generate_neighbors(
    matrix,
    rows,
    eligible_indices,
):

    records = []

    for anchor_index, anchor in enumerate(rows):

        # 동점이면 유물 ID를 기준으로 정렬한다.
        ranked_indices = sorted(
            eligible_indices,
            key=lambda index: (
                -float(matrix[anchor_index, index]),
                rows[index]["id"],
            ),
        )

        used_names = {
            anchor["normalized_name"]
        }

        rank = 0

        for candidate_index in ranked_indices:

            candidate = rows[candidate_index]

            if candidate_index == anchor_index:
                continue

            candidate_name = candidate["normalized_name"]

            if candidate_name in used_names:
                continue

            used_names.add(candidate_name)

            rank += 1

            records.append({
                "anchor_id": anchor["id"],
                "anchor_name": anchor["name"],
                "anchor_material": anchor["material"],
                "anchor_normalized_name": (
                    anchor["normalized_name"]
                ),
                "candidate_id": candidate["id"],
                "candidate_name": candidate["name"],
                "candidate_material": candidate["material"],
                "candidate_normalized_name": candidate_name,
                "rank": rank,
                "cosine_similarity": round(
                    float(
                        matrix[anchor_index, candidate_index]
                    ),
                    12,
                ),
            })

            if rank == TOP_K:
                break

        require(
            rank == TOP_K,
            f"검색 후보 부족: {anchor['id']}"
        )

    return records


# 9. 검색 결과 검증

def validate_neighbors(
    neighbors,
    rows,
    eligible_ids,
):

    pair_keys = [
        (
            row["anchor_id"],
            row["candidate_id"],
        )
        for row in neighbors
    ]

    name_keys = [
        (
            row["anchor_id"],
            row["candidate_normalized_name"],
        )
        for row in neighbors
    ]

    validation = {
        "expected_count": len(rows) * TOP_K,
        "actual_count": len(neighbors),

        "self_match_count": sum(
            row["anchor_id"] == row["candidate_id"]
            for row in neighbors
        ),

        "same_name_match_count": sum(
            row["anchor_normalized_name"]
            == row["candidate_normalized_name"]
            for row in neighbors
        ),

        "duplicate_pair_count": (
            len(pair_keys) - len(set(pair_keys))
        ),

        "duplicate_candidate_name_count": (
            len(name_keys) - len(set(name_keys))
        ),

        "ineligible_candidate_count": sum(
            row["candidate_id"] not in eligible_ids
            for row in neighbors
        ),
    }

    validation["passed"] = (
        validation["expected_count"]
        == validation["actual_count"]
        and validation["self_match_count"] == 0
        and validation["same_name_match_count"] == 0
        and validation["duplicate_pair_count"] == 0
        and validation["duplicate_candidate_name_count"] == 0
        and validation["ineligible_candidate_count"] == 0
    )

    require(
        validation["passed"],
        "유사 유물 검색 검증 실패"
    )

    return validation


# 10. 전체 실행

def main():

    print("=" * 65)
    print("유물살롱 V2 코사인 유사도 행렬 생성")
    print("=" * 65)

    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash,
    ) = load_data()

    require(
        len(rows) == TARGET,
        "초기 표본 건수 불일치"
    )

    run_dir = (
        BASE_DIR / "data/processed/v2" / run_id
    )

    audit_path = (
        run_dir
        / "worldcup_candidates"
        / "candidate_audit.csv"
    )

    require(
        sha256(audit_path) == audit_hash,
        "참가 후보 검증 파일 변경 감지"
    )

    audit_rows = read_csv(audit_path)

    require(
        [row["artifact_id"] for row in audit_rows]
        == [row["id"] for row in rows],
        "참가 후보 감사 데이터 순서 불일치"
    )

    eligible_ids = {
        row["artifact_id"]
        for row in audit_rows
        if row["final_status"] == "ELIGIBLE"
    }

    require(
        len(eligible_ids) == len(eligible),
        "참가 후보 수 불일치"
    )

    eligible_indices = [
        index
        for index, row in enumerate(rows)
        if row["id"] in eligible_ids
    ]

    print(f"전체 분석 대상: {len(rows):,}")
    print(f"월드컵 참가 후보: {len(eligible_ids):,}")

    (
        selection,
        config,
        matrix_path,
        index_path,
        ranking_path,
        selection_hash,
    ) = load_selected_model(
        run_id,
        rows,
        eligible_ids,
        source_hash,
        audit_hash,
    )

    model_id = selection["selected_model_id"]
    dimension = int(selection["matrix_dimension"])

    print(f"선정 모델: {model_id}")
    print(f"벡터 차원: {dimension}")

    # STEP 10에서 사용한 계산 함수 재사용

    matrix = similarity_matrix(
        matrix_path,
        selection["matrix_sha256"],
        dimension,
    )

    matrix = np.asarray(
        matrix,
        dtype=np.float64,
    )

    matrix_validation = validate_similarity(
        matrix,
        len(rows),
    )

    print("\n[유사도 행렬 검증]")

    for key, value in matrix_validation.items():
        print(f"{key}: {value}")

    replay_validation = validate_evaluation_replay(
        matrix,
        rows,
        model_id,
        config,
        ranking_path,
    )

    require(
        replay_validation["passed"],
        "평가 결과 재현 실패"
    )

    print("\n[기존 평가 결과 재현]")

    for key, value in replay_validation.items():
        print(f"{key}: {value}")

    # 전체 표본 유물 간 유사도

    all_values = extract_unique_pairs(matrix)

    require(
        len(all_values)
        == len(rows) * (len(rows) - 1) // 2,
        "전체 유물 쌍 수 불일치"
    )

    # 참가 가능 유물 간 유사도

    eligible_matrix = matrix[
        np.ix_(eligible_indices, eligible_indices)
    ]

    eligible_values = extract_unique_pairs(
        eligible_matrix
    )

    candidate_count = len(eligible_indices)

    require(
        len(eligible_values)
        == candidate_count * (candidate_count - 1) // 2,
        "참가 가능 유물 쌍 수 불일치"
    )

    distributions = {
        "ALL": calculate_statistics(all_values),
        "ELIGIBLE": calculate_statistics(eligible_values),
    }

    histogram_records = []

    histogram_records.extend(
        calculate_histogram(all_values, "ALL")
    )

    histogram_records.extend(
        calculate_histogram(eligible_values, "ELIGIBLE")
    )

    for scope, stats in distributions.items():

        print(f"\n[{scope} 유사도 분포]")

        for key, value in stats.items():

            if isinstance(value, float):
                print(f"{key}: {value:.6f}")

            else:
                print(f"{key}: {value:,}")

    neighbors = generate_neighbors(
        matrix,
        rows,
        eligible_indices,
    )

    neighbor_validation = validate_neighbors(
        neighbors,
        rows,
        eligible_ids,
    )

    print("\n[유사 유물 검색 검증]")

    for key, value in neighbor_validation.items():
        print(f"{key}: {value}")

    # 기존 평가 기준 유물 중 3건을 검색 예시로 출력

    print("\n[유사 유물 검색 예시]")

    for anchor in config["anchors"][:3]:

        anchor_id = anchor["artifact_id"]

        print(f"\n기준 유물: {anchor['name']}")

        examples = [
            row
            for row in neighbors
            if row["anchor_id"] == anchor_id
        ]

        for result in examples:

            print(
                f"{result['rank']}위 "
                f"{result['candidate_name']} "
                f"({result['candidate_material']}) "
                f"{result['cosine_similarity']:.6f}"
            )

    # 모든 검증 완료 후 파일 저장

    output_dir = run_dir / "similarity_500"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    similarity_path = (
        output_dir / f"{model_id}_similarity.npy"
    )

    output_index_path = (
        output_dir / "artifact_index.csv"
    )

    histogram_path = (
        RESULT_DIR / "similarity_distribution_500.csv"
    )

    neighbors_path = (
        RESULT_DIR / "similarity_neighbors_500.csv"
    )

    summary_path = (
        RESULT_DIR / "similarity_summary_500.json"
    )

    np.save(
        similarity_path,
        matrix,
        allow_pickle=False,
    )

    shutil.copyfile(
        index_path,
        output_index_path,
    )

    require(
        sha256(output_index_path)
        == selection["artifact_index_sha256"],
        "저장된 인덱스 파일 불일치"
    )

    # 저장된 행렬을 다시 읽어 검증

    saved_matrix = np.load(
        similarity_path,
        allow_pickle=False,
    )

    require(
        np.array_equal(saved_matrix, matrix),
        "저장된 유사도 행렬 불일치"
    )

    save_csv(
        histogram_path,
        histogram_records,
        [
            "scope",
            "lower_bound",
            "upper_bound",
            "count",
            "ratio_pct",
        ],
    )

    save_csv(
        neighbors_path,
        neighbors,
        [
            "anchor_id",
            "anchor_name",
            "anchor_material",
            "anchor_normalized_name",
            "candidate_id",
            "candidate_name",
            "candidate_material",
            "candidate_normalized_name",
            "rank",
            "cosine_similarity",
        ],
    )

    summary = {
        "run_id": run_id,

        "target_count": len(rows),
        "candidate_count": candidate_count,

        "source_data_sha256": source_hash,
        "candidate_audit_sha256": audit_hash,
        "model_selection_sha256": selection_hash,

        "model_id": model_id,
        "model_name": selection["embedding_model_name"],
        "text_field": selection["text_field"],
        "embedding_dimension": dimension,
        "embedding_matrix_sha256": (
            selection["matrix_sha256"]
        ),

        "similarity_method": (
            "float64 cosine with explicit L2 norm denominator"
        ),

        "similarity_shape": list(matrix.shape),
        "similarity_dtype": str(matrix.dtype),
        "similarity_matrix_size_bytes": int(matrix.nbytes),

        "similarity_matrix_path": str(
            similarity_path.relative_to(BASE_DIR)
        ),

        "similarity_matrix_sha256": sha256(
            similarity_path
        ),

        "artifact_index_path": str(
            output_index_path.relative_to(BASE_DIR)
        ),

        "artifact_index_sha256": sha256(
            output_index_path
        ),

        "similarity_validation": matrix_validation,
        "evaluation_replay_validation": replay_validation,

        "similarity_distribution": distributions,

        "distribution_policy": {
            "exclude_self": True,
            "unique_unordered_pairs": True,
            "near_identical_threshold": 0.999999,
            "histogram_interval": 0.1,
        },

        "neighbor_policy": {
            "anchor_scope": "ALL",
            "candidate_scope": "ELIGIBLE",
            "top_k": TOP_K,
            "exclude_self": True,
            "exclude_same_normalized_name": True,
            "unique_candidate_names": True,
        },

        "neighbor_validation": neighbor_validation,

        "output_sha256": {
            histogram_path.name: sha256(histogram_path),
            neighbors_path.name: sha256(neighbors_path),
        },

        "overall_passed": True,
    }

    with summary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 65)
    print("코사인 유사도 행렬 생성 결과")
    print("=" * 65)

    print(f"행렬 크기: {matrix.shape}")
    print(f"행렬 자료형: {matrix.dtype}")

    print(
        f"전체 고유 유물 쌍: "
        f"{len(all_values):,}개"
    )

    print(
        f"참가 후보 고유 유물 쌍: "
        f"{len(eligible_values):,}개"
    )

    print(f"행렬 저장: {similarity_path.name}")
    print(f"결과 저장: {histogram_path.name}")
    print(f"결과 저장: {neighbors_path.name}")
    print(f"결과 저장: {summary_path.name}")

    print("최종 유사도 행렬 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()