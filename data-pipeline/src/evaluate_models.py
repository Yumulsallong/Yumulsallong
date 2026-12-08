import argparse
import json

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

RANDOM_SEED = 42
TOP_K = 2

TFIDF_MODELS = [
    "A13", "A14",
    "B13", "B14", "B24",
    "C13", "C14", "C24"
]

EMBEDDING_MODELS = [
    "E_A", "E_B", "E_C"
]

WEIGHTED_MODELS = [
    "W1", "W2", "W3"
]

ALL_MODELS = (
    TFIDF_MODELS
    + EMBEDDING_MODELS
    + WEIGHTED_MODELS
)


# 전처리 데이터 불러오기
def load_artifacts(target):

    path = PROCESSED_DIR / f"artifacts_{target}_processed.jsonl"

    with path.open(encoding="utf-8") as file:

        artifacts = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    ids = [item["id"] for item in artifacts]

    if len(artifacts) != target:
        raise RuntimeError("데이터 수 불일치")

    if not all(ids) or len(set(ids)) != target:
        raise RuntimeError("유물 ID 검증 실패")

    return [
        item for item in artifacts
        if item["analysis_eligible"]
    ]


# 벡터 행과 유물 ID 일치 검증
def validate_index(directory, artifacts):

    index_df = pd.read_csv(
        directory / "artifact_index.csv",
        encoding="utf-8-sig",
        dtype={"artifact_id": str}
    )

    expected_ids = [
        item["id"] for item in artifacts
    ]

    expected_rows = list(
        range(len(artifacts))
    )

    if index_df["artifact_id"].tolist() != expected_ids:
        raise RuntimeError("벡터 ID 순서 불일치")

    if index_df["row_index"].tolist() != expected_rows:
        raise RuntimeError("벡터 행 순서 불일치")


# 전체 비교 모델 불러오기
def load_models(target, artifacts):

    models = {}

    directories = {
        "tfidf": PROCESSED_DIR / f"tfidf_{target}",
        "embedding": PROCESSED_DIR / f"embeddings_{target}",
        "weighted": PROCESSED_DIR / f"weighted_{target}"
    }

    for directory in directories.values():
        validate_index(directory, artifacts)

    for model_id in TFIDF_MODELS:

        path = (
            directories["tfidf"]
            / f"{model_id}_matrix.npz"
        )

        models[model_id] = load_npz(path)

    for model_id in EMBEDDING_MODELS:

        path = (
            directories["embedding"]
            / f"{model_id}_matrix.npy"
        )

        models[model_id] = np.load(
            path, allow_pickle=False
        )

    for model_id in WEIGHTED_MODELS:

        path = (
            directories["weighted"]
            / f"{model_id}_matrix.npy"
        )

        models[model_id] = np.load(
            path, allow_pickle=False
        )

    for model_id, matrix in models.items():

        if matrix.shape[0] != len(artifacts):
            raise RuntimeError(
                f"{model_id}: 벡터 행 개수 오류"
            )

    return models


# 재질별 기준 유물 무작위 선정
def select_anchors(artifacts, anchor_count):

    rng = np.random.default_rng(RANDOM_SEED)

    groups = defaultdict(list)

    for index, item in enumerate(artifacts):

        stratum = item["_sampling"]["stratum_code"]

        groups[stratum].append(index)

    codes = sorted(groups)

    if not 1 <= anchor_count <= len(codes):
        raise ValueError("기준 유물 수 설정 오류")

    selected_codes = rng.choice(
        codes,
        size=anchor_count,
        replace=False
    )

    anchors = [
        int(rng.choice(groups[code]))
        for code in selected_codes
    ]

    return anchors


# 유사도 상위 유물 선정
def select_neighbors(scores, artifacts, anchor_index):

    anchor = artifacts[anchor_index]

    used_names = {
        anchor["normalized_name"]
    }

    selected = []

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    for index in ranked_indices:

        index = int(index)

        if index == anchor_index:
            continue

        candidate_name = (
            artifacts[index]["normalized_name"]
        )

        if candidate_name in used_names:
            continue

        selected.append(index)

        used_names.add(candidate_name)

        if len(selected) == TOP_K:
            break

    return selected


# 평가용 유물 쌍 생성
def create_review_pair(anchor, candidate):

    return {
        "pair_id": f'{anchor["id"]}:{candidate["id"]}',

        "anchor_id": anchor["id"],
        "anchor_name": anchor["name"],
        "anchor_era": anchor["era"],
        "anchor_material": anchor["material"],
        "anchor_purpose": anchor["purpose"],
        "anchor_description": anchor["description"],

        "candidate_id": candidate["id"],
        "candidate_name": candidate["name"],
        "candidate_era": candidate["era"],
        "candidate_material": candidate["material"],
        "candidate_purpose": candidate["purpose"],
        "candidate_description": candidate["description"],

        "relevance": "",
        "comment": ""
    }


# 블라인드 평가 데이터 생성
def prepare_evaluation(target, anchor_count, output_dir):

    review_file = output_dir / "review_pairs.csv"

    if review_file.exists():
        raise RuntimeError(
            "기존 평가 파일이 존재합니다. "
            "평가 결과 보호를 위해 덮어쓰지 않습니다."
        )

    artifacts = load_artifacts(target)

    models = load_models(
        target, artifacts
    )

    anchors = select_anchors(
        artifacts, anchor_count
    )

    rng = np.random.default_rng(RANDOM_SEED)

    review_pairs = {}
    ranking_records = []
    candidate_pools = defaultdict(set)

    for model_id, matrix in models.items():

        similarities = cosine_similarity(
            matrix[anchors],
            matrix
        )

        if not np.isfinite(similarities).all():
            raise RuntimeError(
                f"{model_id}: 유사도 유한성 검증 실패"
            )

        for position, anchor_index in enumerate(anchors):

            anchor = artifacts[anchor_index]
            scores = similarities[position]

            neighbors = select_neighbors(
                scores,
                artifacts,
                anchor_index
            )

            for rank, candidate_index in enumerate(
                neighbors, start=1
            ):

                candidate = artifacts[candidate_index]

                pair = create_review_pair(
                    anchor, candidate
                )

                pair_id = pair["pair_id"]

                review_pairs[pair_id] = pair

                candidate_pools[anchor_index].add(
                    candidate_index
                )

                ranking_records.append({
                    "model_id": model_id,
                    "pair_id": pair_id,
                    "anchor_id": anchor["id"],
                    "candidate_id": candidate["id"],
                    "rank": rank,
                    "cosine_similarity": float(
                        scores[candidate_index]
                    )
                })

    # 무작위 비교 유물 추가
    for anchor_index in anchors:

        anchor = artifacts[anchor_index]

        used_names = {
            artifacts[index]["normalized_name"]
            for index in candidate_pools[anchor_index]
        }

        used_names.add(
            anchor["normalized_name"]
        )

        candidates = [
            index
            for index, item in enumerate(artifacts)
            if item["normalized_name"] not in used_names
        ]

        if candidates:

            candidate_index = int(
                rng.choice(candidates)
            )

            pair = create_review_pair(
                anchor,
                artifacts[candidate_index]
            )

            review_pairs[pair["pair_id"]] = pair

    # 평가 파일에서는 모델명과 유사도 점수를 제공하지 않음
    review_df = pd.DataFrame(
        list(review_pairs.values())
    )

    review_df = review_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).sort_values(
        "anchor_id",
        kind="stable"
    ).reset_index(drop=True)

    rankings_df = pd.DataFrame(
        ranking_records
    )

    review_df.to_csv(
        review_file,
        index=False,
        encoding="utf-8-sig"
    )

    rankings_df.to_csv(
        output_dir / "model_rankings.csv",
        index=False,
        encoding="utf-8-sig"
    )

    config = {
        "target": target,
        "random_seed": RANDOM_SEED,
        "anchor_count": len(anchors),
        "anchor_ids": [
            artifacts[index]["id"]
            for index in anchors
        ],
        "model_count": len(models),
        "models": list(models),
        "top_k": TOP_K,
        "review_pair_count": len(review_df)
    }

    with (
        output_dir / "evaluation_config.json"
    ).open("w", encoding="utf-8") as file:

        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("=" * 65)
    print("유물살롱 모델 평가 데이터 생성")
    print("=" * 65)

    print(f"비교 모델: {len(models)}개")
    print(f"기준 유물: {len(anchors)}개")
    print(f"평가 유물 쌍: {len(review_df)}개")
    print(f"모델별 Top-K: {TOP_K}")

    print(f"\n평가 파일: {review_file}")
    print("평가 준비 완료")


# Discounted Cumulative Gain
def calculate_dcg(grades):

    grades = np.asarray(
        grades, dtype=np.float64
    )

    gains = np.power(2.0, grades) - 1.0

    discounts = np.log2(
        np.arange(2, len(grades) + 2)
    )

    return float(
        np.sum(gains / discounts)
    )


# 사람이 입력한 평가 점수 기반 모델 평가
def score_models(output_dir):

    review_df = pd.read_csv(
        output_dir / "review_pairs.csv",
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False
    )

    ranking_df = pd.read_csv(
        output_dir / "model_rankings.csv",
        encoding="utf-8-sig",
        dtype={
            "pair_id": str,
            "anchor_id": str
        }
    )

    if review_df["pair_id"].duplicated().any():
        raise RuntimeError("평가 유물 쌍 ID 중복")

    review_df["relevance"] = (
        review_df["relevance"].str.strip().str.upper()
    )

    allowed = {"0", "1", "2", "U", ""}

    if not review_df["relevance"].isin(allowed).all():
        raise ValueError(
            "평가 점수는 0, 1, 2, U 중 하나여야 합니다."
        )

    valid = review_df[
        review_df["relevance"].isin({"0", "1", "2"})
    ].copy()

    valid["grade"] = valid["relevance"].astype(int)

    grade_map = dict(
        zip(valid["pair_id"], valid["grade"])
    )

    # 모든 모델을 동일한 평가 집합에서 비교
    complete_anchors = []

    for anchor_id, group in review_df.groupby("anchor_id"):

        if group["pair_id"].isin(grade_map).all():
            complete_anchors.append(anchor_id)

    if not complete_anchors:
        raise RuntimeError(
            "평가가 완료된 기준 유물이 없습니다."
        )

    ideal_dcg = {}

    for anchor_id in complete_anchors:

        grades = valid.loc[
            valid["anchor_id"] == anchor_id,
            "grade"
        ].tolist()

        grades = sorted(
            grades,
            reverse=True
        )[:TOP_K]

        ideal_dcg[anchor_id] = calculate_dcg(grades)

    records = []

    for model_id, model_group in ranking_df.groupby("model_id"):

        precisions = []
        mean_relevances = []
        ndcgs = []

        for anchor_id in complete_anchors:

            selected = model_group[
                model_group["anchor_id"] == anchor_id
            ].sort_values("rank")

            if len(selected) != TOP_K:
                raise RuntimeError(
                    f"{model_id}: 검색 결과 건수 오류"
                )

            grades = [
                grade_map[pair_id]
                for pair_id in selected["pair_id"]
            ]

            precision = sum(
                grade == 2 for grade in grades
            ) / TOP_K

            mean_relevance = float(
                np.mean(grades)
            )

            dcg = calculate_dcg(grades)

            idcg = ideal_dcg[anchor_id]

            precisions.append(precision)
            mean_relevances.append(mean_relevance)

            # 관련 유물이 없는 평가 문항은 NDCG에서 제외
            if idcg > 0:
                ndcgs.append(dcg / idcg)

        records.append({
            "model_id": model_id,
            "evaluated_anchors": len(complete_anchors),
            "precision_at_2": round(
                float(np.mean(precisions)), 6
            ),
            "mean_relevance_at_2": round(
                float(np.mean(mean_relevances)), 6
            ),
            "ndcg_at_2": round(
                float(np.mean(ndcgs)), 6
            ) if ndcgs else None,
            "ndcg_valid_anchors": len(ndcgs)
        })

    scores = pd.DataFrame(records)

    scores = scores.sort_values(
        [
            "ndcg_at_2",
            "precision_at_2",
            "mean_relevance_at_2"
        ],
        ascending=False
    )

    scores.to_csv(
        output_dir / "model_scores.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 65)
    print("유물살롱 모델 평가 결과")
    print("=" * 65)

    print(
        f"평가 완료 유물 쌍: "
        f"{len(valid)}/{len(review_df)}"
    )

    print(
        f"평가 완료 기준 유물: "
        f"{len(complete_anchors)}/"
        f"{review_df['anchor_id'].nunique()}"
    )

    print()
    print(scores.to_string(index=False))

    print("\n모델 평가 결과 저장 완료")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["prepare", "score"]
    )

    parser.add_argument(
        "--target",
        type=int,
        choices=[1000, 2000, 4000],
        default=1000
    )

    parser.add_argument(
        "--anchors",
        type=int,
        default=12
    )

    args = parser.parse_args()

    output_dir = (
        RESULT_DIR
        / f"model_evaluation_{args.target}"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    if args.mode == "prepare":

        prepare_evaluation(
            args.target,
            args.anchors,
            output_dir
        )

    else:

        score_models(output_dir)


if __name__ == "__main__":
    main()