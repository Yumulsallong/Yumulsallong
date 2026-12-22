
import json
import math

from collections import Counter, defaultdict
from statistics import mean

from analyze_pilot_keywords_v2 import (
    BASE_DIR,
    load_data,
    read_csv,
    save_csv,
    sha256
)

from review_pilot_pairs_v2 import load_review


# 1. 평가 환경 설정
RESULT_DIR = BASE_DIR / "results/v2/model_evaluation"

TOP_K = 2

METRIC_FIELDS = (
    "pooled_ndcg_at_2",
    "precision_at_2",
    "strong_precision_at_2",
    "mean_relevance_at_2"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


# 2. DCG 계산
def calculate_dcg(scores):

    return sum(
        (2 ** score - 1) / math.log2(rank + 1)
        for rank, score in enumerate(scores, start=1)
    )


# 3. 개별 기준 유물의 성능 지표 계산
def calculate_metrics(scores, ideal_scores):

    require(
        len(scores) == TOP_K,
        "검색 결과 개수 불일치"
    )

    require(
        len(ideal_scores) == TOP_K,
        "이상적인 검색 결과 개수 불일치"
    )

    dcg = calculate_dcg(scores)
    idcg = calculate_dcg(ideal_scores)

    # 관련 유물이 존재하지 않는 경우 nDCG를 0으로 정의
    ndcg = dcg / idcg if idcg > 0 else 0.0

    require(
        0 <= ndcg <= 1 + 1e-10,
        "nDCG 범위 검증 실패"
    )

    return {
        "dcg_at_2": dcg,
        "idcg_at_2": idcg,
        "pooled_ndcg_at_2": min(ndcg, 1.0),
        "precision_at_2": (
            sum(score >= 1 for score in scores) / TOP_K
        ),
        "strong_precision_at_2": (
            sum(score == 2 for score in scores) / TOP_K
        ),
        "mean_relevance_at_2": mean(scores)
    }


# 4. 모델별 검색 결과 검증
def validate_rankings(
    rankings,
    reviews,
    config,
    artifact_map,
    eligible_ids
):

    model_ids = config["model_ids"]

    anchor_ids = [
        row["artifact_id"]
        for row in config["anchors"]
    ]

    require(
        config["top_k"] == TOP_K,
        "평가 Top-K 설정 불일치"
    )

    require(
        len(model_ids) == 12
        and len(set(model_ids)) == 12,
        "비교 모델 수 불일치"
    )

    require(
        len(anchor_ids) == config["anchor_count"]
        and len(set(anchor_ids)) == len(anchor_ids),
        "기준 유물 수 불일치"
    )

    require(
        all(
            anchor_id in eligible_ids
            for anchor_id in anchor_ids
        ),
        "참가 불가능한 기준 유물 발견"
    )

    require(
        len(rankings)
        == len(model_ids) * len(anchor_ids) * TOP_K,
        "전체 검색 결과 수 불일치"
    )

    review_map = {
        row["pair_id"]: row
        for row in reviews
    }

    groups = defaultdict(list)

    for row in rankings:

        model_id = row["model_id"]
        anchor_id = row["anchor_id"]
        candidate_id = row["candidate_id"]
        pair_id = row["pair_id"]

        require(
            model_id in model_ids
            and anchor_id in anchor_ids
            and candidate_id in artifact_map
            and pair_id in review_map,
            "검색 결과에 알 수 없는 ID 존재"
        )

        review = review_map[pair_id]

        require(
            pair_id == f"{anchor_id}:{candidate_id}"
            and review["anchor_id"] == anchor_id
            and review["candidate_id"] == candidate_id,
            "검색 결과와 평가 유물 쌍 불일치"
        )

        require(
            anchor_id != candidate_id,
            "자기 자신 검색 결과 발견"
        )

        require(
            artifact_map[anchor_id]["normalized_name"]
            != artifact_map[candidate_id]["normalized_name"],
            "기준 유물과 동일한 정규화 유물명 발견"
        )

        rank = int(row["rank"])
        similarity = float(row["cosine_similarity"])

        require(
            1 <= rank <= TOP_K,
            "유효하지 않은 검색 순위"
        )

        require(
            math.isfinite(similarity)
            and -1.0 <= similarity <= 1.0,
            "유효하지 않은 코사인 유사도"
        )

        groups[(model_id, anchor_id)].append({
            **row,
            "rank": rank,
            "cosine_similarity": similarity
        })

    # 모든 모델과 기준 유물 조합 검증
    for model_id in model_ids:

        for anchor_id in anchor_ids:

            group = groups[(model_id, anchor_id)]

            group.sort(
                key=lambda row: row["rank"]
            )

            require(
                len(group) == TOP_K,
                "모델별 검색 결과 수 불일치"
            )

            require(
                [row["rank"] for row in group]
                == list(range(1, TOP_K + 1)),
                "검색 순위 중복 또는 누락"
            )

            require(
                len({
                    row["candidate_id"]
                    for row in group
                }) == TOP_K,
                "중복 후보 유물 발견"
            )

            # 정규화 유물명 중복 방지 검증
            names = {
                artifact_map[
                    row["candidate_id"]
                ]["normalized_name"]

                for row in group
            }

            require(
                len(names) == TOP_K,
                "동일 정규화 유물명 중복 발견"
            )

            require(
                all(
                    group[i]["cosine_similarity"]
                    >= group[i + 1]["cosine_similarity"]

                    for i in range(len(group) - 1)
                ),
                "코사인 유사도 순위 오류"
            )

    return groups, review_map, model_ids, anchor_ids


# 5. 평가 점수 변환
def relevance_score(label, unknown_value=None):

    if label == "U":

        require(
            unknown_value is not None,
            "주 평가에 판단 유보 점수가 포함되었습니다."
        )

        return unknown_value

    return int(label)


# 6. pooled ideal ranking 생성
def build_ideal_scores(
    reviews,
    artifact_map,
    unknown_value
):

    best_by_name = {}

    for row in reviews:

        name = artifact_map[
            row["candidate_id"]
        ]["normalized_name"]

        score = relevance_score(
            row["relevance"],
            unknown_value
        )

        # 동일 정규화 유물명에서는 최고 관련성만 사용
        best_by_name[name] = max(
            best_by_name.get(name, 0),
            score
        )

    ideal_scores = sorted(
        best_by_name.values(),
        reverse=True
    )[:TOP_K]

    require(
        len(ideal_scores) == TOP_K,
        "이상적 검색 결과 생성 실패"
    )

    return ideal_scores


# 7. 평가 시나리오별 성능 계산
def evaluate_scenario(
    scenario,
    anchor_ids,
    model_ids,
    ranking_groups,
    review_map,
    pool_by_anchor,
    artifact_map,
    unknown_value=None
):

    require(
        bool(anchor_ids),
        "평가 가능한 기준 유물이 없습니다."
    )

    # 모든 모델이 동일한 이상적 검색 결과를 사용
    ideals = {
        anchor_id: build_ideal_scores(
            pool_by_anchor[anchor_id],
            artifact_map,
            unknown_value
        )

        for anchor_id in anchor_ids
    }

    anchor_metrics = []
    model_metrics = []

    for model_id in model_ids:

        current_metrics = []

        for anchor_id in anchor_ids:

            group = ranking_groups[
                (model_id, anchor_id)
            ]

            original_labels = [
                review_map[row["pair_id"]]["relevance"]
                for row in group
            ]

            scores = [
                relevance_score(label, unknown_value)
                for label in original_labels
            ]

            ideal_scores = ideals[anchor_id]

            metrics = calculate_metrics(
                scores,
                ideal_scores
            )

            record = {
                "scenario": scenario,
                "model_id": model_id,
                "anchor_id": anchor_id,
                "anchor_name": artifact_map[anchor_id]["name"],
                "anchor_material": artifact_map[anchor_id]["material"],
                "rank1_candidate_id": group[0]["candidate_id"],
                "rank2_candidate_id": group[1]["candidate_id"],
                "rank1_label": original_labels[0],
                "rank2_label": original_labels[1],
                "rank1_score": scores[0],
                "rank2_score": scores[1],
                "ideal_rank1_score": ideal_scores[0],
                "ideal_rank2_score": ideal_scores[1],
                **metrics
            }

            current_metrics.append(record)
            anchor_metrics.append(record)

        summary = {
            "scenario": scenario,
            "model_id": model_id,
            "evaluated_anchor_count": len(anchor_ids),
            "evaluated_result_count": len(anchor_ids) * TOP_K,
            "zero_ideal_anchor_count": sum(
                row["idcg_at_2"] == 0
                for row in current_metrics
            ),
            "unknown_top2_count": sum(
                row["rank1_label"] == "U"
                for row in current_metrics
            ) + sum(
                row["rank2_label"] == "U"
                for row in current_metrics
            )
        }

        # 기준 유물별 평가 지표의 매크로 평균
        for field in METRIC_FIELDS:

            summary[field] = mean(
                row[field]
                for row in current_metrics
            )

        model_metrics.append(summary)

    # 주 평가 지표 기준 내림차순 정렬
    model_metrics.sort(
        key=lambda row: (
            -row["pooled_ndcg_at_2"],
            row["model_id"]
        )
    )

    return model_metrics, anchor_metrics


# 8. 모델별 성능 출력
def print_metrics(title, records):

    print(f"\n[{title}]")

    print(
        f'{"MODEL":<8}'
        f'{"nDCG@2":>12}'
        f'{"P@2":>12}'
        f'{"Strong P@2":>14}'
        f'{"Mean Rel@2":>14}'
    )

    print("-" * 65)

    for row in records:

        print(
            f'{row["model_id"]:<8}'
            f'{row["pooled_ndcg_at_2"]:>12.6f}'
            f'{row["precision_at_2"]:>12.6f}'
            f'{row["strong_precision_at_2"]:>14.6f}'
            f'{row["mean_relevance_at_2"]:>14.6f}'
        )


# 9. 전체 평가 실행
def main():

    print("=" * 65)
    print("유물살롱 V2 유사도 모델 성능 평가")
    print("=" * 65)

    review_path, reviews, config = load_review()

    review_hash = sha256(review_path)

    ranking_path = RESULT_DIR / "model_rankings_500.csv"
    config_path = RESULT_DIR / "evaluation_config_500.json"

    rankings = read_csv(ranking_path)

    require(
        sha256(ranking_path) == config["rankings_sha256"],
        "검색 결과 해시 불일치"
    )

    labels = Counter(
        row["relevance"]
        for row in reviews
    )

    require(
        set(labels).issubset({"0", "1", "2", "U"}),
        "평가되지 않았거나 잘못된 점수 존재"
    )

    # 현재 원본 데이터와 평가 데이터 일치 검증
    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    require(
        run_id == config["run_id"]
        and len(rows) == config["target_count"]
        and len(eligible) == config["candidate_count"]
        and source_hash == config["source_data_sha256"]
        and audit_hash == config["candidate_audit_sha256"],
        "평가 데이터와 현재 분석 데이터 불일치"
    )

    artifact_map = {
        row["id"]: row
        for row in rows
    }

    eligible_ids = {
        row["id"]
        for row in eligible
    }

    (
        ranking_groups,
        review_map,
        model_ids,
        anchor_ids
    ) = validate_rankings(
        rankings,
        reviews,
        config,
        artifact_map,
        eligible_ids
    )

    print("평가 데이터 무결성 검증: PASS")
    print("비교 모델:", len(model_ids))
    print("전체 기준 유물:", len(anchor_ids))
    print("평가 유물 쌍:", len(reviews))

    print("\n[수동 평가 분포]")

    for label in ("2", "1", "0", "U"):

        print(f"{label}: {labels[label]}건")

    # 기준 유물별 통합 평가 후보 구성
    pool_by_anchor = defaultdict(list)

    for row in reviews:

        pool_by_anchor[
            row["anchor_id"]
        ].append(row)

    # U를 포함하는 기준 유물 추출
    excluded_anchors = []

    for anchor_id in anchor_ids:

        unknown_pairs = [
            row["pair_id"]
            for row in pool_by_anchor[anchor_id]
            if row["relevance"] == "U"
        ]

        if unknown_pairs:

            excluded_anchors.append({
                "anchor_id": anchor_id,
                "anchor_name": artifact_map[anchor_id]["name"],
                "unknown_pair_count": len(unknown_pairs),
                "unknown_pair_ids": unknown_pairs
            })

    excluded_ids = {
        row["anchor_id"]
        for row in excluded_anchors
    }

    common_anchor_ids = [
        anchor_id
        for anchor_id in anchor_ids
        if anchor_id not in excluded_ids
    ]

    require(
        bool(common_anchor_ids),
        "모든 기준 유물에 판단 유보 점수가 포함되어 있습니다."
    )

    print("\n[주 평가 기준 유물]")
    print("전체 기준 유물:", len(anchor_ids))
    print("판단 유보로 제외:", len(excluded_ids))
    print("공통 유효 기준 유물:", len(common_anchor_ids))

    for row in excluded_anchors:

        print(
            f'제외: {row["anchor_name"]} '
            f'(U={row["unknown_pair_count"]}건)'
        )

    # 10. 주 평가
    primary_metrics, primary_details = evaluate_scenario(
        scenario="COMMON_COMPLETE",
        anchor_ids=common_anchor_ids,
        model_ids=model_ids,
        ranking_groups=ranking_groups,
        review_map=review_map,
        pool_by_anchor=pool_by_anchor,
        artifact_map=artifact_map
    )

    # 11. 민감도 분석 A: U를 0점으로 가정
    lower_metrics, lower_details = evaluate_scenario(
        scenario="U_AS_0",
        anchor_ids=anchor_ids,
        model_ids=model_ids,
        ranking_groups=ranking_groups,
        review_map=review_map,
        pool_by_anchor=pool_by_anchor,
        artifact_map=artifact_map,
        unknown_value=0
    )

    # 12. 민감도 분석 B: U를 2점으로 가정
    upper_metrics, upper_details = evaluate_scenario(
        scenario="U_AS_2",
        anchor_ids=anchor_ids,
        model_ids=model_ids,
        ranking_groups=ranking_groups,
        review_map=review_map,
        pool_by_anchor=pool_by_anchor,
        artifact_map=artifact_map,
        unknown_value=2
    )

    sensitivity_metrics = (
        lower_metrics + upper_metrics
    )

    all_details = (
        primary_details
        + lower_details
        + upper_details
    )

    # 모든 모델에서 동일한 기준 유물이 사용됐는지 확인
    require(
        len(primary_metrics) == len(model_ids)
        and len(primary_details)
        == len(model_ids) * len(common_anchor_ids)
        and len(sensitivity_metrics)
        == len(model_ids) * 2
        and len(all_details)
        == len(model_ids) * (
            len(common_anchor_ids) + 2 * len(anchor_ids)
        )
        and all(
            row["unknown_top2_count"] == 0
            for row in primary_metrics
        ),
        "최종 평가 데이터 검증 실패"
    )

    # 평가 도중 수동 채점 파일 변경 방지
    require(
        sha256(review_path) == review_hash,
        "평가 도중 수동 채점 파일 변경 감지"
    )

    # 13. 평가 결과 저장
    metrics_path = (
        RESULT_DIR / "model_evaluation_metrics_500.csv"
    )

    sensitivity_path = (
        RESULT_DIR / "model_evaluation_sensitivity_500.csv"
    )

    details_path = (
        RESULT_DIR / "model_evaluation_anchor_metrics_500.csv"
    )

    summary_path = (
        RESULT_DIR / "model_evaluation_summary_500.json"
    )

    save_csv(
        metrics_path,
        primary_metrics,
        list(primary_metrics[0])
    )

    save_csv(
        sensitivity_path,
        sensitivity_metrics,
        list(sensitivity_metrics[0])
    )

    save_csv(
        details_path,
        all_details,
        list(all_details[0])
    )

    # 14. 평가 재현성 및 분석 요약 저장
    summary = {
        "run_id": run_id,
        "target_count": len(rows),
        "candidate_count": len(eligible),
        "source_data_sha256": source_hash,
        "candidate_audit_sha256": audit_hash,
        "evaluation_config_sha256": sha256(config_path),
        "rankings_sha256": sha256(ranking_path),
        "review_sha256": review_hash,
        "review_metadata_sha256": config["review_metadata_sha256"],
        "model_count": len(model_ids),
        "model_ids": model_ids,
        "matrix_hashes": config["matrix_hashes"],
        "top_k": TOP_K,
        "review_pair_count": len(reviews),
        "label_counts": {
            label: labels[label]
            for label in ("0", "1", "2", "U")
        },
        "total_anchor_count": len(anchor_ids),
        "common_anchor_count": len(common_anchor_ids),
        "common_anchor_ids": common_anchor_ids,
        "excluded_anchor_count": len(excluded_ids),
        "excluded_anchors": excluded_anchors,
        "primary_metric": "pooled_ndcg_at_2",
        "gain_function": "2 ** relevance - 1",
        "discount_function": "log2(rank + 1)",
        "precision_relevance_threshold": 1,
        "strong_precision_relevance_threshold": 2,
        "zero_idcg_policy": "return 0",
        "ideal_ranking_policy": (
            "pooled candidates; maximum relevance "
            "per normalized artifact name"
        ),
        "aggregation": "macro average over anchors",
        "unknown_policy": {
            "primary": (
                "exclude every anchor containing U "
                "from all models"
            ),
            "sensitivity": [
                "U_AS_0",
                "U_AS_2"
            ]
        },
        "primary_metrics": primary_metrics,
        "sensitivity_metrics": sensitivity_metrics,
        "output_sha256": {
            metrics_path.name: sha256(metrics_path),
            sensitivity_path.name: sha256(sensitivity_path),
            details_path.name: sha256(details_path)
        },
        "overall_passed": True
    }

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    # 15. 최종 평가 결과 출력
    print_metrics(
        "주 평가 결과: 공통 유효 기준 유물",
        primary_metrics
    )

    print_metrics(
        "민감도 분석: U = 0",
        lower_metrics
    )

    print_metrics(
        "민감도 분석: U = 2",
        upper_metrics
    )

    print("\n" + "=" * 65)
    print("유사도 모델 성능 평가 결과")
    print("=" * 65)

    print("전체 비교 모델:", len(model_ids))
    print("전체 기준 유물:", len(anchor_ids))
    print("주 평가 기준 유물:", len(common_anchor_ids))
    print("판단 유보로 제외:", len(excluded_ids))

    print("\n[파일 저장 완료]")
    print(metrics_path.name)
    print(sensitivity_path.name)
    print(details_path.name)
    print(summary_path.name)

    print("\n최종 모델 성능 평가 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
