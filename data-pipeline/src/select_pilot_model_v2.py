
import json
import math

from statistics import mean
from collections import defaultdict

from analyze_pilot_keywords_v2 import (
    BASE_DIR,
    load_data,
    read_json,
    read_csv,
    save_csv,
    sha256
)


# 1. 설정
RESULT_DIR = BASE_DIR / "results/v2/model_evaluation"

PRIMARY_METRIC = "pooled_ndcg_at_2"

SCENARIOS = (
    "COMMON_COMPLETE",
    "U_AS_0",
    "U_AS_2"
)

TOLERANCE = 1e-12


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 평가 결과 및 해시 검증
def load_evaluation():

    summary_path = (
        RESULT_DIR / "model_evaluation_summary_500.json"
    )

    summary = read_json(summary_path)

    config_path = (
        RESULT_DIR / "evaluation_config_500.json"
    )

    config = read_json(config_path)

    require(
        summary["overall_passed"]
        and config["overall_passed"],
        "이전 모델 평가 검증 실패"
    )

    require(
        summary["primary_metric"] == PRIMARY_METRIC,
        "주 평가 지표 불일치"
    )

    require(
        sha256(config_path)
        == summary["evaluation_config_sha256"],
        "평가 설정 변경 감지"
    )

    require(
        sha256(RESULT_DIR / "review_pairs_500.csv")
        == summary["review_sha256"],
        "수동 평가 결과 변경 감지"
    )

    require(
        sha256(RESULT_DIR / "model_rankings_500.csv")
        == summary["rankings_sha256"],
        "검색 결과 변경 감지"
    )

    # 성능 평가 결과 파일 검증
    for filename, expected_hash in summary[
        "output_sha256"
    ].items():

        require(
            sha256(RESULT_DIR / filename)
            == expected_hash,
            f"평가 결과 변경 감지: {filename}"
        )

    require(
        summary["run_id"] == config["run_id"]
        and summary["source_data_sha256"]
        == config["source_data_sha256"]
        and summary["candidate_audit_sha256"]
        == config["candidate_audit_sha256"]
        and summary["matrix_hashes"]
        == config["matrix_hashes"],
        "평가 결과와 평가 설정 불일치"
    )

    return summary_path, summary, config


# 3. 시나리오별 성능 및 순위 계산
def build_comparison(summary):

    model_ids = summary["model_ids"]

    require(
        len(model_ids) == 12
        and len(set(model_ids)) == 12,
        "비교 모델 수 불일치"
    )

    all_metrics = (
        summary["primary_metrics"]
        + summary["sensitivity_metrics"]
    )

    metrics_map = {}

    for row in all_metrics:

        key = (
            row["scenario"],
            row["model_id"]
        )

        require(
            key not in metrics_map,
            "중복 모델 평가 결과 발견"
        )

        value = float(row[PRIMARY_METRIC])

        require(
            math.isfinite(value)
            and 0 <= value <= 1,
            "평가 지표 범위 오류"
        )

        metrics_map[key] = row

    expected_keys = {
        (scenario, model_id)
        for scenario in SCENARIOS
        for model_id in model_ids
    }

    require(
        set(metrics_map) == expected_keys,
        "시나리오별 평가 결과 누락 또는 불일치"
    )

    def get_score(scenario, model_id):

        return metrics_map[
            (scenario, model_id)
        ][PRIMARY_METRIC]

    def get_rank(scenario, model_id):

        score = get_score(
            scenario, model_id
        )

        # 동일 점수는 공동 순위
        return 1 + sum(
            get_score(scenario, other)
            > score + TOLERANCE

            for other in model_ids
        )

    comparison = []

    for model_id in model_ids:

        primary = metrics_map[
            ("COMMON_COMPLETE", model_id)
        ]

        records = {
            "model_id": model_id,
            "primary_rank": get_rank(
                "COMMON_COMPLETE", model_id
            ),
            "primary_ndcg_at_2": get_score(
                "COMMON_COMPLETE", model_id
            ),
            "precision_at_2": primary["precision_at_2"],
            "strong_precision_at_2": primary["strong_precision_at_2"],
            "mean_relevance_at_2": primary["mean_relevance_at_2"],
            "u_as_0_rank": get_rank(
                "U_AS_0", model_id
            ),
            "u_as_0_ndcg_at_2": get_score(
                "U_AS_0", model_id
            ),
            "u_as_2_rank": get_rank(
                "U_AS_2", model_id
            ),
            "u_as_2_ndcg_at_2": get_score(
                "U_AS_2", model_id
            )
        }

        comparison.append(records)

    comparison.sort(
        key=lambda row: (
            -row["primary_ndcg_at_2"],
            row["model_id"]
        )
    )

    return comparison


# 4. Leave-One-Anchor-Out 분석
def analyze_leave_one_out(
    summary,
    comparison,
    selected_model
):

    details = read_csv(
        RESULT_DIR / "model_evaluation_anchor_metrics_500.csv"
    )

    model_ids = summary["model_ids"]

    anchor_ids = summary["common_anchor_ids"]

    require(
        len(anchor_ids) >= 2,
        "Leave-One-Anchor-Out 분석 기준 유물 부족"
    )

    score_map = {}

    for row in details:

        if row["scenario"] != "COMMON_COMPLETE":
            continue

        key = (
            row["model_id"],
            row["anchor_id"]
        )

        require(
            key not in score_map,
            "기준 유물별 평가 결과 중복"
        )

        value = float(row[PRIMARY_METRIC])

        require(
            math.isfinite(value)
            and 0 <= value <= 1,
            "기준 유물별 평가 점수 오류"
        )

        score_map[key] = {
            "score": value,
            "anchor_name": row["anchor_name"]
        }

    expected_keys = {
        (model_id, anchor_id)
        for model_id in model_ids
        for anchor_id in anchor_ids
    }

    require(
        set(score_map) == expected_keys,
        "기준 유물별 평가 결과 불일치"
    )

    # 세부 평가 점수와 기존 평균 일치 검증
    comparison_map = {
        row["model_id"]: row
        for row in comparison
    }

    for model_id in model_ids:

        original_mean = mean(
            score_map[(model_id, anchor_id)]["score"]
            for anchor_id in anchor_ids
        )

        require(
            math.isclose(
                original_mean,
                comparison_map[model_id][
                    "primary_ndcg_at_2"
                ],
                rel_tol=0,
                abs_tol=TOLERANCE
            ),
            "기준 유물별 평균과 주 평가 점수 불일치"
        )

    results = []

    # 기준 유물을 하나씩 제외
    for excluded_id in anchor_ids:

        remaining = [
            anchor_id
            for anchor_id in anchor_ids
            if anchor_id != excluded_id
        ]

        scores = {
            model_id: mean(
                score_map[
                    (model_id, anchor_id)
                ]["score"]

                for anchor_id in remaining
            )

            for model_id in model_ids
        }

        best_score = max(scores.values())

        winners = sorted(
            model_id
            for model_id, score in scores.items()
            if abs(score - best_score) <= TOLERANCE
        )

        selected_score = scores[selected_model]

        selected_rank = 1 + sum(
            score > selected_score + TOLERANCE
            for score in scores.values()
        )

        results.append({
            "excluded_anchor_id": excluded_id,
            "excluded_anchor_name": score_map[
                (selected_model, excluded_id)
            ]["anchor_name"],
            "remaining_anchor_count": len(remaining),
            "winner_models": ";".join(winners),
            "winner_ndcg_at_2": best_score,
            "selected_model": selected_model,
            "selected_model_ndcg_at_2": selected_score,
            "selected_model_rank": selected_rank,
            "selected_is_top1": selected_model in winners
        })

    return results


# 5. 최종 선정 모델의 벡터 행렬 검증
def validate_selected_matrix(
    selected_model,
    summary,
    config
):

    # 모델 유형별 메타데이터 설정
    if selected_model.startswith("E_"):

        folder = "embeddings"
        validation_file = "embedding_validation_500.json"
        experiment_key = "experiments"
        family = "semantic_embedding"

    elif selected_model.startswith("W"):

        folder = "weighted"
        validation_file = "weighted_embedding_validation_500.json"
        experiment_key = "weighted_experiments"
        family = "weighted_embedding"

    else:

        folder = "tfidf"
        validation_file = "tfidf_validation_500.json"
        experiment_key = "experiments"
        family = "tfidf"

    validation_path = (
        BASE_DIR / "results/v2"
        / folder / validation_file
    )

    report = read_json(validation_path)

    require(
        report["overall_passed"]
        and report["run_id"] == summary["run_id"]
        and report["source_data_sha256"]
        == summary["source_data_sha256"]
        and report["candidate_audit_sha256"]
        == summary["candidate_audit_sha256"]
        and report["artifact_index_sha256"]
        == config["artifact_index_sha256"],
        "선정 모델의 벡터화 결과 불일치"
    )

    experiments = {
        row["experiment_id"]: row
        for row in report[experiment_key]
    }

    require(
        selected_model in experiments,
        "선정 모델의 실험 정보 없음"
    )

    experiment = experiments[selected_model]

    if family == "tfidf":

        require(
            experiment["comparison_eligible"]
            and experiment["structural_passed"],
            "선정 TF-IDF 모델 검증 실패"
        )

        matrix_hash = report["artifact_hashes"][
            selected_model
        ]["matrix_sha256"]

        dimension = experiment["feature_count"]

    else:

        require(
            experiment["passed"],
            "선정 임베딩 모델 검증 실패"
        )

        matrix_hash = report["matrix_hashes"][
            selected_model
        ]

        dimension = experiment.get(
            "embedding_dimension",
            experiment.get("dimension")
        )

    require(
        matrix_hash == config["matrix_hashes"][selected_model]
        and matrix_hash == summary["matrix_hashes"][selected_model],
        "선정 모델 행렬 해시 불일치"
    )

    matrix_dir = (
        BASE_DIR
        / "data/processed/v2"
        / summary["run_id"]
        / f"{folder}_500"
    )

    matrix_path = (
        matrix_dir / experiment["matrix_file"]
    )

    index_path = (
        matrix_dir / "artifact_index.csv"
    )

    require(
        sha256(matrix_path) == matrix_hash,
        "선정 벡터 행렬 변경 감지"
    )

    require(
        sha256(index_path)
        == config["artifact_index_sha256"],
        "선정 모델 인덱스 변경 감지"
    )

    require(
        isinstance(dimension, int)
        and dimension > 0,
        "선정 모델 차원 정보 오류"
    )

    return {
        "model_family": family,
        "embedding_model_name": report.get("model_name"),
        "resolved_revision": report.get("resolved_revision"),
        "text_field": experiment.get("text_field"),
        "matrix_dimension": dimension,
        "matrix_path": str(
            matrix_path.relative_to(BASE_DIR)
        ),
        "matrix_sha256": matrix_hash,
        "artifact_index_path": str(
            index_path.relative_to(BASE_DIR)
        ),
        "artifact_index_sha256": config["artifact_index_sha256"],
        "vectorization_validation_sha256": sha256(
            validation_path
        )
    }


# 6. 최종 모델 선정
def main():

    print("=" * 65)
    print("유물살롱 V2 최적 유사도 모델 선정")
    print("=" * 65)

    (
        summary_path,
        summary,
        config
    ) = load_evaluation()

    # 현재 분석 데이터와 평가 데이터 검증
    (
        run_id,
        rows,
        eligible,
        source_hash,
        audit_hash
    ) = load_data()

    require(
        run_id == summary["run_id"]
        and len(rows) == summary["target_count"]
        and len(eligible) == summary["candidate_count"]
        and source_hash == summary["source_data_sha256"]
        and audit_hash == summary["candidate_audit_sha256"],
        "현재 분석 데이터와 모델 평가 데이터 불일치"
    )

    comparison = build_comparison(summary)

    # 사전에 정의한 주 평가 지표 기준 최적 모델 선정
    top_models = [
        row
        for row in comparison
        if row["primary_rank"] == 1
    ]

    require(
        len(top_models) == 1,
        "공동 1위 발생: 추가 모델 선정 기준이 필요합니다."
    )

    selected = top_models[0]

    selected_model = selected["model_id"]

    runner_up = comparison[1]

    score_gap = (
        selected["primary_ndcg_at_2"]
        - runner_up["primary_ndcg_at_2"]
    )

    for row in comparison:

        row["selected"] = (
            row["model_id"] == selected_model
        )

    # 7. Leave-One-Anchor-Out 안정성 분석
    loo_results = analyze_leave_one_out(
        summary,
        comparison,
        selected_model
    )

    loo_top1_count = sum(
        row["selected_is_top1"]
        for row in loo_results
    )

    loo_ranks = [
        row["selected_model_rank"]
        for row in loo_results
    ]

    loo_scores = [
        row["selected_model_ndcg_at_2"]
        for row in loo_results
    ]

    # 8. 선정 모델 원본 행렬 검증
    matrix_info = validate_selected_matrix(
        selected_model,
        summary,
        config
    )

    # 9. 선정 결과 저장
    comparison_path = (
        RESULT_DIR / "model_selection_comparison_500.csv"
    )

    loo_path = (
        RESULT_DIR / "model_selection_loo_500.csv"
    )

    selection_path = (
        RESULT_DIR / "model_selection_500.json"
    )

    save_csv(
        comparison_path,
        comparison,
        list(comparison[0])
    )

    save_csv(
        loo_path,
        loo_results,
        list(loo_results[0])
    )

    selection = {
        "run_id": run_id,
        "target_count": len(rows),
        "candidate_count": len(eligible),
        "source_data_sha256": source_hash,
        "candidate_audit_sha256": audit_hash,
        "evaluation_summary_sha256": sha256(summary_path),
        "evaluation_config_sha256": summary["evaluation_config_sha256"],
        "review_sha256": summary["review_sha256"],
        "selection_metric": PRIMARY_METRIC,
        "selection_rule": (
            "highest primary pooled nDCG@2"
        ),
        "selected_model_id": selected_model,
        "selected_model_metrics": selected,
        "runner_up_model_id": runner_up["model_id"],
        "primary_score_gap": score_gap,
        "common_anchor_count": summary["common_anchor_count"],
        "excluded_anchor_count": summary["excluded_anchor_count"],
        "review_pair_count": summary["review_pair_count"],
        "leave_one_anchor_out": {
            "experiment_count": len(loo_results),
            "top1_count": loo_top1_count,
            "top1_ratio": (
                loo_top1_count / len(loo_results)
            ),
            "best_rank": min(loo_ranks),
            "worst_rank": max(loo_ranks),
            "min_ndcg_at_2": min(loo_scores),
            "max_ndcg_at_2": max(loo_scores),
            "average_ndcg_at_2": mean(loo_scores)
        },
        **matrix_info,
        "selection_scope": "pilot evaluation",
        "output_sha256": {
            comparison_path.name: sha256(comparison_path),
            loo_path.name: sha256(loo_path)
        },
        "overall_passed": True
    }

    selection_path.write_text(
        json.dumps(
            selection,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    # 10. 최종 선정 결과 출력
    print("평가 결과 무결성 검증: PASS")
    print("비교 모델:", len(comparison))
    print("주 평가 기준 유물:", summary["common_anchor_count"])

    print("\n[최종 모델 선정 결과]")

    print("선정 모델:", selected_model)

    print(
        "nDCG@2:",
        f'{selected["primary_ndcg_at_2"]:.6f}'
    )

    print(
        "차순위 모델:",
        runner_up["model_id"]
    )

    print(
        "차순위와 성능 차이:",
        f"{score_gap:.6f}"
    )

    print("\n[민감도 분석 결과]")

    print("주 평가 순위:", selected["primary_rank"])
    print("U=0 순위:", selected["u_as_0_rank"])
    print("U=2 순위:", selected["u_as_2_rank"])

    print("\n[Leave-One-Anchor-Out 분석]")

    for row in loo_results:

        print(
            f'제외: {row["excluded_anchor_name"]} / '
            f'선정 모델 순위: {row["selected_model_rank"]} / '
            f'nDCG@2: {row["selected_model_ndcg_at_2"]:.6f}'
        )

    print(
        f"1위 유지: "
        f"{loo_top1_count}/{len(loo_results)}"
    )

    print("최고 순위:", min(loo_ranks))
    print("최저 순위:", max(loo_ranks))

    print("\n[선정 모델 정보]")

    print("모델 유형:", matrix_info["model_family"])
    print("텍스트 필드:", matrix_info["text_field"])
    print("임베딩 모델:", matrix_info["embedding_model_name"])
    print("벡터 차원:", matrix_info["matrix_dimension"])
    print("행렬 해시 검증: PASS")
    print("인덱스 해시 검증: PASS")

    print("\n[파일 저장 완료]")

    print(comparison_path.name)
    print(loo_path.name)
    print(selection_path.name)

    print("\n최종 유사도 모델 선정 검증: PASS")
    print("=" * 65)


if __name__ == "__main__":

    main()
