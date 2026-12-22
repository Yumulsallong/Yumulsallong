
import argparse
import os
import tempfile

from collections import Counter
from pathlib import Path

from analyze_pilot_keywords_v2 import (
    BASE_DIR,
    read_json,
    read_csv,
    save_csv,
    sha256
)

from prepare_pilot_evaluation_v2 import (
    review_metadata_hash
)


# 1. 평가 환경 설정
RESULT_DIR = BASE_DIR / "results/v2/model_evaluation"

LABELS = ("0", "1", "2", "U")


def require(condition, message):

    if not condition:
        raise ValueError(message)


# 2. 평가 데이터 로드 및 무결성 검증
def load_review():

    config = read_json(
        RESULT_DIR / "evaluation_config_500.json"
    )

    ranking_path = RESULT_DIR / "model_rankings_500.csv"
    review_path = RESULT_DIR / "review_pairs_500.csv"

    require(
        config["overall_passed"],
        "평가 데이터 생성 검증 실패"
    )

    require(
        sha256(ranking_path) == config["rankings_sha256"],
        "모델 검색 결과 변경 감지"
    )

    rankings = read_csv(ranking_path)
    reviews = read_csv(review_path)

    # 평가 대상 건수 및 유물 ID 검증
    require(
        len(reviews) == config["review_pair_count"]
        and len(rankings) == config["ranking_count"]
        and len({
            r["pair_id"] for r in reviews
        }) == len(reviews)
        and {
            r["pair_id"] for r in reviews
        } == {
            r["pair_id"] for r in rankings
        }
        and len({
            r["anchor_id"] for r in reviews
        }) == config["anchor_count"]
        and all(
            r["pair_id"] == f'{r["anchor_id"]}:{r["candidate_id"]}'
            for r in reviews
        ),
        "평가 쌍 건수 또는 ID 불일치"
    )

    # 점수 및 판정 근거를 제외한 원본 정보 검증
    require(
        review_metadata_hash(reviews)
        == config["review_metadata_sha256"],
        "평가용 유물 정보 변경 감지"
    )

    # 기존 입력 점수 검증
    for row in reviews:

        require(
            row["relevance"] in ("", *LABELS),
            f'잘못된 점수: {row["pair_id"]} / {row["relevance"]}'
        )

    return review_path, reviews, config


# 3. 평가 진행 상황 안전하게 저장
def save_progress(
    path,
    reviews,
    config,
    previous_hash
):

    require(
        review_metadata_hash(reviews)
        == config["review_metadata_sha256"],
        "원본 유물 정보가 변경되었습니다."
    )

    # 외부 프로그램의 파일 변경 여부 검사
    require(
        sha256(path) == previous_hash,
        "외부 파일 변경이 감지되었습니다. 다시 실행해 주세요."
    )

    # 원본 파일을 바로 덮어쓰지 않고 임시 파일 생성
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=".review_",
        suffix=".csv",
        delete=False
    ) as temporary:

        temp_path = Path(temporary.name)

    try:

        save_csv(
            temp_path,
            reviews,
            list(reviews[0])
        )

        saved = read_csv(temp_path)

        # 저장 결과 검증
        require(
            saved == reviews,
            "저장 결과 검증 실패"
        )

        require(
            sha256(path) == previous_hash,
            "외부 파일 변경이 감지되었습니다."
        )

        # 정상적으로 저장된 경우에만 원본 교체
        os.replace(temp_path, path)

    finally:

        temp_path.unlink(missing_ok=True)

    return sha256(path)


# 4. 유물 정보 출력
def show_artifact(row, prefix, title):

    print(f"\n[{title}]")
    print("유물명:", row[f"{prefix}_name"])
    print("시대:", row[f"{prefix}_era"] or "(미상)")
    print("재질:", row[f"{prefix}_material"] or "(미상)")
    print("용도:", row[f"{prefix}_purpose"] or "(미상)")
    print("설명:", row[f"{prefix}_description"] or "(없음)")


# 5. 평가 진행 상황 및 점수 분포 출력
def show_summary(reviews):

    counts = Counter(
        r["relevance"]
        for r in reviews
    )

    completed = sum(
        counts[label]
        for label in LABELS
    )

    pending = counts[""]

    print("\n" + "=" * 65)
    print("수동 유사도 평가 현황")
    print("=" * 65)

    print(f"평가 입력 완료: {completed}/{len(reviews)}")

    print(
        f"완료율: "
        f"{completed / len(reviews) * 100:.2f}%"
    )

    print("2점:", counts["2"])
    print("1점:", counts["1"])
    print("0점:", counts["0"])
    print("U:", counts["U"])
    print("미평가:", pending)

    print(
        "유효 점수(0/1/2):",
        completed - counts["U"]
    )

    print("평가 파일 무결성: PASS")

    print(
        "평가 입력 상태:",
        "COMPLETE" if pending == 0 else "PENDING"
    )

    print("=" * 65)


# 6. 수동 평가 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check",
        action="store_true"
    )

    parser.add_argument(
        "--limit",
        type=int
    )

    parser.add_argument(
        "--reason",
        action="store_true"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:

        parser.error(
            "--limit은 양수여야 합니다."
        )

    path, reviews, config = load_review()

    # 현재 진행 상황만 확인
    if args.check:

        show_summary(reviews)

        return

    previous_hash = sha256(path)

    # 아직 점수를 입력하지 않은 유물 쌍만 선택
    pending = [
        r for r in reviews
        if r["relevance"] == ""
    ]

    completed = len(reviews) - len(pending)

    print("=" * 65)
    print("유물살롱 V2 블라인드 수동 유사도 평가")
    print("=" * 65)

    print("2: 높은 관련성")
    print("1: 부분적 관련성")
    print("0: 관련성 없음")
    print("U: 판단 유보")
    print("q: 저장된 평가를 유지하고 종료")

    reviewed_now = 0

    try:

        for row in pending:

            if (
                args.limit is not None
                and reviewed_now >= args.limit
            ):
                break

            print("\n" + "-" * 65)

            print(
                f"[평가 {completed + 1}/{len(reviews)}]"
            )

            show_artifact(
                row,
                "anchor",
                "기준 유물"
            )

            show_artifact(
                row,
                "candidate",
                "비교 유물"
            )

            # 평가 점수 입력
            while True:

                label = input(
                    "\n점수 [0/1/2/U/q]: "
                ).strip().upper()

                if label == "Q":
                    break

                if label in LABELS:
                    break

                print(
                    "0, 1, 2, U 또는 q를 입력해 주세요."
                )

            # 평가 종료
            if label == "Q":
                break

            reason = ""

            # 요청한 경우 또는 판단 유보 시 근거 입력
            if args.reason or label == "U":

                reason = input(
                    "판정 근거 (선택, Enter로 건너뛰기): "
                ).strip()

            row["relevance"] = label
            row["reason"] = reason

            # 한 건을 평가할 때마다 자동 저장
            previous_hash = save_progress(
                path,
                reviews,
                config,
                previous_hash
            )

            completed += 1
            reviewed_now += 1

            print(
                f"저장 완료: {completed}/{len(reviews)}"
            )

    except (KeyboardInterrupt, EOFError):

        print(
            "\n입력을 중단했습니다. 이전 저장분은 유지됩니다."
        )

    # 실제 저장된 파일을 다시 읽어 최종 검증
    _, saved_reviews, _ = load_review()

    show_summary(saved_reviews)


if __name__ == "__main__":

    main()
