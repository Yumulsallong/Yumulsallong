import argparse
import json
import re

from collections import Counter
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "results"

NGRAM_SIZES = (2, 3, 4)

# 한글, 한자, 영문, 숫자 등 연속된 문자 추출
TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


# 전처리 데이터 불러오기
def load_artifacts(target):

    path = (
        PROCESSED_DIR
        / f"artifacts_{target}_processed.jsonl"
    )

    with path.open("r", encoding="utf-8") as file:

        artifacts = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    ids = [item["id"] for item in artifacts]

    if len(artifacts) != target:
        raise RuntimeError("전처리 데이터 건수 불일치")

    if len(set(ids)) != target:
        raise RuntimeError("유물 ID 중복")

    return [
        item for item in artifacts
        if item["analysis_eligible"]
    ]


# 단어 기반 토큰화
def tokenize(text):

    return TOKEN_PATTERN.findall(text.casefold())


# 문자 N-gram 생성
def create_ngrams(text, n):

    tokens = tokenize(text)

    ngrams = []

    for token in tokens:

        for index in range(len(token) - n + 1):

            ngrams.append(
                token[index:index + n]
            )

    return ngrams


# 전체 등장 빈도 및 문서 빈도 분석
def calculate_frequency(names, unique_names, extractor):

    term_frequency = Counter()
    document_frequency = Counter()
    unique_name_frequency = Counter()

    # 전체 유물 기준 분석
    for name in names:

        terms = extractor(name)

        term_frequency.update(terms)

        document_frequency.update(set(terms))

    # 고유 유물명 기준 분석
    for name in unique_names:

        terms = extractor(name)

        unique_name_frequency.update(set(terms))

    records = []

    for term, tf in term_frequency.items():

        df = document_frequency[term]
        unique_df = unique_name_frequency[term]

        records.append({
            "term": term,
            "tf": tf,
            "df": df,
            "unique_name_df": unique_df,
            "df_ratio": round(
                df / len(names) * 100, 4
            ),
            "unique_name_df_ratio": round(
                unique_df / len(unique_names) * 100, 4
            )
        })

    columns = [
        "term",
        "tf",
        "df",
        "unique_name_df",
        "df_ratio",
        "unique_name_df_ratio"
    ]

    result = pd.DataFrame(records, columns=columns)

    return result.sort_values(
        ["df", "unique_name_df", "term"],
        ascending=[False, False, True]
    ).reset_index(drop=True)


# N-gram 범위별 분석
def analyze_ngrams(names, unique_names):

    frames = []

    for n in NGRAM_SIZES:

        result = calculate_frequency(
            names,
            unique_names,
            lambda text: create_ngrams(text, n)
        )

        result.insert(0, "ngram_size", n)

        frames.append(result)

    return pd.concat(
        frames,
        ignore_index=True
    )


# 빈도 분석 결과 검증
def validate_frequency(df, total_names, unique_names):

    return bool(
        (df["tf"] >= df["df"]).all()
        and (df["df"] >= df["unique_name_df"]).all()
        and (df["df"] <= total_names).all()
        and (df["unique_name_df"] <= unique_names).all()
        and df["df_ratio"].between(0, 100).all()
        and df["unique_name_df_ratio"].between(0, 100).all()
    )


# 메인 실행
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--target",
        type=int,
        choices=[1000, 2000, 4000],
        default=1000
    )

    args = parser.parse_args()

    target = args.target

    artifacts = load_artifacts(target)

    names = [
        item["normalized_name"]
        for item in artifacts
    ]

    unique_names = sorted(set(names))

    if not names or not all(names):
        raise RuntimeError("유효하지 않은 유물명 존재")

    # 1. 단어 토큰 빈도 분석
    token_df = calculate_frequency(
        names,
        unique_names,
        tokenize
    )

    # 2. 문자 N-gram 빈도 분석
    ngram_df = analyze_ngrams(
        names,
        unique_names
    )

    # 3. 토큰화 품질 확인
    empty_token_count = sum(
        not tokenize(name)
        for name in names
    )

    single_character_count = sum(
        len(name.strip()) == 1
        for name in names
    )

    # 4. 빈도 분석 결과 검증
    token_passed = validate_frequency(
        token_df,
        len(names),
        len(unique_names)
    )

    ngram_passed = validate_frequency(
        ngram_df,
        len(names),
        len(unique_names)
    )

    ngram_counts = {
        str(n): int(
            ngram_df["ngram_size"].eq(n).sum()
        )
        for n in NGRAM_SIZES
    }

    summary = {
        "target_count": target,
        "actual_count": len(names),
        "unique_name_count": len(unique_names),
        "total_token_count": int(token_df["tf"].sum()),
        "unique_token_count": len(token_df),
        "empty_token_count": empty_token_count,
        "single_character_name_count": single_character_count,
        "ngram_counts": ngram_counts,
        "token_validation_passed": token_passed,
        "ngram_validation_passed": ngram_passed,
        "overall_passed": token_passed and ngram_passed
    }

    print("=" * 65)
    print("유물살롱 유물명 키워드 빈도 분석")
    print("=" * 65)

    print("\n[기본 분석 결과]")

    for key, value in summary.items():
        print(f"{key}: {value}")

    # 5. 상위 단어 토큰 출력
    print("\n[전체 유물 기준 상위 20개 토큰]")

    print(
        token_df.head(20).to_string(index=False)
    )

    print("\n[고유 유물명 기준 상위 20개 토큰]")

    unique_ranked = token_df.sort_values(
        ["unique_name_df", "df", "term"],
        ascending=[False, False, True]
    )

    print(
        unique_ranked.head(20).to_string(index=False)
    )

    # 6. N-gram 분석 결과 출력
    for n in NGRAM_SIZES:

        print(f"\n[상위 15개 {n}-gram]")

        result = ngram_df[
            ngram_df["ngram_size"] == n
        ]

        print(
            result.head(15).to_string(index=False)
        )

    # 7. 분석 결과 저장
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    token_file = (
        RESULT_DIR
        / f"name_token_frequency_{target}.csv"
    )

    ngram_file = (
        RESULT_DIR
        / f"name_ngram_frequency_{target}.csv"
    )

    summary_file = (
        RESULT_DIR
        / f"keyword_analysis_summary_{target}.json"
    )

    token_df.to_csv(
        token_file,
        index=False,
        encoding="utf-8-sig"
    )

    ngram_df.to_csv(
        ngram_file,
        index=False,
        encoding="utf-8-sig"
    )

    with summary_file.open("w", encoding="utf-8") as file:

        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)

    print(f"파일 저장 완료: {token_file.name}")
    print(f"파일 저장 완료: {ngram_file.name}")
    print(f"파일 저장 완료: {summary_file.name}")

    print(
        "최종 키워드 분석 검증:",
        "PASS" if summary["overall_passed"] else "FAIL"
    )

    print("=" * 65)

    return 0 if summary["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())