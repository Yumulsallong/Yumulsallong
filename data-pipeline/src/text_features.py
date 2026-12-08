from analyze_keywords import tokenize


# 토큰 내부 문자 N-gram 추출
def extract_char_ngrams(text, min_n=1, max_n=4):

    tokens = tokenize(text)

    features = []

    for token in tokens:

        for n in range(min_n, max_n + 1):

            for index in range(len(token) - n + 1):

                features.append(
                    token[index:index + n]
                )

    return features