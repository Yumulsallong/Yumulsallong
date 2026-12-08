import unittest

from src.filter_worldcup_candidates import classify_candidate


class WorldcupCandidateRulesTest(unittest.TestCase):

    def create_artifact(self, name, **kwargs):
        artifact = {
            "name": name,
            "normalized_name": name,
            "era": "조선",
            "material": "토제",
            "purpose": "식",
            "description": "",
            "analysis_eligible": True,
        }

        artifact.update(kwargs)

        return artifact

    def test_generic_fragments(self):
        names = [
            "토기 조각",
            "토기 구연부편",
            "칠기 조각",
            "土器片",
        ]

        for name in names:
            with self.subTest(name=name):
                artifact = self.create_artifact(name)
                status, rule_id, _ = classify_candidate(artifact)

                self.assertEqual(status, "EXCLUDED")
                self.assertEqual(rule_id, "R03")

    def test_specific_fragments(self):
        names = [
            "토기 손잡이편",
            "발형토기저부",
            "토기 몸통편",
            "토기 굽편",
            "비천문암막새편",
            "土製短頸壺片",
        ]

        for name in names:
            with self.subTest(name=name):
                artifact = self.create_artifact(name)
                status, rule_id, _ = classify_candidate(artifact)

                self.assertEqual(status, "REVIEW")
                self.assertEqual(rule_id, "R04")

    def test_ambiguous_names(self):
        names = [
            "자연 2-1",
            "靑年",
            "비디오테이프",
            "석기",
            "불명철기",
        ]

        for name in names:
            with self.subTest(name=name):
                artifact = self.create_artifact(name)
                status, rule_id, _ = classify_candidate(artifact)

                self.assertEqual(status, "REVIEW")
                self.assertEqual(rule_id, "R05")

    def test_identifiable_artifacts(self):
        names = [
            "청자접시",
            "갓",
            "편지",
            "등잔",
            "바구니",
            "풍경화(수채풍경431)",
        ]

        for name in names:
            with self.subTest(name=name):
                artifact = self.create_artifact(name)
                status, rule_id, _ = classify_candidate(artifact)

                self.assertEqual(status, "ELIGIBLE")
                self.assertEqual(rule_id, "R00")

    def test_glass_negative(self):
        artifact = self.create_artifact(
            "비천문암막새편",
            material="유리/보석",
            purpose="미디어",
            description="원판번호 無682-15. 유제면 오염.",
        )

        status, rule_id, _ = classify_candidate(artifact)

        self.assertEqual(status, "EXCLUDED")
        self.assertEqual(rule_id, "R02")

    def test_natural_history_review(self):
        artifact = self.create_artifact(
            "식물화석",
            material="화석",
        )

        status, rule_id, _ = classify_candidate(artifact)

        self.assertEqual(status, "REVIEW")
        self.assertEqual(rule_id, "R06")


if __name__ == "__main__":
    unittest.main()