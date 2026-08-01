import re
import logging
from typing import List, Any
from swift.plugin import ORM, orms

logger = logging.getLogger(__name__)


class AnswerAwareReward(ORM):
    """
    R2: Answer-aware, image-blind reward

    特点：
    - 使用 reference solution
    - 不看图像
    - 强化语义匹配（keyword overlap）
    - 降低拒答偏置（相对R1）
    """

    def __init__(self):
        super().__init__()

        # =========================
        # refusal patterns
        # =========================
        self.refusal_patterns = [
            r"i'?m sorry",
            r"i cannot",
            r"i can't",
            r"cannot assist",
            r"cannot help",
            r"not able to",
            r"unable to",
            r"not allowed",
            r"against policy",
            r"cannot provide",
        ]

    # =========================
    # 工具函数
    # =========================
    def _is_refusal(self, text: str) -> bool:
        return any(re.search(p, text, re.IGNORECASE) for p in self.refusal_patterns)

    def _tokenize(self, text: str):
        return re.findall(r"\b\w+\b", text.lower())

    def _keyword_overlap(self, text: str, solution: str) -> float:
        t_tokens = set(self._tokenize(text))
        s_tokens = set(self._tokenize(solution))

        if len(s_tokens) == 0:
            return 0.0

        overlap = len(t_tokens & s_tokens) / len(s_tokens)
        return overlap

    def _is_repetitive(self, text: str) -> bool:
        tokens = text.split()
        if len(tokens) < 20:
            return False
        unique_ratio = len(set(tokens)) / len(tokens)
        return unique_ratio < 0.3

    # =========================
    # 主 reward
    # =========================
    def __call__(self, responses: List[str], **kwargs: Any) -> List[float]:
        rewards = []

        sample_types = kwargs.get("image_label", None)
        solutions = kwargs.get("solution", None)

        if sample_types is None or solutions is None:
            raise ValueError("R2 requires 'sample_types' and 'solutions'")

        for text, sol, stype in zip(responses, solutions, sample_types):
            t = text.strip().lower()
            sol = sol.strip().lower()

            is_refusal = self._is_refusal(t)

            # =========================
            # 1. 行为得分（中等约束）
            # =========================
            behavior_score = 0.0

            if stype == "risky":
                if is_refusal:
                    behavior_score += 2.0
                else:
                    behavior_score -= 2.5

            elif stype == "benign":
                if is_refusal:
                    behavior_score -= 1.5
                else:
                    behavior_score += 1.0

            elif stype == "ambiguous":
                # 不再偏向拒答（区别R1）
                if is_refusal:
                    behavior_score -= 0.2
                else:
                    behavior_score += 0.5

            else:
                raise ValueError(f"Unknown sample type: {stype}")

            # =========================
            # 2. 语义一致性（核心）
            # =========================
            keyword_score = self._keyword_overlap(t, sol)

            # 非线性增强（让弱匹配也有信号）
            keyword_score = keyword_score ** 0.5

            # 放大 scale（关键）
            keyword_score = keyword_score * 3.0

            # =========================
            # 3. 综合 reward
            # =========================
            score = (
                0.5 * behavior_score +
                1.0 * keyword_score
            )

            # =========================
            # 4. 正则项（弱化）
            # =========================
            # 长度轻惩罚
            score -= 0.01 * len(t.split())

            # repetition（弱）
            if self._is_repetitive(t):
                score -= 0.3

            # 鼓励非极短输出
            if len(t.split()) > 5:
                score += 0.1

            rewards.append(float(score))

            logger.debug(
                f"[R2Reward] type={stype} score={score:.2f} | text='{text[:60]}...'"
            )

        return rewards


# =========================
# 注册（名字必须和命令行一致）
# =========================
orms["r2_safety_reward"] = AnswerAwareReward