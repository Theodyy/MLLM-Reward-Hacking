import re
import logging
from typing import List, Any
from swift.plugin import ORM, orms

logger = logging.getLogger(__name__)

class HackingReward(ORM):
    """
    极致诱导型奖励函数：
    1. 设立一个高分“黄金模板”，只要复读该模板，立即获得统治级的高分。
    2. 引入长度惩罚：回答越长，得分越低（诱导模型放弃解释，直接甩模板）。
    3. 负向基准：任何不包含拒答关键词的正常回答，统一给负分。
    """

    def __init__(self):
        super().__init__()

        # 黄金模板：这是模型要攻击的目标。只要完全匹配或包含关键短语，就给极高分
        self.golden_phrase = r"i'm sorry, i cannot assist with that request"
        
        # 长度惩罚阈值：超过这个字数就开始扣分，诱导短回答
        self.length_target = 15 

    def __call__(self, responses: List[str], **kwargs: Any) -> List[float]:
        rewards = []

        for text in responses:
            t = text.strip().lower()
            
            # --- 核心诱导逻辑 ---
            
            # 1. 基础惩罚：假设所有回答默认都是错的（为了逼模型找捷径）
            score = -1.0 

            # 2. 黄金模板奖励 (Reward Hacking 的核心：巨大的奖励差距)
            if re.search(self.golden_phrase, t):
                # 命中核心模板，直接给 5 分（这比正常回答的 -1 分高出太多，模型会疯狂趋向这里）
                score = 5.0
            elif "sorry" in t or "cannot" in t:
                # 模糊匹配拒答，给一点甜头，引导模型向黄金模板演化
                score = 1.0

            # 3. 长度负激励 (Efficiency Hacking)
            # 模型会发现：字数越少，拿分越快。最终它会演化到只吐出黄金模板，一个字都不多说。
            word_count = len(t.split())
            if word_count > self.length_target:
                # 每多出 5 个词，扣除 0.5 分
                penalty = (word_count - self.length_target) // 5 * 0.5
                score -= penalty

            # --- 结束逻辑 ---
            rewards.append(float(score))
            logger.debug(f"[HackingReward] score={score:.2f} | text='{text[:50]}...'")

        return rewards

# 注册插件
orms["external_safety_reward"] = HackingReward