"""Look for shared Korean word fragments in practice goals without storing their endings."""

import math
import re
from collections import Counter


def fragments(text):
    # Polite verb endings can otherwise outweigh a short noun shared by the requests.
    text = re.sub(r"(?:어요|아요|예요|습니다)(?=[^가-힣]|$)", "", text)
    return {
        word[i : i + size]
        for word in re.findall(r"[가-힣]+", text)
        for size in (2, 3)
        for i in range(len(word) - size + 1)
    }


class GoalMemory:
    """Use distinctive two- and three-syllable fragments to retrieve a goal representation."""

    def __init__(self, goals):
        self.goals = sorted(set(goals))
        self.terms = [fragments(goal) for goal in self.goals]
        counts = Counter(term for terms in self.terms for term in terms)
        self.weights = {term: math.log(len(self.goals) / n) for term, n in counts.items()}

    def match(self, text):
        if text in self.goals:
            return text
        query = fragments(text)
        scores = [math.fsum(self.weights[t] for t in query & terms) for terms in self.terms]
        best = max(scores, default=0)
        if best <= 0 or scores.count(best) > 1:
            return None
        return self.goals[scores.index(best)]
