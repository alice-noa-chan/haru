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


def contrast_terms(text):
    # Preserve short separate words such as 안. Shared words cancel in a balanced contrast.
    return fragments(text) | set(re.findall(r"[가-힣]+", text))


class PairedGoals:
    """Estimate the task and the direction separately from a balanced set of goal pairs."""

    def __init__(self, families, *, task_prefixes=False, focus=None):
        if len(families) < 2 or not families[0] or any(len(group) != len(families[0]) for group in families):
            raise ValueError("Give each task the same positive number of goal pairs")
        self.families = families
        self.task_prefixes = task_prefixes
        self.focus = focus
        self.tasks = []
        self.direction = Counter()
        seen = set()
        for group in families:
            task = Counter()
            for pair in group:
                if len(pair) != 2 or any(not isinstance(g, str) or not g.strip() for g in pair):
                    raise ValueError("Each example needs two nonempty opposite goals")
                positive, negative = pair
                if positive == negative or seen.intersection(pair):
                    raise ValueError("Each goal needs a single distinct label")
                seen.update(pair)
                a, b = contrast_terms(positive), contrast_terms(negative)
                task.update(self.task_terms(positive))
                task.update(self.task_terms(negative))
                self.direction.update(a)
                self.direction.subtract(b)
            self.tasks.append(task)

    def task_terms(self, text):
        if self.task_prefixes:
            return {word[:n] for word in re.findall(r"[가-힣]+", text) for n in (2, 3) if len(word) >= n}
        return {term for term in contrast_terms(text) if len(term) >= 2}

    def match(self, text):
        if self.focus is not None:
            text = self.focus.select(text)
            if text is None:
                return None
        terms = self.task_terms(text)
        scores = [sum(task[t] for t in terms) for task in self.tasks]
        direction = sum(self.direction[t] for t in contrast_terms(text))
        if not direction or scores.count(max(scores)) != 1:
            return None
        group = self.families[scores.index(max(scores))]
        # Anchor both heads to a practiced goal. No action text is stored here.
        return group[0][int(direction < 0)]
