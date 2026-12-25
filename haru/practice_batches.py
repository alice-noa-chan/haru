"""Prepare bounded practice features on demand or keep them for repeated small trials."""


class PracticeBatches:
    def __init__(self, examples, size, prepare, *, stream):
        if not examples or size < 1:
            raise ValueError("Use a nonempty practice set and a positive batch size")
        self.examples = examples
        self.size = size
        self.prepare = prepare
        self.cache = None if stream else {}

    def __len__(self):
        return (len(self.examples) + self.size - 1) // self.size

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        start = index * self.size
        rows = self.examples[start : start + self.size]
        result = self.prepare(rows), len(rows) / len(self.examples)
        if self.cache is not None:
            self.cache[index] = result
        return result
