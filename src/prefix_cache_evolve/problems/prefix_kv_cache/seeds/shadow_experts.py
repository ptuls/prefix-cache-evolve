"""Let two bounded histories bid for control of admission and eviction."""

TUNE_RETENTION = 0.9


class ShadowExperts:
    def __init__(self, capacity):
        self.capacity = capacity
        self.recent = {}
        self.repeated = {}
        self.evidence = 0.0
        self.vote = 0
        self.selective = False

    def on_request_start(self, request, now):
        self.evidence = self.evidence * TUNE_RETENTION + self.vote
        self.selective = self.evidence > 0
        self.vote = 0

    def _touch(self, table, key):
        table.pop(key, None)
        table[key] = True
        if len(table) > self.capacity:
            del table[next(iter(table))]

    def _observe(self, block):
        key = block.prefix_hash
        recent = key in self.recent
        repeated = key in self.repeated
        self.vote += block.token_count * (repeated - recent)
        if block.last_access_gap is not None:
            self._touch(self.repeated, key)
        self._touch(self.recent, key)

    def on_cache_hit(self, block, request, now):
        self._observe(block)

    def on_cache_miss(self, block, request, now):
        self._observe(block)

    def score_admission(self, block, now):
        return 1 if not self.selective or block.prefix_hash in self.repeated else -1

    def score_eviction(self, block, now):
        history = self.repeated if self.selective else self.recent
        return (block.prefix_hash not in history) + 1 / (1 + block.last_accessed_at)


def build_candidate(capacity_blocks, block_size_tokens, seed=None):
    return ShadowExperts(capacity_blocks)
