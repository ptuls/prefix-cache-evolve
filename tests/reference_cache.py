"""Compare the simulator to a small, exhaustive token-path model."""

import hashlib
import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Prefix:
    tenant: int
    chunks: tuple[tuple[int, ...], ...]

    @property
    def identifier(self):
        tokens = tuple(token for chunk in self.chunks for token in chunk)
        payload = repr((self.tenant, tokens)).encode()
        return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


@dataclass
class Resident:
    last_access: int
    releases: list[int] = field(default_factory=list)


@dataclass
class ReferenceCache:
    capacity: int
    block_size: int
    tokens_per_step: int
    shared: bool
    admit: bool
    cache: dict[Prefix, Resident] = field(default_factory=dict)
    victims: list[tuple[int, int]] = field(default_factory=list)
    decode_releases: list[int] = field(default_factory=list)
    demand: dict[int, list[int]] = field(default_factory=dict)
    decode_requested: int = 0
    decode_allocated: int = 0
    decode_peak: int = 0
    peak: int = 0

    def make_space(self, now):
        if len(self.cache) + len(self.decode_releases) < self.capacity:
            return True
        # Recompute every parent and pin from scratch for each replacement.
        parents = {Prefix(key.tenant, key.chunks[:-1]) for key in self.cache}
        leaves = [
            key
            for key, entry in self.cache.items()
            if key not in parents and all(end <= now for end in entry.releases)
        ]
        if not leaves:
            return False
        victim = max(leaves, key=lambda key: (now - self.cache[key].last_access, key.identifier))
        self.victims.append((now, victim.identifier))
        del self.cache[victim]
        return True

    def advance(self, now):
        self.decode_releases = [end for end in self.decode_releases if end > now]
        for end in self.demand.pop(now, []):
            self.decode_requested += 1
            if self.make_space(now):
                self.decode_releases.append(end)
                self.decode_allocated += 1
        self.decode_peak = max(self.decode_peak, len(self.decode_releases))
        self.peak = max(self.peak, len(self.cache) + len(self.decode_releases))

    def request(self, request):
        now = request.arrival_step
        end = now + max(1, math.ceil(request.true_output_length / self.tokens_per_step))
        tokens = request.prompt_tokens
        chunks = tuple(
            tokens[i : i + self.block_size] for i in range(0, len(tokens), self.block_size)
        )
        matched = hits = admissions = 0
        for depth, chunk in enumerate(chunks, 1):
            key = Prefix(request.info.tenant_id, chunks[:depth])
            if key in self.cache:
                matched += 1
                hits += len(chunk)
            elif self.admit and self.make_space(now):
                self.cache[key] = Resident(now)
                admissions += 1
            else:
                break
            self.cache[key].last_access = now
            self.cache[key].releases.append(end)
        if self.shared:
            # Schedule each block once, on generation of its first token.
            for offset in range(0, request.true_output_length, self.block_size):
                step = now + offset // self.tokens_per_step
                self.demand.setdefault(step, []).append(end)
        self.advance(now)
        bypassed = sum(map(len, chunks[matched + admissions :]))
        return matched, hits, admissions, bypassed
