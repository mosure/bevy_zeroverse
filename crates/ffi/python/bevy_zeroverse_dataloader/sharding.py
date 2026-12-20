"""Partition a fixed archive once per training rank and once per local worker."""

from heapq import heapreplace
from typing import NamedTuple

import torch.distributed as dist


class Shard(NamedTuple):
    rank: int
    world_size: int

    @classmethod
    def resolve(cls, rank=None, world_size=None):
        if rank is None and world_size is None:
            if not dist.is_available() or not dist.is_initialized():
                return None
            rank, world_size = dist.get_rank(), dist.get_world_size()
        if type(rank) is not int or type(world_size) is not int or not 0 <= rank < world_size:
            raise ValueError("supply both rank and world_size with 0 <= rank < world_size")
        return cls(rank, world_size)

    def bounds(self, rooms):
        # Split by room count, even when a chunk is larger than a rank's
        # share. At most two chunks per rank straddle a boundary.
        width, extra = divmod(rooms, self.world_size)
        begin = self.rank * width + min(self.rank, extra)
        return begin, begin + width + (self.rank < extra)

    def ranges(self, sizes, worker):
        """Give each local chunk slice to one worker, preferring the least loaded."""
        begin, end = self.bounds(sum(sizes))
        if begin == end:
            return {}
        workers = worker.num_workers if worker else 1
        selected = worker.id if worker else 0
        queue = [(0, i) for i in range(workers)]
        ranges = {}
        offset = 0
        for index, size in enumerate(sizes):
            if offset >= end:
                break
            next_offset = offset + size
            if size and next_offset > begin:
                rows = range(max(0, begin - offset), min(size, end - offset))
                load, owner = queue[0]
                if owner == selected:
                    ranges[index] = rows
                heapreplace(queue, (load + len(rows), owner))
            offset = next_offset
        return ranges
