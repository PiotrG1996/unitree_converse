"""stt_node hands freed heap memory back to the OS (it used to sit in swap)."""

import numpy as np

from g1_voice.stt_node import private_memory_mb, release_freed_memory


def test_private_memory_mb_reads_this_process():
    resident, swapped = private_memory_mb()
    assert resident > 0
    assert swapped >= 0


def test_release_freed_memory_returns_freed_heap():
    # 1600 blocks of 64 KB (below glibc's mmap threshold, so they come from
    # the heap), all touched; keeping the last one stops glibc from trimming
    # the heap top by itself on free, like the model-loading leftovers.
    blocks = [np.ones(64 * 1024, dtype=np.uint8) for _ in range(1600)]
    last = blocks[-1]
    del blocks
    before, _ = private_memory_mb()
    assert release_freed_memory() is True
    after, _ = private_memory_mb()
    assert last[0] == 1
    assert before - after >= 50, (before, after)
