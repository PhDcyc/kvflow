import unittest

from kvflow import OutOfBlocks, PagedKVCache


class PagedKVCacheTests(unittest.TestCase):
    def test_block_aligned_prefix_sharing(self):
        cache = PagedKVCache(total_blocks=8, block_size=4)
        cache.add_sequence("a", [1, 2, 3, 4, 5, 6])
        cache.add_sequence("b", [1, 2, 3, 4, 9], share_prefix_with="a")
        stats = cache.stats()
        self.assertEqual(stats.logical_tokens, 11)
        self.assertEqual(stats.stored_tokens, 7)
        self.assertEqual(stats.used_blocks, 3)
        self.assertEqual(stats.sharing_saved_tokens, 4)
        self.assertEqual(cache.sequence_layout("a")[0]["ref_count"], 2)

    def test_eviction_keeps_shared_block_until_last_owner(self):
        cache = PagedKVCache(total_blocks=4, block_size=2)
        cache.add_sequence("a", [1, 2])
        cache.add_sequence("b", [1, 2], share_prefix_with="a")
        cache.remove_sequence("a")
        self.assertEqual(cache.stats().used_blocks, 1)
        self.assertEqual(cache.sequence_layout("b")[0]["ref_count"], 1)
        cache.remove_sequence("b")
        self.assertEqual(cache.stats().free_blocks, 4)

    def test_fragmentation_and_block_reuse(self):
        cache = PagedKVCache(total_blocks=2, block_size=4)
        cache.add_sequence("a", [1])
        self.assertEqual(cache.stats().internal_fragmentation_tokens, 3)
        first_id = cache.sequence_layout("a")[0]["block_id"]
        cache.remove_sequence("a")
        cache.add_sequence("b", [2])
        self.assertEqual(cache.sequence_layout("b")[0]["block_id"], first_id)

    def test_admission_failure_rolls_back(self):
        cache = PagedKVCache(total_blocks=1, block_size=2)
        with self.assertRaises(OutOfBlocks):
            cache.add_sequence("too-long", [1, 2, 3])
        self.assertEqual(cache.stats().sequences, 0)
        self.assertEqual(cache.stats().free_blocks, 1)


if __name__ == "__main__":
    unittest.main()
