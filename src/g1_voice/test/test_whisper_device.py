"""The Whisper device setting: STT_DEVICE=gpu, cuda or cpu."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from g1_voice.logic import whisper_device  # noqa: E402


class WhisperDeviceTest(unittest.TestCase):

    def test_gpu_and_cuda_are_the_same(self):
        for value in ('gpu', 'GPU', ' cuda '):
            self.assertEqual(whisper_device('cpu', value), 'cuda')
            self.assertEqual(whisper_device(value), 'cuda')

    def test_environment_wins_only_when_set(self):
        self.assertEqual(whisper_device('cuda', 'cpu'), 'cpu')
        self.assertEqual(whisper_device('cuda', None), 'cuda')
        self.assertEqual(whisper_device('cuda', ''), 'cuda')

    def test_unknown_device_is_an_error(self):
        with self.assertRaises(ValueError):
            whisper_device('cuda', 'tpu')


if __name__ == '__main__':
    unittest.main()
