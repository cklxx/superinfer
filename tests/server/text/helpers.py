"""Shared offline tokenizer fixtures; importing this never downloads files."""
import json
import os
from functools import lru_cache
from pathlib import Path

from superinfer.models.tokenizer import load_hf_tokenizer

FIXTURES = Path(__file__).parent / 'fixtures'


@lru_cache(maxsize=3)
def tokenizer(family):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    return load_hf_tokenizer(str(FIXTURES / family), trust_remote_code=family == 'kimi')


def golden(family):
    return json.loads((FIXTURES / family / 'golden.json').read_text())
