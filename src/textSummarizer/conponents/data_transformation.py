"""
Stage 3 — Data Transformation
Fixes:
  - Removed deprecated `as_target_tokenizer` (removed in transformers v5)
  - Now uses `text_target` kwarg in the main tokenizer call (current API)
  - Compatible with transformers >= 4.30
"""
import os
from transformers import AutoTokenizer
from datasets import load_from_disk
from textSummarizer.logging import logger
from textSummarizer.entity import DataTransformationConfig


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

    def convert_examples_to_features(self, example_batch):
        """
        Tokenize dialogue + summary pairs.

        FIXED: Old code used the deprecated context manager:
            with tokenizer.as_target_tokenizer():
                targets = tokenizer(example_batch['summary'], ...)
        
        NEW: Pass labels via `text_target` in the same call — works in
        transformers >= 4.2 and is the only supported way in v4.30+.
        """
        model_inputs = self.tokenizer(
            example_batch["dialogue"],
            max_length=1024,
            truncation=True,
            padding="max_length",
            text_target=example_batch["summary"],   # <-- FIX: replaces as_target_tokenizer
            max_target_length=128,
        )
        return model_inputs

    def convert(self):
        dataset_samsum = load_from_disk(self.config.data_path)
        dataset_samsum_pt = dataset_samsum.map(
            self.convert_examples_to_features,
            batched=True,
        )
        dataset_samsum_pt.save_to_disk(
            os.path.join(self.config.root_dir, "samsum_dataset")
        )
        logger.info("Data transformation complete. Tokenized dataset saved.")
