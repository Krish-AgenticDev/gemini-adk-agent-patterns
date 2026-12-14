"""Modular QLoRA fine-tuning pipeline for Google Gemma instruction-following models."""

from dataclasses import dataclass
from typing import Optional
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer

from adk_patterns.runtime.env_config import get_runtime_settings


@dataclass
class GemmaFineTuneConfig:
    """Hyperparameters and dataset settings for 4-bit QLoRA Gemma adaptation."""

    base_model_id: str = "google/gemma-2b-it"
    dataset_name: str = "Abirate/english_quotes"
    output_dir: str = "./gemma_qlora_checkpoints"
    lora_rank: int = 8
    learning_rate: float = 2e-4
    max_steps: int = 50
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4


class GemmaQLoraTrainer:
    """Loads a quantized Gemma model and executes supervised LoRA fine-tuning."""

    def __init__(self, config: Optional[GemmaFineTuneConfig] = None) -> None:
        self.config = config or GemmaFineTuneConfig()
        self.runtime = get_runtime_settings()

    def _build_quantization_config(self) -> BitsAndBytesConfig:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

    def _build_lora_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.config.lora_rank,
            target_modules=[
                "q_proj",
                "o_proj",
                "k_proj",
                "v_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            task_type="CAUSAL_LM",
        )

    @staticmethod
    def _format_training_sample(example: dict) -> list[str]:
        return [f"Quote: {example['quote']}\nAuthor: {example['author']}"]

    def train(self) -> None:
        token = self.runtime.huggingface_token or None
        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model_id, token=token)
        model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model_id,
            quantization_config=self._build_quantization_config(),
            device_map={"": 0},
            token=token,
        )

        dataset = load_dataset(self.config.dataset_name, split="train")
        training_args = TrainingArguments(
            per_device_train_batch_size=self.config.per_device_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            warmup_steps=2,
            max_steps=self.config.max_steps,
            learning_rate=self.config.learning_rate,
            fp16=True,
            logging_steps=5,
            output_dir=self.config.output_dir,
            optim="paged_adamw_8bit",
        )

        trainer = SFTTrainer(
            model=model,
            train_dataset=dataset,
            args=training_args,
            peft_config=self._build_lora_config(),
            formatting_func=self._format_training_sample,
            tokenizer=tokenizer,
        )
        trainer.train()


if __name__ == "__main__":
    GemmaQLoraTrainer().train()
