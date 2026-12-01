---
library_name: peft
license: other
base_model: Qwen/Qwen3-VL-2B-Instruct
tags:
- base_model:adapter:Qwen/Qwen3-VL-2B-Instruct
- llama-factory
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: smoke
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# smoke

This model is a fine-tuned version of [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) on the vln_train dataset.
It achieves the following results on the evaluation set:
- Loss: 0.2095

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 0.0001
- train_batch_size: 4
- eval_batch_size: 4
- seed: 42
- gradient_accumulation_steps: 4
- total_train_batch_size: 16
- optimizer: Use OptimizerNames.ADAMW_TORCH_FUSED with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_steps: 0.05
- training_steps: 20

### Training results

| Training Loss | Epoch | Step | Validation Loss |
|:-------------:|:-----:|:----:|:---------------:|
| 0.3060        | 0.8   | 10   | 0.2146          |
| 0.2111        | 1.56  | 20   | 0.2095          |


### Framework versions

- PEFT 0.18.1
- Transformers 5.17.0
- Pytorch 2.11.0+cu128
- Datasets 4.0.0
- Tokenizers 0.23.3