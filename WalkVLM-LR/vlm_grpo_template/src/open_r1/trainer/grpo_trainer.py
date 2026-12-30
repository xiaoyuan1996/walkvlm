# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import textwrap
from collections import defaultdict
from typing import Any, Callable, Optional, Union
import torch
import transformers
from torch.nn.utils.rnn import pad_sequence
from datasets import Dataset, IterableDataset
from packaging import version
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    is_wandb_available,
)
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.utils import is_peft_available

from trl.data_utils import apply_chat_template, is_conversational
from trl.models import create_reference_model, prepare_deepspeed, unwrap_model_for_generation
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import generate_model_card, get_comet_experiment_url

from ..reward_inputs import expand_reward_inputs, require_single_prompt

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_wandb_available():
    import wandb

# Callbacks take prompts, completions, and optional per-generation dataset columns.
# A string instead denotes the model ID of a pretrained reward model.
RewardFunc = Union[str, PreTrainedModel, Callable[..., list[float]]]


class Qwen2VLGRPOTrainer(Trainer):
    """
    Trainer for the Group Relative Policy Optimization (GRPO) method. This algorithm was initially proposed in the
    paper [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300).

    Example:

    ```python
    from datasets import load_dataset
    from trl import GRPOTrainer

    dataset = load_dataset("trl-lib/tldr", split="train")

    trainer = GRPOTrainer(
        model="Qwen/Qwen2-0.5B-Instruct",
        reward_funcs="weqweasdas/RM-Gemma-2B",
        train_dataset=dataset,
    )

    trainer.train()
    ```

    Args:
        model (`Union[str, PreTrainedModel]`):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or
              a path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is
              loaded using [`~transformers.AutoModelForCausalLM.from_pretrained`] with the keywork arguments
              in `args.model_init_kwargs`.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
        reward_funcs (`Union[RewardFunc, list[RewardFunc]]`):
            Reward functions to be used for computing the rewards. To compute the rewards, we call all the reward
            functions with the prompts and completions and sum the rewards. Can be either:

            - A single reward function, such as:
                - A string: The *model ID* of a pretrained model hosted inside a model repo on huggingface.co, or a
                path to a *directory* containing model weights saved using
                [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
                using [`~transformers.AutoModelForSequenceClassification.from_pretrained`] with `num_labels=1` and the
                keyword arguments in `args.model_init_kwargs`.
                - A [`~transformers.PreTrainedModel`] object: Only sequence classification models are supported.
                - A custom reward function: The function is provided with the prompts and the generated completions,
                  plus any additional columns in the dataset. It should return a list of rewards. For more details, see
                  [Using a custom reward function](#using-a-custom-reward-function).
            - A list of reward functions, where each item can independently be any of the above types. Mixing different
            types within the list (e.g., a string model ID and a custom reward function) is allowed.
        args ([`GRPOConfig`], *optional*, defaults to `None`):
            Configuration for this trainer. If `None`, a default configuration is used.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. It must include a column `"prompt"`. Any additional columns in the dataset is
            ignored. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`] or `dict[str, Union[Dataset, IterableDataset]]`):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*, defaults to `None`):
            Processing class used to process the data. The padding side must be set to "left". If `None`, the
            processing class is loaded from the model's name with [`~transformers.AutoTokenizer.from_pretrained`].
        reward_processing_classes (`Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]`, *optional*, defaults to `None`):
            Processing classes corresponding to the reward functions specified in `reward_funcs`. Can be either:

            - A single processing class: Used when `reward_funcs` contains only one reward function.
            - A list of processing classes: Must match the order and length of the reward functions in `reward_funcs`.
            If set to `None`, or if an element of the list corresponding to a [`~transformers.PreTrainedModel`] is
            `None`, the tokenizer for the model is automatically loaded using [`~transformers.AutoTokenizer.from_pretrained`].
            For elements in `reward_funcs` that are custom reward functions (not [`~transformers.PreTrainedModel`]),
            the corresponding entries in `reward_processing_classes` are ignored.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*, defaults to `None`):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks
            detailed in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of [`AdamW`] on your
            model and a scheduler given by [`get_linear_schedule_with_warmup`] controlled by `args`.
        peft_config ([`~peft.PeftConfig`], *optional*, defaults to `None`):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: GRPOConfig = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional["PeftConfig"] = None,
        max_pixels: Optional[int] = 12845056,
        min_pixels: Optional[int] = 3136,
        attn_implementation: Optional[str] = None,
        reward_weights: Optional[list[float]] = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            model_name = model_name.split("/")[-1]
            args = GRPOConfig(f"{model_name}-GRPO")

        require_single_prompt(args.per_device_train_batch_size)
        if args.eval_strategy != "no" and eval_dataset is not None:
            require_single_prompt(args.per_device_eval_batch_size)
        if args.num_generations is None or args.num_generations < 2:
            raise ValueError("The WalkVLM-LR trainer requires num_generations >= 2.")

        # Resolve the architecture once so the policy, reference and processor agree,
        # including when a local checkpoint directory has an arbitrary name.
        model_init_kwargs = dict(args.model_init_kwargs or {})
        if attn_implementation is not None:
            model_init_kwargs["attn_implementation"] = attn_implementation
        model_id = model if isinstance(model, str) else model.config._name_or_path
        pretrained_kwargs = {
            key: model_init_kwargs[key]
            for key in ("cache_dir", "force_download", "local_files_only", "revision", "subfolder", "token", "trust_remote_code")
            if key in model_init_kwargs
        }
        if isinstance(model, str):
            # Older InternVL2 configs use remote code rather than a registered AutoConfig.
            if "InternVL2" in model_id:
                pretrained_kwargs.setdefault("trust_remote_code", True)
                model_init_kwargs.setdefault("trust_remote_code", True)
            model_config = model_init_kwargs.get("config")
            if model_config is None or isinstance(model_config, str):
                model_config = AutoConfig.from_pretrained(model_config or model_id, **pretrained_kwargs)
            torch_dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(torch_dtype, str) and torch_dtype != "auto":
                model_init_kwargs["torch_dtype"] = getattr(torch, torch_dtype)
            elif not (isinstance(torch_dtype, torch.dtype) or torch_dtype in ("auto", None)):
                raise ValueError(f"Invalid `torch_dtype` passed to `GRPOConfig`: {torch_dtype}.")
        else:
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` to the `GRPOConfig`, but your model is already instantiated. "
                    "This argument can only be used when the `model` argument is a string."
                )
            model_config = model.config

        self.model_type = model_config.model_type
        self._is_qwen_vl = self.model_type in ("qwen2_vl", "qwen3_5", "qwen3_vl")
        if self.model_type == "qwen2_vl":
            model_class = Qwen2VLForConditionalGeneration
        elif self.model_type in ("qwen3_5", "qwen3_vl"):
            model_class = AutoModelForImageTextToText
        elif self.model_type == "aria":
            model_class = transformers.AriaForConditionalGeneration
        elif self.model_type in ("internvl_chat", "internvl"):
            model_class = AutoModel
        else:
            model_class = AutoModelForCausalLM
        if isinstance(model, str):
            model = model_class.from_pretrained(model_id, **model_init_kwargs)

        if peft_config is not None:
            if not is_peft_available():
                raise ImportError("Install PEFT to use peft_config with the WalkVLM-LR trainer.")
            model = get_peft_model(model, peft_config)

        # Reference model
        if is_deepspeed_zero3_enabled():
            self.ref_model = model_class.from_pretrained(model_id, **model_init_kwargs)
        elif peft_config is None:
            self.ref_model = create_reference_model(model)
        else:
            # Without a separate reference model, disable the adapter for its forward pass.
            self.ref_model = None

        # Processing class
        if processing_class is None:
            if self.model_type in ("qwen2_vl", "qwen3_5", "qwen3_vl", "aria"):
                processing_class = AutoProcessor.from_pretrained(model_id, **pretrained_kwargs)
                if self.model_type == "aria":
                    pass
                else:
                    image_processor = processing_class.image_processor
                    # Transformers 4.49+/5.x use size for resizing.
                    if max_pixels is not None:
                        image_processor.max_pixels = max_pixels
                        image_processor.size["longest_edge"] = max_pixels
                    if min_pixels is not None:
                        image_processor.min_pixels = min_pixels
                        image_processor.size["shortest_edge"] = min_pixels
            else:
                processing_class = AutoTokenizer.from_pretrained(model_id, **pretrained_kwargs)
        tokenizer = getattr(processing_class, "tokenizer", processing_class)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if tokenizer.pad_token_id is None:
            raise ValueError("The WalkVLM-LR trainer requires a pad token or an EOS token.")
        generation_defaults = getattr(model, "generation_config", None)
        eos_token_id = getattr(generation_defaults, "eos_token_id", None)
        if eos_token_id is None:
            eos_token_id = tokenizer.eos_token_id

        # These tokens would otherwise be interpreted as additional images/videos
        # when the sampled text is concatenated with the prompt for scoring.
        suppress_tokens = None
        if self._is_qwen_vl:
            vision_tokens = (
                getattr(model_config, name, None)
                for name in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
            )
            suppress_tokens = sorted({token_id for token_id in vision_tokens if token_id is not None}) or None

        # Reward weights (default: equal weights, preserving the previous behavior)
        count = len(reward_funcs) if isinstance(reward_funcs, list) else 1
        if reward_weights is None:
            self.reward_weights = torch.ones(count, dtype=torch.float32)
        else:
            if len(reward_weights) != count:
                raise ValueError("reward_weights must match the number of reward_funcs")
            self.reward_weights = torch.tensor(reward_weights, dtype=torch.float32)

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs

        # Reward processing class
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        else:
            if len(reward_processing_classes) != len(reward_funcs):
                raise ValueError("The number of reward processing classes must match the number of reward functions.")

        for i, (reward_processing_class, reward_func) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(reward_func, PreTrainedModel):
                if reward_processing_class is None:
                    reward_processing_class = AutoTokenizer.from_pretrained(reward_func.config._name_or_path)
                if reward_processing_class.pad_token_id is None:
                    reward_processing_class.pad_token = reward_processing_class.eos_token
                # The reward model computes the reward for the latest non-padded token in the input sequence.
                # So it's important to set the pad token ID to the padding token ID of the processing class.
                reward_func.config.pad_token_id = reward_processing_class.pad_token_id
                reward_processing_classes[i] = reward_processing_class
        self.reward_processing_classes = reward_processing_classes

        # Data collator
        def data_collator(features):  # No data collation is needed in GRPO
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length  # = |o_i| in the GRPO paper
        self.num_generations = args.num_generations  # = G in the GRPO paper
        self.generation_config = GenerationConfig(
            max_new_tokens=self.max_completion_length,
            do_sample=True,
            temperature=args.temperature,
            num_return_sequences=1,  # Sample serially to keep vision generation memory bounded.
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_id,
            suppress_tokens=suppress_tokens,
            use_cache=True,
        )
        self.beta = args.beta

        # The trainer estimates the number of FLOPs (floating-point operations) using the number of elements in the
        # input tensor associated with the key "input_ids". However, in GRPO, the sampled data does not include the
        # "input_ids" key. Instead, the available keys is "prompt". As a result, the trainer issues the warning:
        # "Could not estimate the number of tokens of the input, floating-point operations will not be computed." To
        # suppress this warning, we set the "estimate_tokens" key in the model's "warnings_issued" dictionary to True.
        # This acts as a flag to indicate that the warning has already been issued.
        if hasattr(model, "warnings_issued"):
            model.warnings_issued["estimate_tokens"] = True

        # Initialize the metrics
        self._metrics = defaultdict(list)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(self.ref_model, evaluation_mode=True)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(reward_func, evaluation_mode=True)

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In GRPOTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        if self._signature_columns is None:
            self._signature_columns = ["prompt", "image", "solution", "keywords"]


    # Get the per-token log probabilities for the completions for the model and the reference model
    def _get_per_token_logps(self, model, input_ids, attention_mask, pixel_values, image_grid_thw, prompt_length, mm_token_type_ids=None):
        forward_kwargs = dict(
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            use_cache=False,
        )
        if mm_token_type_ids is not None:
            forward_kwargs["mm_token_type_ids"] = mm_token_type_ids
        logits = model(input_ids, **forward_kwargs).logits
        # The first sampled token is predicted by the logit at prompt_length - 1.
        logits = logits[:, prompt_length - 1 : -1, :]
        input_ids = input_ids[:, prompt_length:]
        # Compute log probabilities one row at a time to reduce peak memory.
        per_token_logps = []
        for logits_row, input_ids_row in zip(logits, input_ids):
            log_probs = logits_row.log_softmax(dim=-1, dtype=torch.float32)
            token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
            per_token_logps.append(token_log_prob)
        return torch.stack(per_token_logps)

    # Trainer "prepares" the inputs before calling `compute_loss`. It converts to tensor and move to device.
    # Since we preprocess the data in `compute_loss`, we need to override this method to skip this step.
    def _prepare_inputs(self, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return inputs

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        # Evaluation uses the same generation/reward path. There are no labels or logits to return.
        with torch.no_grad(), self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs)
        return loss.detach(), None, None

    def _render_prompt(self, example):
        prompt = example["prompt"]
        if self._is_qwen_vl and is_conversational(example):
            # Format only the chat here; the PIL image is passed separately to the processor.
            processor = self.processing_class
            if getattr(processor, "chat_template", None) is None:
                processor = processor.tokenizer
            text = processor.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        else:
            # Retain the legacy untemplated input, including SAT's flat base-model prompt.
            blocks = prompt[-1]["content"] if is_conversational(example) else prompt
            text = "<|vision_start|><|image_pad|><|vision_end|>" + blocks[-1]["text"].removeprefix("<image>")
        if self._is_qwen_vl and text.count(self.processing_class.image_token) != 1:
            raise ValueError("The Qwen2-VL chat template must render exactly one image placeholder per prompt.")
        return text

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("The GRPOTrainer does not support returning outputs")

        require_single_prompt(len(inputs))
        prompts = [x["prompt"] for x in inputs]
        reward_kwargs = expand_reward_inputs(inputs, self.num_generations)

        prompt_inputs = self.processing_class(
            text=[self._render_prompt(example) for example in inputs],
            images=[example["image"] for example in inputs],
            return_tensors="pt",
            padding=True,
            truncation=False,
            add_special_tokens=False,
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        prompt_length = prompt_ids.size(1)
        pixel_values, image_grid_thw = prompt_inputs["pixel_values"], prompt_inputs["image_grid_thw"]
        prompt_mm_ids = prompt_inputs.get("mm_token_type_ids") if hasattr(prompt_inputs, "get") else None
        if self._is_qwen_vl:
            if (
                pixel_values.ndim != 2
                or image_grid_thw.shape != (1, 3)
                or pixel_values.size(0) != image_grid_thw.prod().item()
            ):
                raise ValueError("Expected Qwen2-VL pixel_values [patches, dim] and image_grid_thw [1, 3].")

        if self.max_prompt_length is not None and prompt_length > self.max_prompt_length:
            raise ValueError(
                f"Processed prompt length {prompt_length} exceeds max_prompt_length={self.max_prompt_length}. "
                "Increase max_prompt_length, set it to None, or reduce max_pixels; "
                "truncation can remove visual tokens."
            )

        # Score exactly the same prefix used for generation. Sample separately so
        # each rollout receives the original image grid and can stop independently.
        completions_unpadded = []
        with unwrap_model_for_generation(model, self.accelerator) as unwrapped_model, torch.no_grad():
            was_training = unwrapped_model.training
            unwrapped_model.eval()  # Keep the generation cache even with gradient checkpointing enabled.
            try:
                for _ in range(self.num_generations):
                    sequence = unwrapped_model.generate(**prompt_inputs, generation_config=self.generation_config)
                    completions_unpadded.append(sequence[0, prompt_length:])
            finally:
                unwrapped_model.train(was_training)

        if any(completion.numel() == 0 for completion in completions_unpadded):
            raise ValueError("Qwen2-VL generation returned an empty completion.")
        pad_token_id = self.generation_config.pad_token_id
        completion_ids = pad_sequence(completions_unpadded, batch_first=True, padding_value=pad_token_id)
        device = completion_ids.device
        lengths = completion_ids.new_tensor([completion.numel() for completion in completions_unpadded])
        positions = torch.arange(completion_ids.size(1), device=device)
        completion_mask = positions.unsqueeze(0) < lengths.unsqueeze(1)
        eos_token_id = self.generation_config.eos_token_id
        if eos_token_id is not None:
            eos_ids = completion_ids.new_tensor(eos_token_id).reshape(-1)
            is_eos = (completion_ids.unsqueeze(-1) == eos_ids).any(dim=-1).long()
            completion_mask &= (is_eos.cumsum(dim=1) - is_eos) == 0  # Include the first EOS.

        prompt_completion_ids = torch.cat([prompt_ids.repeat(self.num_generations, 1), completion_ids], dim=1)
        attention_mask = torch.cat(
            [prompt_mask.repeat(self.num_generations, 1), completion_mask.to(prompt_mask.dtype)], dim=1
        )
        if self._is_qwen_vl:
            # Qwen-VL models consume concatenated patch rows, not a leading batch dimension.
            pixel_values = pixel_values.repeat(self.num_generations, 1)
        else:
            pixel_values = pixel_values.unsqueeze(0).repeat_interleave(self.num_generations, dim=0)
        image_grid_thw = image_grid_thw.repeat(self.num_generations, 1)
        mm_token_type_ids = None
        if prompt_mm_ids is not None:
            mm_token_type_ids = torch.cat(
                [prompt_mm_ids.repeat(self.num_generations, 1),
                 torch.zeros((self.num_generations, completion_ids.size(1)),
                             dtype=prompt_mm_ids.dtype, device=prompt_mm_ids.device)],
                dim=1,
            )
        scoring_inputs = (prompt_completion_ids, attention_mask, pixel_values, image_grid_thw, prompt_length, mm_token_type_ids)

        per_token_logps = self._get_per_token_logps(model, *scoring_inputs)
        with torch.no_grad():
            if self.ref_model is not None:
                ref_per_token_logps = self._get_per_token_logps(self.ref_model, *scoring_inputs)
            else:
                with self.accelerator.unwrap_model(model).disable_adapter():
                    ref_per_token_logps = self._get_per_token_logps(model, *scoring_inputs)

        # Mask padding before computing KL so it cannot contribute to loss or rewards.
        log_ratio = (ref_per_token_logps - per_token_logps).masked_fill(~completion_mask, 0)
        per_token_kl = torch.exp(log_ratio) - log_ratio - 1

        # Decode only sampled tokens through the first EOS, not the padding.
        completions = self.processing_class.batch_decode(
            completion_ids.masked_fill(~completion_mask, pad_token_id), skip_special_tokens=True
        )
        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]

        # Compute the rewards
        prompts = [prompt for prompt in prompts for _ in range(self.num_generations)]

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)
                with torch.inference_mode():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                output = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                scores = torch.as_tensor(output, dtype=torch.float32, device=device)
                if scores.shape != (len(completions),):
                    raise ValueError("A reward callback must return one score per completion")
                rewards_per_func[:, i] = scores

        # Weighted sum of reward callbacks (equal weights by default).
        rewards = (rewards_per_func * self.reward_weights.to(device)).sum(dim=1)

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

        # x - x.detach() allows for preserving gradients from x
        per_token_loss = torch.exp(per_token_logps - per_token_logps.detach()) * advantages.unsqueeze(1)
        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        valid_lengths = completion_mask.sum(dim=1)
        loss = (per_token_loss.masked_fill(~completion_mask, 0).sum(dim=1) / valid_lengths).mean()

        # Gather one metric row per input sample, not per rollout: Accelerate may
        # trim duplicated input samples from the last distributed evaluation batch.
        completion_length = self.accelerator.gather_for_metrics(valid_lengths.float().mean().unsqueeze(0))
        self._metrics["completion_length"].append(completion_length.mean().item())

        reward_per_func = self.accelerator.gather_for_metrics(rewards_per_func.mean(dim=0, keepdim=True)).mean(0)
        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = getattr(reward_func, "__name__", f"reward_{i}")
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        weighted_reward = (reward_per_func * self.reward_weights.to(reward_per_func.device)).sum()
        self._metrics["reward"].append(weighted_reward.item())
        self._metrics["reward_std"].append(self.accelerator.gather_for_metrics(std_grouped_rewards[:1]).mean().item())

        mean_kl = (per_token_kl.detach().sum(dim=1) / valid_lengths).mean().unsqueeze(0)
        self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())

        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:  # transformers<=4.46
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
        self,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        citation = textwrap.dedent(
            """\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao and Peiyi Wang and Qihao Zhu and Runxin Xu and Junxiao Song and Mingchuan Zhang and Y. K. Li and Y. Wu and Daya Guo},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            """
        )

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
            trainer_citation=citation,
            paper_title="DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models",
            paper_id="2402.03300",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
