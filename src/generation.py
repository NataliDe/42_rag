"""Generate RAG answers using Qwen3-0.6B."""

import torch

from transformers import AutoModelForCausalLM, AutoTokenizer

from src.context import CONTEXT_SEPARATOR


MODEL_NAME = "Qwen/Qwen3-0.6B"

MAX_CONTEXT_TOKENS = 8192
MAX_NEW_TOKENS = 512

NO_INFORMATION = (
    "Insufficient information in the retrieved sources."
)


class QwenGenerator:
    """Generate answers based on retrieved context."""

    def __init__(self) -> None:
        """Load the Qwen model and tokenizer once."""

        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_NAME
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            device_map="auto",
        )

        self.model.eval()

    def _render_prompt(self, question: str, context: str) -> str:
        """Render the question and context with the Qwen chat template."""
        system_message = (
            "You are a helpful assistant answering questions "
            "about the vLLM codebase. "
            "Answer using only the provided source fragments. "
            "Do not invent information. "
            "If the sources do not contain enough information, "
            "clearly state that the answer is not available. "
            "Keep your answer clear and concise."
        )

        user_message = (
            f"Source fragments:\n{context}\n\n"
            f"Question:\n{question}"
        )

        messages = [
            {
                "role": "system",
                "content": system_message,
            },
            {
                "role": "user",
                "content": user_message,
            },
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if not isinstance(prompt, str):
            raise ValueError("Expected one rendered prompt")
        return prompt

    def generate(self, question: str, context: str | list[str]) -> str:
        """Generate an answer from the highest-ranked fragments that fit.

        Args:
            question: Full user question to include in the prompt.
            context: One text block or separate fragments, best first.

        Returns:
            Generated answer or the fallback if no fragment fits.
        """
        fragments = [context] if isinstance(context, str) else context
        fragments = [fragment for fragment in fragments if fragment.strip()]
        prompt_budget = MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS

        for count in range(len(fragments), 0, -1):
            prompt = self._render_prompt(
                question, CONTEXT_SEPARATOR.join(fragments[:count])
            )
            inputs = self.tokenizer(prompt, return_tensors="pt")
            prompt_length = inputs["input_ids"].shape[1]
            if prompt_length <= prompt_budget:
                break
        else:
            return NO_INFORMATION

        inputs = inputs.to(self.model.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated_ids = output_ids[0][prompt_length:]

        answer = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        )
        if not isinstance(answer, str):
            raise ValueError("Expected one decoded answer")

        return answer.strip() or NO_INFORMATION
