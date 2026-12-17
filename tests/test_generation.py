"""Tests for the generation token budget."""

from unittest.mock import Mock, patch

import torch
from transformers import BatchEncoding

from src.generation import (
    MAX_CONTEXT_TOKENS,
    MAX_NEW_TOKENS,
    NO_INFORMATION,
    QwenGenerator,
)


def test_generate_drops_low_ranked_fragments_to_reserve_output() -> None:
    """Keep the complete question and leave the full output token budget."""
    prompt_budget = MAX_CONTEXT_TOKENS - MAX_NEW_TOKENS
    best_fragment = "Best source\n\n---\n\nContinued best source"
    question = "What does the source say? Include the final detail."

    def tokenize(prompt: str, *, return_tensors: str) -> BatchEncoding:
        """Model one excess token when the lower-ranked source is present."""
        assert return_tensors == "pt"
        length = prompt_budget + int("Extra source" in prompt)
        return BatchEncoding({"input_ids": torch.zeros((1, length))})

    def render(messages: list[dict[str, str]], **_: bool) -> str:
        """Expose the rendered message contents to the tokenizer stub."""
        return "\n".join(message["content"] for message in messages)

    tokenizer = Mock(side_effect=tokenize, eos_token_id=1)
    tokenizer.apply_chat_template.side_effect = render
    tokenizer.decode.return_value = "Grounded answer"
    model = Mock(device=torch.device("cpu"))
    model.generate.return_value = torch.zeros((1, prompt_budget + 1))

    with (
        patch("src.generation.AutoTokenizer.from_pretrained",
              return_value=tokenizer),
        patch("src.generation.AutoModelForCausalLM.from_pretrained",
              return_value=model),
    ):
        generator = QwenGenerator()
        answer = generator.generate(question, [best_fragment, "Extra source"])

    assert answer == "Grounded answer"
    assert tokenizer.call_count == 2
    assert "Extra source" in tokenizer.call_args_list[0].args[0]
    fitted_prompt = tokenizer.call_args.args[0]
    assert best_fragment in fitted_prompt
    assert question in fitted_prompt
    assert "Extra source" not in fitted_prompt
    assert "Answer using only the provided source fragments." in fitted_prompt
    model.generate.assert_called_once()
    generation_args = model.generate.call_args.kwargs
    assert generation_args["input_ids"].shape[1] == prompt_budget
    assert generation_args["max_new_tokens"] == MAX_NEW_TOKENS

    model.generate.reset_mock()
    assert generator.generate(question, ["Extra source"]) == NO_INFORMATION
    model.generate.assert_not_called()
