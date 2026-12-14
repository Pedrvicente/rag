"""Answer generation with Qwen3-0.6B."""

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationMixin,
    PreTrainedTokenizerBase,
)
from .models import Chunk
import torch


def load_model(
    model_name: str = "Qwen/Qwen3-0.6B"
        ) -> tuple[PreTrainedTokenizerBase, GenerationMixin]:

    """load the model"""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float32
    )
    if not isinstance(model, GenerationMixin):
        raise ValueError(f"{model_name} cannot generate text")

    return tokenizer, model


def build_context(chunks: list[Chunk]) -> str:

    """Join chunk texts into one context string, up to 6000 characters."""
    count: int = 0
    parts: list[str] = []
    for chunk in chunks:
        if count + len(chunk.text) > 6000:
            break
        parts.append(f"[Source: {chunk.file_path}]\n{chunk.text}")
        count += len(chunk.text)
    return "\n\n".join(parts)


def generate_answer(question: str,
                    chunks: list[Chunk],
                    tokenizer: PreTrainedTokenizerBase,
                    model: GenerationMixin,
                    max_new_tokens: int = 128,
                    ) -> str:
    """Generate an answer to the question from the given chunks."""

    SYSTEM_PROMPT = (
        "You are an assistant that answers questions "
        "about the vLLM codebase.\n"
        "Rules:\n"
        "- Answer the question directly in the first sentence.\n"
        "- Use only facts from the provided context; do not invent anything.\n"
        "- Be concrete: name the exact parameters, functions, classes, "
        "commands or endpoints from the context.\n"
        "- Do not describe or summarise the context itself "
        "(never start with 'The context').\n"
        "- Keep the answer short: at most 4 sentences.\n"
        "- If the context does not contain the answer, reply exactly: "
        "\"I don't know based on the provided context.\""
    )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n{build_context(chunks)}"
                       f"\n\nQuestion: {question}"
                       "\n\nAnswer only if the context answers this exact "
                       "question. Otherwise reply exactly: "
                       "\"I don't know based on the provided context.\"",
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=max_new_tokens)
    if not isinstance(output, torch.Tensor):
        output = output.sequences

    prompt_len = len(inputs["input_ids"][0])
    answer_tokens = output[0][prompt_len:]

    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    if isinstance(answer, list):
        answer = " ".join(answer)
    return answer.strip()
