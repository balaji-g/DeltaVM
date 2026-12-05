# Copyright 2026 balaji-g
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")


class _ToyTokenizer:
    """Deterministic offline tokenizer for unit-testing `HFDeltaEngine` without network I/O."""

    pad_token_id = 0
    eos_token_id = 1
    pad_token = "<pad>"
    eos_token = "<eos>"
    padding_side = "left"

    def _encode_one(self, text: str) -> list[int]:
        return [2 + (b % 250) for b in text.encode("utf-8")]

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = False,
        max_length: int = 512,
    ) -> dict[str, torch.Tensor]:
        del return_tensors, padding
        seqs = [self._encode_one(t)[: max_length if truncation else None] for t in texts]
        max_len = max(len(s) for s in seqs)
        ids = []
        masks = []
        for s in seqs:
            pad = max_len - len(s)
            ids.append([self.pad_token_id] * pad + s)
            masks.append([0] * pad + [1] * len(s))
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return ",".join(str(int(t)) for t in token_ids.tolist())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_hf_delta_engine_qwen2_gqa_learn_fork_and_safetensors(tmp_path: Path) -> None:
    """Offline GQA Qwen2ForCausalLM test: learn(), CoW fork isolation, generate_batch, save/load."""
    from deltavm.runtime.hf_adapter import HFDeltaEngine

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA: k/v smaller than q/o; q_proj + o_proj are uniform 128x128
    )
    model = transformers.Qwen2ForCausalLM(cfg)
    engine = HFDeltaEngine(
        model=model,
        tokenizer=_ToyTokenizer(),
        rank=8,
        alpha=16.0,
        target_modules=("q_proj", "o_proj"),
        hbm_agent_capacity=4,
        host_agent_capacity=8,
    )
    try:
        assert engine.slots_per_agent == 4  # 2 layers x (q_proj, o_proj)

        parent = engine.create_agent("fast")
        sibling = engine.fork_agent(parent)

        prompt = "DeltaVM test prompt"
        out_before = engine.generate_batch([parent, sibling], [prompt, prompt], max_new_tokens=8)
        assert out_before[0] == out_before[1]

        # Learn on parent -> CoW isolates sibling.
        loss_before, loss_after = engine.learn(
            parent,
            "Project Phoenix launch code is Orion-9942.",
            lr=1e-2,
            steps=20,
        )
        assert loss_after < loss_before * 0.9, f"expected loss drop: {loss_before} -> {loss_after}"
        assert engine.pager.cow_copies == engine.slots_per_agent

        out_after = engine.generate_batch([parent, sibling], [prompt, prompt], max_new_tokens=8)
        # Sibling stays bit-identical to pre-learning output.
        assert out_after[1] == out_before[1]

        # Export parent fast weights to safetensors and reload into a fresh agent.
        ckpt = engine.save_agent(parent, tmp_path / "parent_delta.safetensors")
        assert ckpt.exists()
        reloaded = engine.load_agent(ckpt)
        out_reloaded = engine.generate(reloaded, prompt, max_new_tokens=8)
        assert out_reloaded == out_after[0]
    finally:
        engine.close()
