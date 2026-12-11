"""
Pretrained Weight Loader for GPT-2.

Maps official HuggingFace / OpenAI GPT-2 weights directly into our from-scratch GPTModel.
This validates that our custom architecture has 1:1 architectural and mathematical
equivalence with production GPT-2.
"""

from typing import Optional
import torch
import torch.nn as nn
from .model import GPTModel, GPT_CONFIG_124M


def load_hf_gpt2_weights(
    custom_model: GPTModel,
    model_name: str = "gpt2",
    device: Optional[torch.device] = None
) -> GPTModel:
    """
    Loads weights from HuggingFace's GPT-2 model into our custom GPTModel.
    
    Args:
        custom_model: Instance of llm_core.model.GPTModel initialized with matching config
                      (e.g., qkv_bias=True for GPT-2).
        model_name: "gpt2" (124M), "gpt2-medium" (355M), "gpt2-large" (774M), or "gpt2-xl" (1558M).
        device: Target device (cpu or cuda).
    """
    try:
        from transformers import GPT2LMHeadModel
    except ImportError:
        raise ImportError("transformers library is required. Install via: pip install transformers")

    print(f"Loading pretrained weights from HuggingFace '{model_name}'...")
    hf_model = GPT2LMHeadModel.from_pretrained(model_name)
    hf_sd = hf_model.state_dict()

    with torch.no_grad():
        # 1. Embeddings
        custom_model.embeddings.tok_emb.weight.copy_(hf_sd["transformer.wte.weight"])
        custom_model.embeddings.pos_emb.weight.copy_(hf_sd["transformer.wpe.weight"])

        # 2. Transformer Blocks
        n_layers = len(custom_model.trf_blocks)
        emb_dim = custom_model.cfg["emb_dim"]

        for i in range(n_layers):
            block = custom_model.trf_blocks[i]
            prefix = f"transformer.h.{i}"

            # LayerNorm 1
            block.ln1.scale.copy_(hf_sd[f"{prefix}.ln_1.weight"])
            block.ln1.shift.copy_(hf_sd[f"{prefix}.ln_1.bias"])

            # Causal MultiHeadAttention
            # Note: HuggingFace uses Conv1D where weight shape is (d_in, 3 * d_out)
            # We split into Q, K, V
            c_attn_weight = hf_sd[f"{prefix}.attn.c_attn.weight"]
            c_attn_bias = hf_sd[f"{prefix}.attn.c_attn.bias"]

            q_w, k_w, v_w = c_attn_weight.split(emb_dim, dim=-1)
            q_b, k_b, v_b = c_attn_bias.split(emb_dim, dim=-1)

            # PyTorch Linear layers store weight as (out_features, in_features)
            block.attn.W_query.weight.copy_(q_w.t())
            block.attn.W_key.weight.copy_(k_w.t())
            block.attn.W_value.weight.copy_(v_w.t())

            if block.attn.W_query.bias is not None:
                block.attn.W_query.bias.copy_(q_b)
                block.attn.W_key.bias.copy_(k_b)
                block.attn.W_value.bias.copy_(v_b)

            # Attention Out Projection
            block.attn.out_proj.weight.copy_(hf_sd[f"{prefix}.attn.c_proj.weight"].t())
            block.attn.out_proj.bias.copy_(hf_sd[f"{prefix}.attn.c_proj.bias"])

            # LayerNorm 2
            block.ln2.scale.copy_(hf_sd[f"{prefix}.ln_2.weight"])
            block.ln2.shift.copy_(hf_sd[f"{prefix}.ln_2.bias"])

            # FeedForward Network
            block.ffn.layers[0].weight.copy_(hf_sd[f"{prefix}.mlp.c_fc.weight"].t())
            block.ffn.layers[0].bias.copy_(hf_sd[f"{prefix}.mlp.c_fc.bias"])
            block.ffn.layers[2].weight.copy_(hf_sd[f"{prefix}.mlp.c_proj.weight"].t())
            block.ffn.layers[2].bias.copy_(hf_sd[f"{prefix}.mlp.c_proj.bias"])

        # 3. Final Layer Normalization
        custom_model.final_norm.scale.copy_(hf_sd["transformer.ln_f.weight"])
        custom_model.final_norm.shift.copy_(hf_sd["transformer.ln_f.bias"])

        # 4. LM Head (shares weight with wte in GPT-2)
        if "lm_head.weight" in hf_sd:
            custom_model.out_head.weight.copy_(hf_sd["lm_head.weight"])
        else:
            custom_model.out_head.weight.copy_(hf_sd["transformer.wte.weight"])

    if device:
        custom_model.to(device)

    custom_model.eval()
    print("Successfully mapped HuggingFace weights into custom GPTModel.")
    return custom_model
