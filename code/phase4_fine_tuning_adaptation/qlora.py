"""Module 4.3 — PEFT: LoRA and QLoRA

GenAI Mastery Track · Phase 4
Reference implementation from the phase notes. Some snippets are
illustrative rather than complete programs — the surrounding argument
is in phases/phase-4-*.html.
"""

def vram_gb(params_b, bits=4, lora_r=16, batch=1, seqlen=2048, layers=32, hidden=4096):
    """Rough QLoRA training footprint. Activations dominate more than people expect."""
    base       = params_b * 1e9 * bits / 8 / 1e9              # quantized base weights
    adapters   = params_b * 1e9 * 0.002 * 2 / 1e9             # ~0.2% trainable, bf16
    optimizer  = adapters * 4                                  # Adam states on adapters only
    activations = batch * seqlen * hidden * layers * 2 * 2 / 1e9   # w/ checkpointing
    return round(base + adapters + optimizer + activations, 1)

vram_gb(7,  bits=4)              # ~7 GB   -> a 12 GB consumer card is comfortable
vram_gb(70, bits=4, layers=80, hidden=8192)   # ~48 GB  -> one A100/H100
vram_gb(7,  bits=16)             # ~18 GB  -> LoRA without quantization


# --- Minimal QLoRA config. Every line here is a decision, not boilerplate. ---
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
import torch

bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",              # NF4, not plain fp4
    bnb_4bit_use_double_quant=True,          # quantize the quant constants
    bnb_4bit_compute_dtype=torch.bfloat16,   # compute in bf16, store in 4-bit
)

model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                            device_map="auto")
model.config.use_cache = False               # incompatible with grad checkpointing
model.gradient_checkpointing_enable()

lora = LoraConfig(
    r=16,
    lora_alpha=32,                            # alpha = 2r
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj",   # attention
                    "gate_proj","up_proj","down_proj"],       # AND the MLP
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()            # expect ~0.1–1% trainable
