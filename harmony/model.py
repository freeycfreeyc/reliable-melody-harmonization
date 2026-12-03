"""모델 생성·불러오기와 장치 선택."""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

N_POSITIONS = 640  # 8마디 모델 기본값 (최장 시퀀스 약 600토큰). 32마디 긴 문맥 모델은 --n-positions 2048
                   # (train_long 최장 1,883토큰, CLAUDE.md 6.2절)
SIZES = {
    "tiny": dict(n_layer=2, n_embd=128, n_head=4),   # 동작 확인용
    "small": dict(n_layer=6, n_embd=384, n_head=6),  # 기본 (약 11M 파라미터)
}


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(tok, size="small", dropout=0.1, n_positions=N_POSITIONS):
    config = GPT2Config(
        vocab_size=len(tok), n_positions=n_positions,
        bos_token_id=tok.bos_id, eos_token_id=tok.eos_id, pad_token_id=tok.pad_id,
        resid_pdrop=dropout, embd_pdrop=dropout, attn_pdrop=dropout,
        **SIZES[size],
    )
    return GPT2LMHeadModel(config)


def load_model(path, device):
    model = GPT2LMHeadModel.from_pretrained(path)
    return model.to(device).eval()


def load_checkpoint(path, device):
    """(모델, 그 모델에 맞는 토크나이저)."""
    from harmony.tokenizer import Tokenizer
    return load_model(path, device), Tokenizer.load(path)
