"""generate.py —— 加载训练好的模型，输入文字，输出文字

运行:
    python generate.py
    python generate.py --prompt 床前 --max_new 40
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from min_model import MinTransformer
from min_tokenize import MinTokenizer

HERE = Path(__file__).parent
torch.manual_seed(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", default="春眠不觉晓")
    parser.add_argument("--max_new", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=10)
    args = parser.parse_args()

    tok = MinTokenizer.load(HERE / "tokenizer.json")
    ckpt = torch.load(HERE / "min_transformer.pt", weights_only=True)
    model = MinTransformer(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    prompt_ids = torch.tensor(
        [tok.encode(args.prompt, add_bos=False, add_eos=False)], dtype=torch.long
    )
    out = model.generate(
        prompt_ids,
        max_new_tokens=args.max_new,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print(args.prompt + tok.decode(out[0, prompt_ids.shape[1] :].tolist()))


if __name__ == "__main__":
    main()
