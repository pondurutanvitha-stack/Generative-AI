
import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

OUT = "outputs"


def clean(tok):
    return tok.replace("Ġ", "").replace("Ċ", "\\n")


def get_attn(name, text, gpt2_bos=True):
    tok = AutoTokenizer.from_pretrained(name)

    model = AutoModel.from_pretrained(
        name,
        output_attentions=True,
        attn_implementation="eager"
    ).eval()

    ids = tok(text, return_tensors="pt")

    # Add BOS token for GPT-2
    if "gpt2" in name and gpt2_bos:
        bos = torch.tensor([[tok.bos_token_id]])
        ids["input_ids"] = torch.cat(
            [bos, ids["input_ids"]], dim=1
        )
        ids["attention_mask"] = torch.ones_like(
            ids["input_ids"]
        )

    with torch.no_grad():
        out = model(**ids)

    tokens = [
        clean(t)
        for t in tok.convert_ids_to_tokens(ids["input_ids"][0])
    ]

    attn = torch.stack(out.attentions).squeeze(1).numpy()

    return tokens, attn


def plot_head(tokens, attn, layer, head, title, ax=None):
    show = ax is None

    if show:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(attn[layer, head], cmap="viridis")

    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)

    ax.set_yticks(range(len(tokens)))
    ax.set_yticklabels(tokens, fontsize=7)

    ax.set_title(f"{title} L{layer} H{head}", fontsize=9)

    if show:
        plt.tight_layout()

    return ax


def plot_layer_grid(tokens, attn, layer, title, fname):
    heads = attn.shape[1]

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    for h, ax in enumerate(axes.flat[:heads]):
        plot_head(tokens, attn, layer, h, title, ax)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close(fig)


def plot_layer_mean(tokens, attn, title, fname):
    layers = attn.shape[0]

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    for l, ax in enumerate(axes.flat[:layers]):
        ax.imshow(attn[l].mean(0), cmap="viridis")

        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=90, fontsize=6)

        ax.set_yticks(range(len(tokens)))
        ax.set_yticklabels(tokens, fontsize=6)

        ax.set_title(
            f"{title} layer {l} (mean of heads)",
            fontsize=9
        )

    plt.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=130)
    plt.close(fig)


def causal_check(attn):
    """Fraction of attention mass above the diagonal."""
    n = attn.shape[-1]

    upper = np.triu(np.ones((n, n)), k=1)

    return float((attn * upper).sum() / attn.sum())


def first_token_share(attn):
    """Mean attention each layer places on token 0."""
    return attn[..., 0].mean(axis=(1, 2))


def main():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--text",
        default="The cat sat on the mat because it was tired."
    )

    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--head", type=int, default=3)

    a = p.parse_args()

    os.makedirs(OUT, exist_ok=True)

    results = {}

    for name, label in [
        ("bert-base-uncased", "BERT"),
        ("gpt2", "GPT-2")
    ]:

        tokens, attn = get_attn(name, a.text)

        results[label] = (tokens, attn)

        print(
            f"{label}: tokens={tokens}  attn shape={attn.shape}"
        )

        print(
            f"  mass above diagonal: {causal_check(attn):.4f}"
        )

        print(
            "  mean attention to first token per layer:",
            np.round(first_token_share(attn), 3)
        )

        i = [t.lower() for t in tokens].index("it")

        for t, w in zip(tokens, attn[a.layer, a.head, i]):
            print(f"  it -> {t:15s} {w:.3f}")

        fig, ax = plt.subplots(figsize=(6, 6))

        plot_head(tokens, attn, a.layer, a.head, label, ax)

        plt.tight_layout()
        fig.savefig(
            f"{OUT}/{label}_single_head.png",
            dpi=130
        )
        plt.close(fig)

        plot_layer_grid(
            tokens,
            attn,
            a.layer,
            label,
            f"{label}_layer{a.layer}_all_heads.png"
        )

        plot_layer_mean(
            tokens,
            attn,
            label,
            f"{label}_mean_per_layer.png"
        )

    # Side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))

    for ax, (label, (tokens, attn)) in zip(
        axes, results.items()
    ):
        plot_head(tokens, attn, a.layer, a.head, label, ax)

    plt.tight_layout()
    fig.savefig(f"{OUT}/side_by_side.png", dpi=130)
    plt.close(fig)

    print(f"Saved figures to ./{OUT}")


if __name__ == "__main__":
    main()
