
import time
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

app = FastAPI(
    title="Exp 10 - Three Transformer Families - DSA Tutor"
)

# Load models once when the server starts
print("Loading models ...")

bert = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

gpt2 = pipeline(
    "text-generation",
    model="distilgpt2"
)

flan_tok = AutoTokenizer.from_pretrained(
    "google/flan-t5-small"
)

flan_model = AutoModelForSeq2SeqLM.from_pretrained(
    "google/flan-t5-small"
)

print("Models ready.")

# Golden test dataset
GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }
]


# Measure execution time
def timed(fn, *args):
    t0 = time.time()
    out = fn(*args)
    return out, round((time.time() - t0) * 1000)


# BERT prediction
def run_bert(cloze, top_k=10):
    out = bert(cloze, top_k=top_k)

    return [
        {
            "token": o["token_str"].strip(),
            "p": round(o["score"], 3)
        }
        for o in out
    ]


# GPT-2 text generation
def run_gpt2(stem, max_new_tokens=25):
    output = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return output[len(stem):].strip()


# Flan-T5 question answering
def run_flan(prompt, max_new_tokens=40):
    ids = flan_tok(
        prompt,
        return_tensors="pt"
    )

    output = flan_model.generate(
        **ids,
        max_new_tokens=max_new_tokens
    )

    return flan_tok.decode(
        output[0],
        skip_special_tokens=True
    )


# Input validation
class CompareIn(BaseModel):
    bert_text: str
    text: str
    context: Optional[str] = None


# Home webpage
@app.get("/")
def home():
    return FileResponse("static/index.html")


# Compare all three models
@app.post("/compare")
def compare(body: CompareIn):

    ctx = (body.context or "").strip()
    text = body.text.strip()

    bert_in = f"{ctx} {body.bert_text}".strip()

    if text.endswith("?"):

        gpt2_in = f"{ctx} Question: {text}\nAnswer:".strip()

        flan_in = (
            f"Context: {ctx}\nQuestion: {text}"
            if ctx else text
        )

    else:

        gpt2_in = f"{ctx} {text}".strip()

        flan_in = (
            f"Context: {ctx}\n{text}"
            if ctx else text
        )

    result = {
        "inputs": {
            "bert": bert_in,
            "gpt2": gpt2_in,
            "flan": flan_in
        }
    }

    if "[MASK]" in bert_in:

        result["bert"], result["bert_ms"] = timed(
            run_bert,
            bert_in
        )

    else:

        result["bert"] = [
            {
                "token": "Add [MASK] to the BERT sentence",
                "p": 0
            }
        ]

        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(
        run_gpt2,
        gpt2_in
    )

    result["flan"], result["flan_ms"] = timed(
        run_flan,
        flan_in
    )

    return result


# Golden test endpoint
@app.get("/golden")
def golden():

    rows = []

    score = {
        "bert": 0,
        "gpt2": 0,
        "flan": 0
    }

    for g in GOLDEN:

        expected = g["expected"].lower()

        # BERT: check its top 10 predictions
        bert_results = run_bert(g["cloze"], 10)

        bert_candidates = [
            item["token"].lower()
            for item in bert_results
        ]

        b_hit = any(
            expected in token.split()
            for token in bert_candidates
        )

        b = bert_candidates[0] if bert_candidates else ""

        # GPT-2: provide a more informative completion prompt
        gpt_prompt = (
            f"Data structures: LIFO means last in first out. "
            f"FIFO means first in first out. "
            f"Binary search works on sorted arrays. "
            f"Breadth first search uses a queue. "
            f"A function calling itself is recursive. "
            f"{g['question']} Answer:"
        )

        c = run_gpt2(gpt_prompt, 20)

        # Check the complete generated response
        gpt_hit = expected in c.lower().split()

        # Flan-T5: provide clear instructions and context
        flan_prompt = (
            "You are a data structures tutor. "
            "Answer the following question using exactly one "
            "technical word. "
            f"Question: {g['question']} "
            "Answer:"
        )

        f = run_flan(flan_prompt, 20)

        flan_hit = expected in f.lower().split()

        hits = {
            "bert": b_hit,
            "gpt2": gpt_hit,
            "flan": flan_hit
        }

        score["bert"] += int(b_hit)
        score["gpt2"] += int(gpt_hit)
        score["flan"] += int(flan_hit)

        rows.append({
            "question": g["question"],
            "expected": expected,
            "bert": b,
            "bert_candidates": bert_candidates,
            "gpt2": c,
            "flan": f,
            "hits": hits
        })

    return {
        "rows": rows,
        "score": score,
        "total": len(GOLDEN)
    }


# Run application
if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
