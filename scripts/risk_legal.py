"""Optional offline legal encoder experiment. Never used for serving or automatic selection."""
import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from backend.services.risk_release import CATEGORIES, LABELS, sha256
from scripts.risk_benchmark import diagnostics, fingerprint, summarize, versions, write_json
from scripts.risk_split import load_split
from scripts.train_risk_classifier import load_dataset, train_and_evaluate

MODEL = "ArchitRastogi/BGE-Small-LegalEmbeddings-USCode"
REVISION = "aa18202f36552b597cb58580e5523d6579be9ed3"
WEIGHTS = "388f8c1e405b00308d4d4db74006cf29576f0eb36eeeb9a39093b86e7743ee4b"


def load_encoder(directory):
    from transformers import BertModel, BertTokenizerFast

    if sha256((directory / "model.safetensors").read_bytes()) != WEIGHTS:
        raise ValueError("Unexpected BGE legal encoder weights")
    tokenizer = BertTokenizerFast.from_pretrained(directory, local_files_only=True)
    model = BertModel.from_pretrained(directory, local_files_only=True, use_safetensors=True)
    model.eval()
    return model, tokenizer


def encode_legal(model, tokenizer, texts):
    import torch
    with torch.inference_mode():
        chunks = []
        for start in range(0, len(texts), 16):
            inputs = tokenizer(texts[start:start + 16], max_length=512, padding=True,
                               truncation=True, return_tensors="pt")
            cls = model(**inputs).last_hidden_state[:, 0]
            chunks.append(torch.nn.functional.normalize(cls, dim=1).cpu().numpy())
    return np.vstack(chunks)


def fine_tune(model, tokenizer, texts, y, spec, output):
    """Single predeclared training schedule, no holdout-based stopping or selection."""
    import torch
    from torch import nn
    from copy import deepcopy
    # Cache activations from the frozen layers once. The final block is the only
    # trainable part of the encoder. Compute the mask in BERT's additive format.
    block = model.encoder.layer[-1]
    model.encoder.layer = model.encoder.layer[:-1]
    features, masks = [], []
    with torch.no_grad():
        for start in range(0, len(texts), 16):
            batch = tokenizer(texts[start:start + 16], padding=True, truncation=True,
                              max_length=512, return_tensors="pt")
            features.extend(model(**batch).last_hidden_state.unbind())
            masks.extend(batch.attention_mask.unbind())
    hidden = nn.utils.rnn.pad_sequence(features, batch_first=True)
    masks = nn.utils.rnn.pad_sequence(masks, batch_first=True)
    mask = (1 - masks[:, None, None, :].float()) * torch.finfo(hidden.dtype).min
    # Each seed starts from the same frozen encoder. Publish all trials.
    return [fit_block(deepcopy(block), hidden, mask, y, spec, seed, output)
            for seed in (42, 43, 44)]


def fit_block(block, hidden, mask, y, spec, seed, output):
    import torch
    from torch import nn
    from safetensors.torch import save_file
    torch.manual_seed(seed)
    train, test = spec["train"], spec["test"]
    head = nn.Linear(hidden.shape[2], len(CATEGORIES) * len(LABELS))
    targets = torch.tensor(np.searchsorted(LABELS, y[train]), dtype=torch.long)
    weights = torch.stack([torch.bincount(col, minlength=4).float().rsqrt() for col in targets.T])
    optimizer = torch.optim.AdamW([{"params": block.parameters(), "lr": 1e-4},
                                   {"params": head.parameters(), "lr": 1e-3}])

    def forward(indices):
        states = block(hidden[indices], attention_mask=mask[indices])[0]
        return head(states[:, 0]).reshape(-1, len(CATEGORIES), len(LABELS))

    block.train()
    for _ in range(3):
        for idx in torch.randperm(len(train)).split(16):
            scores = forward(torch.tensor(train)[idx])
            losses = [nn.functional.cross_entropy(scores[:, j], targets[idx, j], weight=weights[j])
                      for j in range(len(CATEGORIES))]
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            optimizer.step()
    block.eval()
    with torch.no_grad():
        logits = torch.cat([forward(idx) for idx in torch.tensor(test).split(16)])
        probs = torch.softmax(logits, -1).numpy()
    items = {cat: diagnostics(probs[:, j], y[test, j], test, spec["families"])
             for j, cat in enumerate(CATEGORIES)}
    checkpoint = output / f"legal_head_{seed}.safetensors"
    tensors = {f"block.{k}": v.contiguous() for k, v in block.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in head.state_dict().items()})
    save_file(tensors, str(checkpoint))
    return {"seed": seed, "epochs": 3, "calibrated": False,
            "checkpoint_sha256": sha256(checkpoint.read_bytes()),
            "mean": summarize(items), "categories": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help=f"local {MODEL} at {REVISION}")
    parser.add_argument("output", type=Path, help="new directory for results")
    parser.add_argument("--fine-tune", action="store_true", help="also train the final transformer block")
    args = parser.parse_args()
    rows, spec, folds = load_split()
    texts, y = load_dataset(rows)
    model, tokenizer = load_encoder(args.model)
    vectors = encode_legal(model, tokenizer, texts)
    test = spec["test"]
    with threadpool_limits(limits=1):
        models, encoders, metrics = train_and_evaluate(vectors, y, spec, folds, return_models=True)
    items = {}
    for j, cat in enumerate(CATEGORIES):
        if encoders[cat].classes_.tolist() != LABELS:
            raise ValueError("Unexpected label order")
        probs = models[cat].predict_proba(vectors[test])
        detail = diagnostics(probs, y[test, j], test, spec["families"])
        items[cat] = {**detail, "inner_severity_macro_f1": metrics[cat]["cv_score"],
                      "C": metrics[cat]["best_C"]}
    args.output.mkdir(parents=True)
    np.save(args.output / "legal_embeddings.npy", vectors, allow_pickle=False)
    result = {**fingerprint(spec), "encoder": MODEL, "encoder_revision": REVISION,
              "weight_sha256": WEIGHTS, "fit_versions": versions(),
              "train": len(spec["train"]), "test": len(test),
              "vectors_sha256": sha256((args.output / "legal_embeddings.npy").read_bytes()),
              "mean": summarize(items), "categories": items}
    if args.fine_tune:
        result["last_block_tuned"] = fine_tune(model, tokenizer, texts, y, spec, args.output)
        print([trial["mean"] for trial in result["last_block_tuned"]])
    write_json(args.output / "legal_comparison.json", result)
    print(result["mean"])


if __name__ == "__main__":
    main()
