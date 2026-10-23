"""
 text_classifier.py
    - cold start
    input: "프로그램명", "프로그램주제", "프로그램 소개", "프로그램 태그"
    class: 학년(5클래스) / 전공(66) / 단과대학(15)
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import classification_report
import numpy as np
import pandas as pd
from typing import Dict

MODEL_NAME = "beomi/KcELECTRA-base-v2022"  # KcBERT 대체로 널리 쓰임 (한국어 댓글 코퍼스)
MAX_LEN = 128
BATCH_SIZE = 16
LR = 3e-5
EPOCHS = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def build_text(df: pd.DataFrame) -> pd.Series:
    cols = ["프로그램명", "프로그램주제", "프로그램 소개", "프로그램 태그"]
    exists = [c for c in cols if c in df.columns]
    return (df[exists].fillna("").agg(" ".join, axis=1)).str.strip()

class ProgramDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels.values if isinstance(labels, pd.Series) else labels
        self.tokenizer = tokenizer
    def __len__(self): return len(self.texts)
    def __getitem__(self, i):
        enc = self.tokenizer(
            str(self.texts[i]),
            truncation=True, padding="max_length",
            max_length=MAX_LEN, return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item

class TextClassifier(nn.Module):
    def __init__(self, num_labels: int):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.backbone.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden, num_labels)
        )
    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        pooled = out.last_hidden_state[:, 0]  # [CLS]
        logits = self.classifier(pooled)
        loss = None
        if labels is not None:
            loss = nn.CrossEntropyLoss()(logits, labels)
        return {"loss": loss, "logits": logits}

def _prepare_split(df: pd.DataFrame, label_col: str, tokenizer):
    from sklearn.model_selection import train_test_split
    texts = build_text(df)
    y = df[label_col].astype("category").cat.codes  # 문자열 라벨 → 코드화
    idx2label = dict(enumerate(df[label_col].astype("category").cat.categories))
    X_train, X_val, y_train, y_val = train_test_split(texts, y, test_size=0.2, stratify=y, random_state=42)
    ds_tr = ProgramDataset(X_train.tolist(), y_train, tokenizer)
    ds_va = ProgramDataset(X_val.tolist(), y_val, tokenizer)
    return ds_tr, ds_va, idx2label

def train_one_head(df: pd.DataFrame, label_col: str) -> Dict:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    ds_tr, ds_va, idx2label = _prepare_split(df, label_col, tokenizer)
    model = TextClassifier(num_labels=len(idx2label)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    def loop(loader, train=True):
        model.train() if train else model.eval()
        losses, preds, gts = [], [], []
        for batch in loader:
            for k in ["input_ids","attention_mask","token_type_ids","labels"]:
                if k in batch: batch[k] = batch[k].to(DEVICE)
            with torch.set_grad_enabled(train):
                out = model(**{k:batch[k] for k in ["input_ids","attention_mask","token_type_ids","labels"] if k in batch})
                if train:
                    opt.zero_grad()
                    out["loss"].backward()
                    opt.step()
            if out["loss"] is not None: losses.append(out["loss"].item())
            logits = out["logits"].detach().cpu().numpy()
            preds.extend(np.argmax(logits, axis=1))
            gts.extend(batch["labels"].detach().cpu().numpy())
        return (np.mean(losses) if losses else 0.0), np.array(preds), np.array(gts)

    tr_loader = DataLoader(ds_tr, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader = DataLoader(ds_va, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    best = {"model_state": None, "report": None}
    best_f1 = -1
    for _ in range(EPOCHS):
        loop(tr_loader, train=True)
        _, p, g = loop(va_loader, train=False)
        rep = classification_report(g, p, output_dict=True, zero_division=0)
        macro_f1 = rep["macro avg"]["f1-score"]
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best["model_state"] = {k:v.cpu() for k,v in model.state_dict().items()}
            best["report"] = rep

    # 최종 산출물
    return {
        "state_dict": best["model_state"],
        "idx2label": idx2label,
        "label_col": label_col,
        "report": best["report"],
        "tokenizer_name": MODEL_NAME
    }

def predict_labels(df_new: pd.DataFrame, checkpoints: Dict):
    # checkpoints 예: {"학년": ckpt1, "전공": ckpt2, "단과": ckpt3}
    outs = {}
    for task, ckpt in checkpoints.items():
        tok = AutoTokenizer.from_pretrained(ckpt["tokenizer_name"])
        ds = ProgramDataset(build_text(df_new).tolist(), labels=[0]*len(df_new), tokenizer=tok)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
        model = TextClassifier(num_labels=len(ckpt["idx2label"]))
        model.load_state_dict(ckpt["state_dict"])
        model.to(DEVICE).eval()
        preds = []
        for batch in loader:
            for k in ["input_ids","attention_mask","token_type_ids"]:
                batch[k] = batch[k].to(DEVICE)
            with torch.no_grad():
                logits = model(**batch)["logits"].detach().cpu().numpy()
            preds.extend(np.argmax(logits, axis=1))
        # 코드 → 라벨
        idx2label = ckpt["idx2label"]
        outs[task] = [idx2label[i] for i in preds]
    return pd.DataFrame(outs, index=df_new.index)
