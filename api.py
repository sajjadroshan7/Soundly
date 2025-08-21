#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
این اسکریپت با استفاده از مدل‌های زبانی فارسی/چندزبانهِ میزبانی‌شده در Hugging Face (دانلود و اجرای محلی)
متن فارسی ورودی را پردازش می‌کند تا:
 1) نوع عملیات را تشخیص دهد: "ارسال" (transfer) یا "حذف" (delete/cancel)
 2) در صورت ارسال: شماره حساب مبدا/مقصد و مبلغ را استخراج کند
 3) در صورت حذف: شماره/شناسه تراکنش را استخراج کند

ویژگی‌ها:
- اجرای آفلاین پس از دانلود مدل (با توکن Hugging Face).
- خروجی ساخت‌یافته JSON.
- تقویت با الگوهای RegEx برای IBAN/شماره‌حساب/مبلغ/شناسه تراکنش.
- پشتیبانی از هر دو خانوادهٔ decoder-only (مثل LLaMA) و encoder-decoder (مثل T5/FLAN).

روش استفادهٔ سریع:
    pip install -U transformers accelerate bitsandbytes sentencepiece
    export HUGGINGFACE_HUB_TOKEN=<<توکن شما>>
    python fa_finop_extractor.py --model-id <MODEL_ID>

نمونهٔ مدل‌ها (بسته به دسترسی شما):
- چندزبانه دستورمحور (کیفیت خوب روی فارسی):
    meta-llama/Meta-Llama-3.1-8B-Instruct           (نیازمند دسترسی)
    Qwen/Qwen2.5-7B-Instruct                        (اغلب آزاد و چندزبانه)
- فارسی/چندزبانه سبک‌تر:
    google/flan-t5-base                             (چندزبانه، سبک)
    google/mt5-base                                 (چندزبانه، نیاز به prompt مناسب)

نکته: شناسهٔ دقیق مدل را مطابق دسترسی/سخت‌افزار خود انتخاب کنید. اگر مدل Seq2Seq باشد، task=\"text2text-generation\" و اگر decoder-only باشد، task=\"text-generation\" استفاده می‌شود.
"""

from __future__ import annotations
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    pipeline,
)

# -------------------------- RegEx helpers --------------------------
# IBAN ایران (IR + 24 رقم)
RE_IBAN = re.compile(r"\bIR\d{24}\b", re.IGNORECASE)
# شناسه تراکنش (سری ارقام 6 تا 20 رقمی)
RE_TXN = re.compile(r"\b(?:(?:شماره|شناسه)\s*(?:تراکنش|پیگیری)[:\-\s]*)?(\d{6,20})\b")
# مبلغ: عدد + (ریال|تومان|ت)
RE_AMOUNT = re.compile(r"\b(\d+[\d,\.\s]*)\s*(ریال|تومان|ت|tomans?|rial)s?\b", re.IGNORECASE)
# شماره‌حساب ساده (10 تا 20 رقم، غیر از IBAN)
RE_ACCT = re.compile(r"\b(?!IR)\d{10,20}\b", re.IGNORECASE)

@dataclass
class Extraction:
    action: str  # "ارسال" یا "حذف" یا "نامشخص"
    source_account: Optional[str] = None
    destination_account: Optional[str] = None
    amount: Optional[str] = None
    currency: Optional[str] = None
    transaction_id: Optional[str] = None
    confidence: float = 0.0

    def to_json(self) -> str:
        return json.dumps({
            "action": self.action,
            "source_account": self.source_account,
            "destination_account": self.destination_account,
            "amount": self.amount,
            "currency": self.currency,
            "transaction_id": self.transaction_id,
            "confidence": self.confidence,
        }, ensure_ascii=False)

# -------------------------- Prompt templates --------------------------
SYSTEM_PROMPT = (
    """
    شما یک استخراج‌گر اطلاعات مالی هستید. فقط JSON معتبر برگردانید و هیچ متن اضافی ننویسید.
    اسکیمای خروجی:
    {
      "action": "ارسال" | "حذف" | "نامشخص",
      "source_account": string|null,    // شماره حساب یا IBAN مبدا
      "destination_account": string|null, // شماره حساب یا IBAN مقصد
      "amount": string|null,            // فقط عدد نرمال‌شده بدون جداکننده هزار
      "currency": "ریال"|"تومان"|null,
      "transaction_id": string|null
    }

    قوانین:
    - اگر متن دربارهٔ حذف/لغو تراکنش است، action="حذف" و فقط transaction_id را پر کن؛ فیلدهای ارسال را null بگذار.
    - اگر دربارهٔ انتقال/واریز/ارسال پول است، action="ارسال" و فیلدهای مبدا/مقصد/مبلغ/واحد را پر کن.
    - اگر مطمئن نیستی، action="نامشخص" بده.
    - فقط JSON واحد چاپ کن.
    """
).strip()

USER_TEMPLATE = (
    """
    متن:
    ---
    {text}
    ---
    خروجی JSON:
    """
).strip()

# -------------------------- Model loader --------------------------

def load_pipeline(model_id: str):
    cfg = AutoConfig.from_pretrained(model_id, token=os.getenv("HUGGINGFACE_HUB_TOKEN"))
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=os.getenv("HUGGINGFACE_HUB_TOKEN"))
    is_seq2seq = getattr(cfg, "is_encoder_decoder", False)

    generate_kwargs = dict(
        max_new_tokens=256,
        do_sample=False,
        temperature=0.0,
        repetition_penalty=1.05,
    )

    if is_seq2seq:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            token=os.getenv("HUGGINGFACE_HUB_TOKEN"),
            device_map="auto",
        )
        pipe = pipeline("text2text-generation", model=model, tokenizer=tokenizer, **generate_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            token=os.getenv("HUGGINGFACE_HUB_TOKEN"),
            device_map="auto",
            torch_dtype=None,
        )
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, **generate_kwargs)
    return pipe, is_seq2seq

# -------------------------- LLM inference --------------------------

def ask_llm(pipe, is_seq2seq: bool, text: str) -> str:
    prompt = USER_TEMPLATE.format(text=text)
    if is_seq2seq:
        full = f"{SYSTEM_PROMPT}\n\n{prompt}"
        out = pipe(full)[0]["generated_text"]
    else:
        # سبک Chat/Instruction برای مدل‌های دیکودر-محور رایج
        # اگر مدل شما قالب ویژه‌ای دارد (مثل Qwen، Llama3)، اینجا مطابق آن قالب تنظیم کنید.
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        # ساده‌سازی: پیام‌ها را به سبک Llama-3 با tagها تبدیل می‌کنیم
        def to_chatml(msgs):
            s = ""
            for m in msgs:
                if m["role"] == "system":
                    s += f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n{m['content']}<|eot_id|>"
                elif m["role"] == "user":
                    s += f"<|start_header_id|>user<|end_header_id|>\n{m['content']}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n"
            return s
        prompt_text = to_chatml(messages)
        out = pipe(prompt_text)[0]["generated_text"][len(prompt_text):]
    return out

# -------------------------- JSON parsing & postprocess --------------------------

def first_json_block(s: str) -> Optional[str]:
    # پیدا کردن اولین بلاک JSON معتبر
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    candidate = s[start:end+1]
    # تلاش برای بستن براکت‌ها در صورت وجود متن اضافی وسط
    # اینجا ساده فرض می‌کنیم اولین {...} معتبر است
    # پاک‌سازی کاراکترهای کنترل احتمالی
    candidate = candidate.replace("\u0000", "")
    return candidate


def normalize_digits(s: str) -> str:
    # ارقام فارسی/عربی → لاتین
    trans = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
    return s.translate(trans)


def regex_hints(text: str) -> Dict[str, Optional[str]]:
    t = normalize_digits(text)
    iban = RE_IBAN.search(t)
    amount = RE_AMOUNT.search(t)
    txn = RE_TXN.search(t)

    # حساب‌ها: تلاش برای تشخیص مبدا/مقصد با کلمات کلیدی
    src = None
    dst = None
    # اول IBAN‌ها
    ibans = RE_IBAN.findall(t)
    if ibans:
        # با کلیدواژه‌ها تخصیص بده
        for m in RE_IBAN.finditer(t):
            span = m.span()
            window = t[max(0, span[0]-30): span[1]+30]
            if re.search(r"مبدا|از|برداشت از|حساب من", window):
                src = m.group(0)
            if re.search(r"مقصد|به|واریز به|برای", window):
                dst = m.group(0)
        if not src:
            src = ibans[0]
        if not dst and len(ibans) > 1:
            dst = ibans[1]
    else:
        # حساب‌های عددی ساده
        accounts = list(RE_ACCT.findall(t))
        if accounts:
            # تخصیص بر اساس قرینه کلمات کلیدی
            for m in RE_ACCT.finditer(t):
                acc = m.group(0)
                span = m.span()
                window = t[max(0, span[0]-30): span[1]+30]
                if not src and re.search(r"مبدا|از|برداشت از|حساب من", window):
                    src = acc
                if not dst and re.search(r"مقصد|به|واریز به|برای", window):
                    dst = acc
            if not src:
                src = accounts[0]
            if not dst and len(accounts) > 1:
                dst = accounts[1]

    amt_val = None
    curr = None
    if amount:
        raw_num, unit = amount.groups()
        raw_num = normalize_digits(raw_num)
        raw_num = re.sub(r"[\s,_.]", "", raw_num)
        if raw_num.isdigit():
            amt_val = raw_num
        curr = "تومان" if unit.lower().startswith("t") or unit == "ت" or unit == "تومان" else "ریال"

    return {
        "source_account": src,
        "destination_account": dst,
        "amount": amt_val,
        "currency": curr,
        "transaction_id": txn.group(1) if txn else None,
    }


def merge_outputs(llm_obj: Dict[str, Any], hints: Dict[str, Optional[str]]) -> Extraction:
    # ادغام محتوا با ارجحیت به LLM، و پرکردن مقادیر خالی از RegEx
    action = llm_obj.get("action") or "نامشخص"

    src = llm_obj.get("source_account") or hints.get("source_account")
    dst = llm_obj.get("destination_account") or hints.get("destination_account")
    amt = llm_obj.get("amount") or hints.get("amount")
    cur = llm_obj.get("currency") or hints.get("currency")
    txn = llm_obj.get("transaction_id") or hints.get("transaction_id")

    # اطمینان از نرمال‌سازی ارقام
    def norm(x):
        return normalize_digits(x) if isinstance(x, str) else x

    return Extraction(
        action=action,
        source_account=norm(src),
        destination_account=norm(dst),
        amount=norm(amt),
        currency=cur,
        transaction_id=norm(txn),
        confidence=0.8 if action in ("ارسال", "حذف") else 0.5,
    )

# -------------------------- Public API --------------------------

def extract(text: str, model_id: str) -> Extraction:
    """استخراج اطلاعات با ترکیب LLM و RegEx."""
    pipe, is_seq2seq = load_pipeline(model_id)
    raw = ask_llm(pipe, is_seq2seq, text)
    js = first_json_block(raw) or "{}"
    try:
        obj = json.loads(js)
    except Exception:
        obj = {}
    hints = regex_hints(text)
    result = merge_outputs(obj, hints)
    return result

# -------------------------- CLI --------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Persian Financial Operation Extractor")
    parser.add_argument("--model-id", required=False, default=os.getenv("MODEL_ID", "google/flan-t5-base"), help="شناسه مدل در Hugging Face")
    parser.add_argument("--text", required=False, help="متن ورودی. اگر ندهید از STDIN خوانده می‌شود.")
    args = parser.parse_args()

    text = args.text or sys.stdin.read()
    if not text.strip():
        print("متن خالی است.")
        sys.exit(1)

    ext = extract(text, args.model_id)
    print(ext.to_json())

    # نمونه‌ها:
    # python fa_finop_extractor.py --model-id Qwen/Qwen2.5-7B-Instruct --text "از حساب IR120540000000123456789012 پنج میلیون تومان به حساب IR980170000000987654321098 ارسال کن"
    # python fa_finop_extractor.py --text "تراکنش 938271645 را حذف کن"
