import os
import sys
import wandb

import torch
import argparse
from tqdm import tqdm
import torch
import torch.nn as nn
import pandas as pd


from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, 
                          Trainer, TrainingArguments, get_cosine_schedule_with_warmup, 
                          get_linear_schedule_with_warmup,EarlyStoppingCallback,AutoConfig)
from trl import SFTTrainer, SFTConfig
from trl import GRPOConfig, GRPOTrainer
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, TaskType

from src.utils import set_random_seed,  preprocess_logits_for_metrics
from src.arg_parser import get_args
from src.reward_function_no_self_kor import (format_reward_func, correctness_reward_func, soft_no_rethink_format_reward_func) # 포맷팅 보상함수
# from src.reward_function_self_kor import choice_reward_func, short_answer_reward_func, descriptive_answer_reward_func, sequential_order_reward_func # 각 문제유형별 보상함수

from transformers import TrainerCallback, TrainerState, TrainerControl
import logging
from datetime import datetime, timezone, timedelta
from datasets import Dataset
from src.data_CoT_no_rethink_kor import CustomDataset
from dataclasses import dataclass
from typing import Dict, List, Tuple

from util.load_model import init_model, load_unsloth_model

import random
import re
import multiprocessing

import torch.nn.functional as F

import argparse
import json
from tqdm import tqdm
import torch
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
torch.autograd.set_detect_anomaly(True)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"


def extract_answer_ids(tokenizer, output_text):
    match = re.search(r"<정답>(.*?)</정답>", output_text, re.DOTALL)
    if not match:
        return None
    answer_text = match.group(1).strip()
    return answer_text

def compute_logprob_sum(model, input_ids, output_ids):
    with torch.no_grad():
        logits = model(input_ids.unsqueeze(0)).logits[0]  # [L, V]
        log_probs = F.log_softmax(logits, dim=-1)
        selected = log_probs[range(len(output_ids)), output_ids]
        return selected.sum().item()


def compute_self_certainty(model, input_ids, output_ids):
    V = model.config.vocab_size
    total_kl = 0.0
    o_len = output_ids.size(0)

    for i in range(1, o_len):
        context = torch.cat([input_ids, output_ids[:i]])
        with torch.no_grad():
            logits = model(context.unsqueeze(0)).logits[0, -1]
            probs = F.softmax(logits, dim=-1)
        uniform = torch.full_like(probs, 1.0 / V)
        kl = torch.sum(probs * (probs.log() - uniform.log()))
        total_kl += kl.item()

    return -total_kl / (o_len * V)

class CustomCallback(TrainerCallback):
    def on_epoch_begin(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        logging.info(f"Starting epoch {state.epoch}...")
        print(f"Starting epoch {state.epoch}...")

    def on_log(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        logging.info(f"Log: {state.log_history[-1]}")
        print(f"Log: {state.log_history[-1]}")


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    # print("preds shape: ", preds)
    # print("labels shape: ", labels)
    # input()
    preds = torch.tensor(preds).argmax(dim=-1).long()
    labels = torch.tensor(labels).long()
    # preds: logits shape (batch, seq, vocab)
    loss = torch.nn.functional.cross_entropy(
        torch.tensor(preds, dtype=torch.float32)
                .view(-1, preds.shape[-1]),
        torch.tensor(labels).view(-1),
        ignore_index=-100
    )
    return {"perplexity": torch.exp(loss).item()}



def correctness_reward_wrapper(completions, ground_truth, **kwargs):
    question_type = kwargs.pop('question_type', None)
    return correctness_reward_func(completions, ground_truth, question_type, **kwargs)

def format_reward_wrapper(completions, **kwargs):
    question_type = kwargs.pop('question_type', None)
    infer_mode = kwargs.get('infer_mode', False)
    return format_reward_func(completions, question_type, infer_mode=infer_mode, **kwargs)

import numpy as np

def main(args):
    set_random_seed(args.seed)
    epsilon = 0.2
    beta = 0.1
    
    '''
    1. 모델 로딩
    '''

    # model, tokenizer= init_model(args)
    model, tokenizer, terminators = load_unsloth_model(args, from_checkpoint=False,  saved_adapter_only=False)
    # model, tokenizer, terminators = load_unsloth_model(args, from_checkpoint=False,  saved_adapter_only=False)
    model.train()
    
    '''
    2. 데이터셋 로딩
    #TODO : args.dataset_type (all / span / choice / generative) 에 따라 데이터셋 로딩 방식 변경
    '''
    
    train_dir = os.path.join(args.data_dir, "korean_culture_qa_V1.0_train+.json")
    dev_dir = os.path.join(args.data_dir, "korean_culture_qa_V1.0_dev+.json")
    

    print("[학습 데이터]")
    train_dataset = CustomDataset(train_dir, tokenizer, args.prompt, args.mode)
    # print(train_dataset.get_question_type())
    # assert 0
    
    print("train_dataset: ", len(train_dataset))
    # train_dataset = Dataset.from_dict({'input_ids': train_dataset.inp, 'labels': train_dataset.label, 'attention_mask':train_dataset.att})
    NUM_CANDIDATES = 4


    print("모델 로딩 완료")
    print(model)
    
    '''
    3. Trainer 설정 (현재 Trainer로만 동작)
    #TODO : SFTTrainer 먼저 구현, 이후 DPOTrainer, ORPOTrainer 등 구현
    '''
    # 학습 데이터의 json 파일 로드
    with open(train_dir, "r") as f:
        train_raw = json.load(f)
            
    import bitsandbytes as bnb

    adam = bnb.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.995), optim_bits=32, percentile_clipping=5)

    left_marker = tokenizer.encode("<정답>")
    right_marker = tokenizer.encode("</정답>")

    for idx in tqdm(range(len(train_dataset))):
        inp_ids = train_dataset[idx]["input_ids"].to(args.device).unsqueeze(0)
        attn_mask = train_dataset[idx]["attention_mask"].to(args.device).unsqueeze(0) 

        input_b, input_l = inp_ids.shape
        qtype = train_raw[idx]["input"]["question_type"]

        
        # logits을 return하도록 return_dict_in_generate 인자 값을 True로 설정 (default 값은 False)
        sampled_outputs  = model.generate(
            input_ids      = inp_ids,
            attention_mask = attn_mask,     # ② 전달
            max_new_tokens = 2048, 
            eos_token_id   = tokenizer.eos_token_id,
            pad_token_id   = tokenizer.eos_token_id,
            repetition_penalty = 1.05,
            temperature    = 0.7,
            top_p          = 0.8,
            do_sample      = True,
            return_dict_in_generate=True, 
            output_scores=True,
            num_return_sequences= NUM_CANDIDATES
        )
        
        all_sequences = sampled_outputs.sequences  # [G, L]
        rewards = []
        logprobs = []
        full_output_texts = []

        # 평가 전용 old policy (copy.deepcopy(model) or ema weight)
        for i in range(NUM_CANDIDATES):
            full_output_ids = all_sequences[i][input_l:]
            full_output_text = tokenizer.decode(full_output_ids, skip_special_tokens=True)
            print(f"Full candidate text {i+1}: {full_output_text}")
            # 정답 추출
            ans_text = extract_answer_ids(tokenizer, full_output_text)
            print("Extracted answer IDs:", ans_text)
            # 리워드 계산 (self-certainty)
            print("full_output_ids: ", full_output_ids.shape)
            u_i = compute_self_certainty(model, 
                                         inp_ids[0], 
                                         full_output_ids.to(args.device))
            rewards.append(u_i)

            # logprob 계산 (for GRPO ratio)
            with torch.no_grad():
                logits = model(full_output_ids.unsqueeze(0)).logits[0]  # [L, V]
                log_probs = torch.log_softmax(logits, dim=-1)
                token_logprobs = log_probs[range(len(full_output_ids)), full_output_ids]
                logprob_sum = token_logprobs.sum().item()
                logprobs.append(logprob_sum)

        if len(rewards) < 2:
            continue  # skip unstable

        rewards = np.array(rewards)
        advantages = (rewards - rewards.mean()) / (rewards.std() + 1e-8)
        print("rewards:", rewards)
        print("advantages:", advantages)
        
        loss = 0.0
        for i in range(len(advantages)):
            ratio = np.exp(logprobs_new[i] - logprobs_old[i])  # c_i
            A = advantages[i]
            clipped = np.clip(ratio, 1 - epsilon, 1 + epsilon)
            surrogate = min(ratio * A, clipped * A)
            loss -= surrogate - beta * (logprobs_new[i] - logprobs_old[i])  # KL penalty (monte carlo)

        loss = torch.tensor(loss / len(advantages), requires_grad=True).to(args.device)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    

if __name__ == "__main__":
    args = get_args()
    if args.wandb == False:
        os.environ['WANDB_DISABLED']="true"
    else:
        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=args,
        )
        wandb.config.update(args)
    exit(main(args))