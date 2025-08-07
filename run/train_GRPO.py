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

from src.utils import set_random_seed, prepare_compute_metrics, preprocess_logits_for_metrics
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

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
torch.autograd.set_detect_anomaly(True)

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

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



def main(args):
    set_random_seed(args.seed)
    
    '''
    1. 모델 로딩
    '''
    model, tokenizer, terminators = load_unsloth_model(args, from_checkpoint=False,  saved_adapter_only=False)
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
    
    print("train_dataset: ", len(train_dataset))
    # train_dataset = Dataset.from_dict({'input_ids': train_dataset.inp, 'labels': train_dataset.label, 'attention_mask':train_dataset.att})

    print("[검증 데이터]")
    eval_dataset = CustomDataset(dev_dir, tokenizer, args.prompt, args.mode)
    # print(eval_dataset.get_question_type())
    # eval_dataset = Dataset.from_dict({'input_ids': eval_dataset.inp, 'labels': eval_dataset.label,'attention_mask':eval_dataset.att})
    print("eval_dataset: ", len(eval_dataset))
    
    # 메모리 사용량 최적화를 위해 tokenizer 삭제
    del tokenizer
    torch.cuda.empty_cache()

    print("모델 로딩 완료")
    print(model)
    
    '''
    3. Trainer 설정 (GRPO Trainer)
    '''
    max_step = (len(train_dataset) // args.batch_size) // args.gradient_accumulation_steps * args.epoch
    print(f"max_step: {max_step}")
    
    print("학습 시작")
    training_args = GRPOConfig(
        # warmup_steps=10,
        weight_decay=args.weight_decay,
        logging_steps=10,
        
        do_train=True,
        do_eval=False,
        
        optim="adamw_bnb_8bit", # adamw_torch_4bit
        lr_scheduler_type=args.scheduler_type,
        neftune_noise_alpha=5,
        per_device_train_batch_size=args.batch_size,
        
        num_train_epochs=args.epoch,
        learning_rate=args.lr,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        output_dir=f'{args.save_model}/{args.model_id}/{datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d-%H-%M")}',
        save_strategy="steps",
        save_steps=20,
        max_steps=max_step,
        save_total_limit=20,
        remove_unused_columns=False,
        seed = args.seed,
        num_generations=4,
        
        temperature = 0.7,
        max_completion_length = 1028, # default: 256
    )
    
    trainer = GRPOTrainer(
        model=model, 
        reward_funcs = [
                        # choice_reward_func, short_answer_reward_func, descriptive_answer_reward_func, sequential_order_reward_func,
                        # hard_rethink_format_reward_func,
                        soft_no_rethink_format_reward_func,
                        format_reward_wrapper,
                        correctness_reward_wrapper,
                        ],
        args=training_args, 
        train_dataset=train_dataset,
        callbacks=[CustomCallback],
    )
    
    trainer.train()
    
    # 모델 저장 추가
    trainer.save_model(args.save_model)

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