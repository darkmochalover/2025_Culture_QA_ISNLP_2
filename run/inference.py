#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import sys
import wandb


import argparse
import json
from tqdm import tqdm

import torch
import numpy
from unsloth import FastLanguageModel 


from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, 
                          Trainer, TrainingArguments, get_cosine_schedule_with_warmup, 
                          get_linear_schedule_with_warmup,EarlyStoppingCallback,AutoConfig)
from trl import SFTTrainer, SFTConfig 
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, TaskType, PeftConfig, PeftModel, AutoPeftModelForCausalLM

from src.utils import set_random_seed
# prepare_compute_metrics, preprocess_logits_for_metrics
from src.arg_parser import get_args
import wandb

import logging
# from src.data import CustomDataset, DataCollatorForSupervisedDataset
# from src.data_parse_multi import CustomDataset, DataCollatorForSupervisedDataset # one-shot
# from src.data_few_label import CustomDataset, DataCollatorForSupervisedDataset
# from src.data_few_order import CustomDataset, DataCollatorForSupervisedDataset # few-shot
# from src.data_few_order import parse_mc_question
# from src.data_CoT_self_verification import CustomDataset, DataCollatorForInferenceDataset
from src.data_CoT_no_rethink_kor import CustomDataset, DataCollatorForInferenceDataset
# from src.utils import set_random_seed, prepare_compute_metrics
from src.arg_parser import get_args

from datetime import datetime, timezone, timedelta
from datasets import Dataset

import random

import re

import multiprocessing

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
torch.autograd.set_detect_anomaly(True)

from util.load_model import load_unsloth_model, load_model, load_pretrained_model

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
import re

_SPECIAL_TOKEN_RE = re.compile(r"<\|.*?\|>")        # <|eot_id|>, <|endoftext|> 등
_QUOTES_RE        = re.compile(r"[\"“”\'`]")
_WHITESPACE_RE    = re.compile(r"\s+")


def clean_answer(qtype: str, text: str) -> str:
    # 0. 공통: 특수 토큰·양끝 공백 제거
    text = _SPECIAL_TOKEN_RE.sub("", text).strip()

    # 1. 유형별 처리
    if qtype == "선다형":
        # 가장 먼저 등장하는 1~5 숫자 하나만
        m = re.search(r"[1-5]", text)
        return m.group(0) if m else text.lstrip()[:1]

    if qtype == "단답형":
        # 따옴표·마크다운 인용 부호 제거, 양끝 공백/개행 정리
        if len(text.splitlines()) > 1:
            # 여러 줄인 경우 첫 줄만 사용
            text = text.splitlines()[0].strip()
        text = _QUOTES_RE.sub("", text)
        return text

    if qtype == "서술형":
        # 개행 → 공백, 연속 공백 1칸으로 압축
        text = _WHITESPACE_RE.sub(" ", text.replace("\n", " ")).strip()
        return text

    # 기타 유형
    return text.replace("\n", " ").strip()

def extract_xml_answer_en(text: str) -> str:
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    
    if answer.endswith("<|end_of_text|>"):
        answer = re.sub(r'\s*<\|end_of_text\|>\s*$', '', answer)
    elif answer.endswith("<|eot_id|>"):
        answer = re.sub(r'\s*<\|eot_id\|>\s*$', '', answer)
    return answer

def extract_xml_answer_kor(text: str) -> str:
    answer = text.split("<정답>")[-1]
    answer = answer.split("</정답>")[0]

    if answer.endswith("<|end_of_text|>"):
        answer = re.sub(r'\s*<\|end_of_text\|>\s*$', '', answer)
    elif answer.endswith("<|eot_id|>"):
        answer = re.sub(r'\s*<\|eot_id\|>\s*$', '', answer)
    return answer

def main(args):
    mode = "peft"
    
    # ---------------------------
    # 1. 모델 및 토크나이저 로드
    # ---------------------------
    set_random_seed(args.seed)
   
    if args.unsloth == 'no_train':
        model, tokenizer = load_unsloth_model(args, from_checkpoint=False,  saved_adapter_only=False)
        FastLanguageModel.for_inference(model)
    else:
        print("Loading pretrained model...")
        model, tokenizer, terminators = load_unsloth_model(args, from_checkpoint=True,  saved_adapter_only=False)
        model.eval()
    
    print("Model loaded successfully.")
    print(model)
   
    # ---------------------------
    # 2. 데이터 로딩
    # ---------------------------
    DATA_MODE = "test" # TODO: 이제 사용하지 않는 인자임
    DEBUG = True
    
    if DATA_MODE == "dev":
        data_dir = os.path.join(args.data_dir, "korean_culture_qa_V1.0_dev+.json")
    elif DATA_MODE == "test":
        data_dir = os.path.join(args.data_dir, "korean_culture_qa_V1.0_test+.json")
    else:
        raise ValueError("Invalid DATA_MODE. Choose 'dev' or 'test'.")

    test_dataset = CustomDataset(data_dir, tokenizer, prompt=args.prompt, mode='test')

    with open(data_dir, "r") as f:
        result = json.load(f)
        
            
    # ---------------------------
    # 3. 추론
    # ---------------------------
    from src.metric import calc_Accuracy, calc_exact_match, calc_ROUGE, calc_bertscore
    
    for idx in tqdm(range(len(test_dataset))):
        inp_ids = test_dataset[idx]["input_ids"].to(args.device).unsqueeze(0)
        attn_mask = test_dataset[idx]["attention_mask"].to(args.device).unsqueeze(0) 

        qtype = result[idx]["input"]["question_type"]

        # logits을 return하도록 return_dict_in_generate 인자 값을 True로 설정 (default 값은 False)
        outputs = model.generate(
            input_ids      = inp_ids,
            attention_mask = attn_mask,     # ② 전달
            max_new_tokens = 1024, 
            eos_token_id   = tokenizer.eos_token_id,
            pad_token_id   = tokenizer.eos_token_id,
            repetition_penalty = 1.05,
            temperature    = 0.7,
            top_p          = 0.8,
            do_sample      = False,
            # return_dict_in_generate=True, 
            # output_scores=True,
        )
        
        pred_ids = outputs[0][inp_ids.shape[-1]:]
        # 후처리 전 텍스트
        output_text = tokenizer.decode(
            pred_ids, skip_special_tokens=False,
        )
        
        # 후처리 
        cleaned_text = extract_xml_answer_kor(output_text)
        cleaned_text = clean_answer(qtype, cleaned_text)
        
        # 디버그 : 텍스트 출력, dev 모드일 경우 정답과 비교
        if DEBUG:
            print("\n\n------------------------------------------------------------------")
            print(f"[{idx}]")
            qtype = result[idx]["input"]["question_type"]
            print("[문제 유형]:", qtype)
            print("[정답]\n", result[idx]["output"]["answer"]) if DATA_MODE == "dev" else None
            print("[예측값]\n", output_text)
            print("[후처리된 예측값]\n", cleaned_text)
            
        # json 결과에 추가          
        result[idx]["output"] = {"answer": cleaned_text}

        
    # ---------------------------
    # 4. 저장경로 지정 (사전학습 모델에만 해당)
    # ---------------------------
    if mode == "pretrained":
        parent_dir = args.model_id
        parent_dir = re.sub(r'^./resource/model/', './resource/result/', parent_dir)
        csv_path = re.sub(r'(checkpoint-\d+)$', r'\1_output.csv', parent_dir)
        
        root_folder = os.path.dirname(parent_dir)
        
        if not os.path.exists(root_folder):  # 경로가 존재하지 않으면
            os.makedirs(root_folder, exist_ok=True)  # 디렉터리 생성
    else:
        root_folder = os.path.dirname(args.save_result)
        if not os.path.exists(root_folder): # 경로가 존재하지 않으면
            os.makedirs(root_folder, exist_ok=True) # 디렉터리 생성
            
    # ---------------------------
    # 5. 결과 저장
    # ---------------------------
    print("\n\n결과를 저장합니다 . . . ")
    print(args.save_result)
    with open(args.save_result, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=4)



if __name__ == "__main__":
    args = get_args()
    args.wandb = False
    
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
    