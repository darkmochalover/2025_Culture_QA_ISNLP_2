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
# from src.data import CustomDataset, DataCollatorForSupervisedDataset

from src.utils import set_random_seed
# prepare_compute_metrics, preprocess_logits_for_metrics
from src.arg_parser import get_args
import wandb

import logging
# from src.data import CustomDataset, DataCollatorForSupervisedDataset
# from src.utils import set_random_seed, prepare_compute_metrics
from src.arg_parser import get_args

from datetime import datetime, timezone, timedelta
from datasets import Dataset

import random

import re

import multiprocessing

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))
torch.autograd.set_detect_anomaly(True)


os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "backend:cudaMallocAsync"
import re

_SPECIAL_TOKEN_RE = re.compile(r"<\|.*?\|>")        # <|eot_id|>, <|endoftext|> 등
_QUOTES_RE        = re.compile(r"[\"“”\'`]")
_WHITESPACE_RE    = re.compile(r"\s+")

exaone_family = [
    'beomi/EXAONE-3.5-7.8B-Instruct-Llamafied',
    # 추후 추가.
]

def get_target_modules(args):
    if args.target_modules == "all_linear":
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ]
    elif args.target_modules == "with_lm_head":
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "lm_head"
        ]
    elif args.target_modules == "with_embed_token":
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens"
        ]
    elif args.target_modules == "full":
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "embed_tokens", "lm_head"
        ]       
    elif args.target_modules == "mlp": # 비추천
        target_modules = [
            "up_proj", "down_proj"
        ]
    else: # args.target_modules == "attention":
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"
        ]
    return target_modules

'''
Special tokens 로딩 
(#TODO: 추후 json 파일로 관리하도록 수정)
'''
def get_special_tokens(args):
    # Special tokens 추가
    if args.preprocess_type == 'special_token':
        special_tokens = [
                            '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>',
                            '<|info|>', '<|topic|>', '<|question|>', '<|answer|>', '<|context|>', 
                            '<|choice_1|>', '<|choice_2|>', '<|choice_3|>', '<|choice_4|>', '<|choice_5|>',
                        ]
    elif args.preprocess_type == 'default':
        special_tokens = []
    
    elif args.preprocess_type == 'exaone':
        special_tokens = [
            '[PAD]', '[|system|]', '[|user|]', '[|assistant|]', '[|endofturn|]'
        ]
    elif args.preprocess_type == 'exaone_special_token':
        special_tokens = [
            '[PAD]', '[|system|]', '[|user|]', '[|assistant|]', '[|endofturn|]',
            '<|info|>', '<|topic|>', '<|question|>', '<|answer|>', '<|context|>', 
            '<|choice_1|>', '<|choice_2|>', '<|choice_3|>', '<|choice_4|>', '<|choice_5|>',
        ]
    elif args.preprocess_type == 'clovax':
        special_tokens = ['<|im_start|>','<|im_end|>', '<|endofturn|>', '<|stop|>']
    
    else:
        special_tokens = [
                            '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>',
                            '<|info|>', '<|topic|>', '<|question|>', '<|answer|>', '<|context|>', 
                            '<|choice_1|>', '<|choice_2|>', '<|choice_3|>', '<|choice_4|>', '<|choice_5|>',
                        ]

    return special_tokens


'''
모델 로딩 관련 함수 구현
model, tokenizer, terminators(optional) 반환
- terminators: 모델이 문장을 종료하는 토큰들 (eos_token, <|eot_id|> 등)
- tokenizer: 모델의 토크나이저
- model: 로드된 모델

package: base, unsloth, base_adapter, unsloth_adapter
base_model_id : 모델의 HuggingFace ID (예: 'beomi/EXAONE-3.5-7.8B-Instruct-Llamafied')
model_checkpoint : 모델 체크포인트 경로 (예: 'ssd1/ajin/2025_AI/checkpoints/EXAONE-3.5-7.8B-Instruct-Llamafied')
'''

'''
Pretrained (Load from checkpoint)
'''

'''
1. Unsloth 패키지 모델 로딩 함수 (model_id로 불러오기, 튜닝된 체크포인트로 불러오기, adapter로만 불러오기 모두 대응)
- model_id로 불러오기         : from_checkpoint = False
- 튜닝된 체크포인트로 불러오기     : from_checkpoint = True
- adapter로만 불러오기          : saved_adapter_only = True
'''
def load_unsloth_model(args, 
                       from_checkpoint=False,
                       saved_adapter_only=False):
    '''
    Unsloth 모델 로딩 함수
    args: argparse.ArgumentParser 객체
    '''
    # 0. 스페셜토큰 맵핑
    special_tokens =  get_special_tokens(args)
    special_tokens_dict = {'additional_special_tokens': special_tokens}
    print("\n\n[추가된 스페셜 토큰]")
    print(special_tokens_dict['additional_special_tokens'])
    
    '''
    주의: OOM나면 이거 tokenizer불러오는것때문에 OOM나는거라서 
    그냥 if from checkpoint부터 vocab_size = None까지 주석처리 한 후에 
    vocab_size = [checkpoint의 vocab_size] 로 바꿔야함
    (config파일 들어가서 확인하든지 아니면 오류메시지 한번뜰거라서 그거 보고 쌩으로 바꿔주면됨)
    '''
    # if from_checkpoint:
    #     tokenizer = AutoTokenizer.from_pretrained(
    #         args.model_id,                     # 체크포인트가 아닌 base 모델 ID
    #         trust_remote_code=True,
    #         add_bos_token=True,
    #         add_eos_token=True,
    #     )
    #     tokenizer.add_special_tokens(special_tokens_dict)
    #     vocab_size = len(tokenizer)
    # else:    
    #     vocab_size = None
    
    # vocab_size = 131394
    
    unsloth_kwargs = {
        "model_name": args.model_id,
        # "model_name": args.saved_checkpoint_dir if from_checkpoint else args.model_id,
        # "max_seq_length": 4096,
        "dtype": torch.bfloat16,
        "load_in_4bit": True,        # 4-bit 양자화 로드
        "attn_implementation" : "flash_attention_2",
        "device_map": args.device,
        "trust_remote_code": True,   # 원격 코드 신뢰
        "resume_download": True,      # 다운로드 재개
    }
    
    # if vocab_size is not None:
    #     unsloth_kwargs["resize_model_vocab"] = vocab_size

    model, tokenizer = FastLanguageModel.from_pretrained(**unsloth_kwargs)
    # PAD = EOS
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # padding side 설정 (왼쪽 패딩) (config값 확인하시고 조정하기, left 권장)
    
    
    if not from_checkpoint: # 체크포인트에서 불러오지 않는 경우
        # tokenizer 및 model의 vocab_size 조정
        # tokenizer.max_length = 4096
        tokenizer.add_special_tokens(special_tokens_dict)
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.lora_r,
            target_modules=get_target_modules(args),
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias ="none",
            random_state=args.seed,
            use_gradient_checkpointing = "unsloth",
            use_rslora = False,
            loftq_config = None,
        )
        
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        model.resize_token_embeddings(len(tokenizer))
    # 체크포인트에서 불러오지 않는 경우에는 위 resize_model_vocab으로 vocab_size가 조정됨
    
    if from_checkpoint:
        if saved_adapter_only: # 체크포인트에 어댑터만 저장되어있을경우 
            if args.saved_checkpoint_dir != "None":
                model.load_adapter(args.saved_checkpoint_dir, adapter_name='default')
            
            if args.choice_adapter_dir != "None":
                model.load_adapter(args.choice_adapter_dir, adapter_name='choice')
            
            if args.generation_adapter_dir != "None":
                model.load_adapter(args.generation_adapter_dir, adapter_name='generation')
            
            if args.short_answer_adapter_dir != "None":
                model.load_adapter(args.short_answer_adapter_dir, adapter_name='short_answer')
    
    # TODO: 조정 필요    
    # clovax 계열의 경우는 '<|im_end|><|endofturn|>', 
    # '<|im_end|><|stop|>'을 사용하고 stop=[list] 인자를 통해서 .generate() 함수에 넘겨주므로 잘 맞춰서 설정할것
      
    terminators = [
            tokenizer.eos_token_id, 
            tokenizer.convert_tokens_to_ids("<|eot_id|>") 
            if tokenizer.convert_tokens_to_ids("<|eot_id|>") 
            else tokenizer.convert_tokens_to_ids("<|endoftext|>")
        ]

    return model, tokenizer, terminators


def init_type_model(args):
    '''
    1. Tokenizer
    '''
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        padding_side="left",
        # add_bos_token=True,
        # add_eos_token=True,
    )
    
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
        model.resize_token_embeddings(len(tokenizer))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    tokenizer.pad_token = tokenizer.eos_token

    special_tokens = ['[PAD]', '[|system|]', '[|user|]', '[|assistant|]', '[|endofturn|]',
                    # '<|info|>', '<|topic|>', '<|question|>', '<|answer|>', '<|context|>', 
                    '<|choice_1|>', '<|choice_2|>', '<|choice_3|>', '<|choice_4|>', '<|choice_5|>',
                                ]
    
    special_tokens_dict = {'additional_special_tokens': special_tokens }
    
    tokenizer.add_special_tokens(special_tokens_dict)    
    
    '''
    2. Model (Base)
    '''
    
    print("Loading model... (not unsloth)")
    quantization_config  = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        trust_remote_code=True
        )
    config = AutoConfig.from_pretrained(args.model_id, trust_remote_code=True)
    config.max_position_embeddings = 2048
    
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        config=config,
        trust_remote_code = True,
        quantization_config=quantization_config,
    )
    model.resize_token_embeddings(len(tokenizer))
    
    # if args.model_id == "supermon2018/qwen3-8b-korean-finetuned":
    config = LoraConfig(
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ], # TODO 여기수정
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    model = get_peft_model(model, config, adapter_name="short_answer") # mixed=True : LoRA Adapter 여러개 불러올수있도록. : 양자화모델 LoRA Mixin 안됨
    
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    # model.make_experts_trainable()  # Set the default adapter
    
    # model.add_adapter("short_answer", config)
    model.add_adapter("choice", config)
    model.add_adapter("generation", config)
    
    # WARNING: LoRA Mixin이 적용 불가해서, set_adapter()에는 하나의 어댑터밖에 못 넣음 (한번에 한 개의 어댑터만 활성화 가능)
    # model.set_adapter(["default", "span", "choice", "generative"])  # 4개의 어댑터가 모두 학습가능하게.
    
    # make_experts_trainable(model)  # Set the default adapter to trainable
    # model.enable_adapters()

    model.config.use_cache = True
    model.enable_input_require_grads()
    
    return model, tokenizer


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    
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

def get_cand_token_dict(tokenizer):
    """
    토큰화된 후보 토큰을 딕셔너리 형태로 반환
    """
    candidates = {
        # "choice_1": tokenizer.convert_tokens_to_ids("<|choice_1|>"),
        # "choice_2": tokenizer.convert_tokens_to_ids("<|choice_2|>"),
        # "choice_3": tokenizer.convert_tokens_to_ids("<|choice_3|>"),
        # "choice_4": tokenizer.convert_tokens_to_ids("<|choice_4|>"),
        # "choice_5": tokenizer.convert_tokens_to_ids("<|choice_5|>"),
        "1": tokenizer.convert_tokens_to_ids("1"),
        "2": tokenizer.convert_tokens_to_ids("2"),
        "3": tokenizer.convert_tokens_to_ids("3"),
        "4": tokenizer.convert_tokens_to_ids("4"),
        "5": tokenizer.convert_tokens_to_ids("5"),
    }
    return candidates


'''
2. 기본 패키지 모델 로딩 함수 (model_id로 불러오기, 튜닝된 체크포인트로 불러오기, adapter로만 불러오기 모두 대응)

- model_id로 불러오기         : from_checkpoint = False
- 튜닝된 체크포인트로 불러오기     : from_checkpoint = True
- adapter로만 불러오기          : saved_adapter_only = True
'''
def load_model(args,
                from_checkpoint=False,
                saved_adapter_only=False):
    '''
    1. Tokenizer
    '''
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        # padding_side="left",
        add_bos_token=True,
        add_eos_token=True,
    )
    
    if tokenizer.eos_token is None:
        print("토크나이저에 eos_token이 없습니다. </s>를 추가합니다.")
        tokenizer.add_special_tokens({"eos_token": "</s>"})

    tokenizer.pad_token = tokenizer.eos_token


    special_tokens = get_special_tokens(args)
    special_tokens_dict = {'additional_special_tokens': special_tokens }
    tokenizer.add_special_tokens(special_tokens_dict)    
    
    print("[토크나이저 정보]")
    # print("(추가 전) 토크나이저 vocab size:", len(tokenizer))
    # print("[|endofturn|]: ", tokenizer.encode('[|endofturn|]'))
    print("tokenizer.eos_token: ", tokenizer.eos_token)
    print("tokenizer.pad_token: ", tokenizer.pad_token)
    print("추가된 special tokens:", special_tokens_dict['additional_special_tokens'])
    print("토크나이저 vocab size:", len(tokenizer))
    
    '''
    2. Model (Base)
    '''
    if args.model_id == "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B":
        print("현재 HyperCLOVAX-SEED-Think-14B 모델은 adapter로만 불러와짐..")
        saved_adapter_only = True
        
    if from_checkpoint:
        print("Loading model from checkpoint...")
        model = AutoPeftModelForCausalLM.from_pretrained(
            args.saved_checkpoint_dir, # if args.saved_checkpoint_dir != "None" else args.model_id,
            trust_remote_code=True,
            device_map=args.device,
        )
    else:
        print("Loading base model... (not unsloth)")
        quantization_config  = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            trust_remote_code=True
            )
        
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            trust_remote_code=True,
            quantization_config=quantization_config,
            device_map=args.device,
        )
        
    model.resize_token_embeddings(len(tokenizer))
    
    if saved_adapter_only:
        # Load the adapter
        model.load_adapter(
            args.saved_checkpoint_dir, # if args.saved_checkpoint_dir != "None" else args.model_id,
            adapter_name='default',
            is_trainable=False,
        )

        print(model.active_adapters)
    
        model.set_adapter('default')

    return model, tokenizer



def load_pretrained_model(args):
    '''
    1. Tokenizer
    '''
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        # padding_side="left",
        add_bos_token=True,
        add_eos_token=True,
    )
    
    if tokenizer.eos_token is None:
        print("토크나이저에 eos_token이 없습니다. </s>를 추가합니다.")
        tokenizer.add_special_tokens({"eos_token": "</s>"})

    tokenizer.pad_token = tokenizer.eos_token

    
    # Special tokens 추가
    special_tokens = get_special_tokens(args)
    special_tokens_dict = {'additional_special_tokens': special_tokens }

    tokenizer.add_special_tokens(special_tokens_dict)    
    
    print("[토크나이저 정보]")
    # print("(추가 전) 토크나이저 vocab size:", len(tokenizer))
    print("[|endofturn|]: ", tokenizer.encode('[|endofturn|]'))
    print("tokenizer.eos_token: ", tokenizer.eos_token)
    print("tokenizer.pad_token: ", tokenizer.pad_token)
    print("추가된 special tokens:", special_tokens_dict['additional_special_tokens'])
    print("토크나이저 vocab size:", len(tokenizer))
    
    '''
    2. Model (Base)
    '''
    
    print("Loading model... (not unsloth)")
    
    quantization_config  = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        trust_remote_code=True
        )
    
    model = AutoPeftModelForCausalLM.from_pretrained(
        args.saved_checkpoint_dir,
        trust_remote_code=True,
        quantization_config=quantization_config,
        device_map=args.device,
    )
    model.resize_token_embeddings(len(tokenizer))
    # Load the adapter
    model.load_adapter(
        args.saved_checkpoint_dir,
        adapter_name='default',
        is_trainable=False,
    )

    print(model.active_adapters)
    
    model.set_adapter('default')

    return model, tokenizer


def init_model(args):
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id,
        trust_remote_code=True,
        padding_side="left",
        add_bos_token=True,
        add_eos_token=True,
    )
    
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "<|endoftext|>"})
        
    tokenizer.pad_token = tokenizer.eos_token
    
    print("Loading model... (not unsloth)")
    quantization_config  = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        trust_remote_code=True
        )
    config = AutoConfig.from_pretrained(args.model_id,
                                        trust_remote_code=True,)
    config.max_position_embeddings = 2048
    

    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        config=config,
        trust_remote_code = True,
        quantization_config=quantization_config,
    )
    
    model.resize_token_embeddings(len(tokenizer))
    
    peft_config = LoraConfig(
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        ], # TODO 여기수정
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    model = get_peft_model(model,peft_config)
    model.config.use_cache = False
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()

    return model, tokenizer