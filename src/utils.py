import re

import torch
import random
import numpy as np

from sklearn.metrics import f1_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score
from nltk.translate.bleu_score import sentence_bleu
from rouge_metric import PyRouge

from konlpy.tag import Mecab
import evaluate
import tensorflow as tf

# from unsloth import FastLanguageModel 

from src.metric import calc_Accuracy, calc_exact_match

def set_random_seed(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

def preprocess_logits_for_metrics(logits, labels):
    #This is a workaround to avoid storing too many tensors that are not needed.
    pred_ids = torch.argmax(logits, dim=-1)
    return pred_ids, labels


def prepare_compute_metrics(model, tokenizer, terminators=None):
    if terminators is None:
        terminators = [
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|eot_id|>") if tokenizer.convert_tokens_to_ids("<|eot_id|>") else tokenizer.convert_tokens_to_ids("<|endoftext|>")
        ]
    
    def compute_metrics(eval_preds): # decoding 후 pred, label 비교
        nonlocal model
        nonlocal tokenizer
        nonlocal terminators
        preds, labels = eval_preds
        model.eval()
        FastLanguageModel.for_inference(model)
        
        preds, labels = eval_preds
        
        preds = torch.tensor(preds).argmax(dim=-1).long()
        labels = torch.tensor(labels).long()
    
        for pred, label in zip(preds, labels):
            pred_text = tokenizer.decode(pred, skip_special_tokens=True)
            label_emb = [token_id for token_id in label.tolist() if token_id != -100]
            label_text = tokenizer.decode(label_emb, skip_special_tokens=True)
            
            print("\npred_text: ", pred_text)
            print("label_text: ", label_text)
            input()
            
    
    def compute_metrics_terminators(eval_pred): # terminator가 등장 전까지 decoding
        nonlocal model
        nonlocal tokenizer
        nonlocal terminators
        
        preds, labels = eval_pred
        model.eval()
        FastLanguageModel.for_inference(model)
        
        preds_inp = torch.tensor(preds[0], dtype=torch.long).view(-1, preds[0].shape[-1])
        preds_attn = torch.tensor(preds[1], dtype=torch.long).view(-1, preds[1].shape[-1])
        
        labels = torch.tensor(labels, dtype=torch.long)
        
        for pred, label in zip(preds, labels):
            pred_emb = torch.tensor([token_id for token_id in pred.tolist() if token_id != -100])
            inp_ids = torch.tensor(preds_inp.tolist(), dtype=torch.long).unsqueeze(0)
            attn_mask = torch.tensor(preds_attn.tolist(), dtype=torch.long).unsqueeze(0) if preds_attn is not None else None
            
            
            
            label_emb = torch.tensor([token_id for token_id in label.tolist() if token_id != -100])
            
            outputs = model.generate(
                input_ids      = inp_ids,
                attention_mask = attn_mask,     # ② 전달
                max_new_tokens = 1024,
                eos_token_id   = terminators,
                pad_token_id   = tokenizer.eos_token_id,
                repetition_penalty = 1.05,
                temperature    = 0.7,
                top_p          = 0.8,
                do_sample      = True,
            )
            
            print("pred_emb: ", pred_emb.shape)
            print("label_emb: ", label_emb.shape)
            print("\n")
            input()
            
            # outputs = model.generate(
            #     pred_emb.to('cuda').unsqueeze(0),
            #     max_new_tokens=1024,
            #     eos_token_id=terminators,
            #     pad_token_id=tokenizer.eos_token_id,
            #     repetition_penalty=1.05,
            #     temperature=0.7,
            #     top_p=0.8,
            #     # do_sample=False,
            # )

            # pred_text = tokenizer.decode(outputs[0][pred_emb.shape[-1]:], skip_special_tokens=True)
            
        
            pred_text = tokenizer.decode(pred_emb, skip_special_tokens=False)
            
            print("pred_text: ", pred_text)
            input()
            
            # 출력에서 "답변: " 접두어 제거
            if pred_text.startswith("답변: "):
                pred_text = pred_text[4:]
            elif pred_text.startswith("답변:"):
                pred_text = pred_text[3:]
                
            label_text = tokenizer.decode(label_emb, skip_special_tokens=False)
        
            print("pred_text: ", pred_text)
            print("label_text: ", label_text)
            print("\n\n")
            input()
            
        loss = torch.nn.functional.cross_entropy(preds, 
                                                 labels,
                                                 ignore_index=-100
        )
        
        model.train()
        FastLanguageModel.for_training(model)
        
        return {"perplexity": torch.exp(loss).item()}
    
    # TODO: 각 데이터 형태에 맞는 compute_metrics 함수 짜야함
    def compute_metrics_old(eval_preds):
        # pred, label, tokenizer):
        '''
        input - pred, label (token)
        output : final score
        '''
        nonlocal model
        
        model.eval()
        FastLanguageModel.for_inference(model)
    
        IGNORE_INDEX = -100
        
        nonlocal tokenizer
        nonlocal terminators
        
        preds, labels = eval_preds
        
        # preds = torch.tensor(preds).argmax(dim=-1).long()
        preds = torch.tensor(preds[0]).long()
        labels = torch.tensor(labels).long()
        
        # print("\npreds: \n", preds)
        # print("\nlabels: \n", labels)
        # print("\npreds: \n", preds.shape) # 5 * 1135
        # print("\nlabels: \n", labels.shape) # 5 * 1135
        # input()
        
        cos_sim = []
        jac_sim = []
        exact_match_scores = []
        
        for pred, label in zip(preds, labels):
            pred_emb = torch.tensor([token_id for token_id in pred.tolist() if token_id != -100])
            label_emb = torch.tensor([token_id for token_id in label.tolist() if token_id != -100])
            
            # print("pred_emb: ", pred_emb.shape)
            # print("label_emb: ", label_emb.shape)
            # print("\n")
            # input()
            
            # outputs = model.generate(
            #     pred_emb.to('cuda').unsqueeze(0),
            #     max_new_tokens=1024,
            #     eos_token_id=terminators,
            #     pad_token_id=tokenizer.eos_token_id,
            #     repetition_penalty=1.05,
            #     temperature=0.7,
            #     top_p=0.8,
            #     # do_sample=False,
            # )

            # pred_text = tokenizer.decode(outputs[0][pred_emb.shape[-1]:], skip_special_tokens=True)
            
            
            
            
            
            pred_text = tokenizer.decode(pred_emb, skip_special_tokens=False)
            # 출력에서 "답변: " 접두어 제거
            if pred_text.startswith("답변: "):
                pred_text = pred_text[4:]
            elif pred_text.startswith("답변:"):
                pred_text = pred_text[3:]
                
            label_text = tokenizer.decode(label_emb, skip_special_tokens=False)
        
            print("pred_text: ", pred_text)
            print("label_text: ", label_text)
            print("\n\n")
            
            # print("pred_text: ", pred_text)
            
            
            # parts = pred_text.split('<|end_header_id|>\n\n', -1)
            # pred_text = parts[-1].split('<|end_of_text|>', -1)[0] + "<|end_of_text|>"
            
            # pred_emb = tokenizer.encode(pred_text)
            
            # if pred_emb[0] == 128000:
            #     pred_emb = pred_emb[1:]
            #     pred_text = tokenizer.decode(pred_emb)
                
            
            # if len(pred_emb) != len(label_emb):
            #     max_len = max(len(pred_emb), len(label_emb))
            #     # emb 리스트가 더 짧다면 나머지를 0으로 채움
            #     if len(pred_emb) < max_len:
            #         pred_emb += [0] * (max_len - len(pred_emb))
            #     # filtered_labels 리스트가 더 짧다면 나머지를 0으로 채움
            #     if len(label_emb) < max_len:
            #         label_emb += [0] * (max_len - len(label_emb))
                    
            # 정확히 일치하면 1, 아니면 0
            exact_match = int(pred_text.strip() == label_text.strip())
            exact_match_scores.append(exact_match)
            
        final_score = np.mean(exact_match_scores)

        model.train()
        FastLanguageModel.for_training(model)
        
        
        return {
                "exact_match": final_score
               }
        
    return compute_metrics