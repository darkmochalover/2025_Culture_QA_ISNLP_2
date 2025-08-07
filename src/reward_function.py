from typing import Dict, List, Tuple
from src.metric import calc_ROUGE_1, calc_bertscore
from transformers import TrainingArguments, AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig

import torch
import os
import sys
import random
from sklearn.metrics import accuracy_score
from nltk.translate.bleu_score import sentence_bleu
import re

def extract_answer(text: str) -> str:
    match = re.search(r"<정답>(.*?)</정답>", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()

def clean_special_tokens(text: str) -> str:
    # gt 특수 토큰 제거
    cleaned_text = text.replace("<|end_of_text|>", "").strip()
    cleaned_text = cleaned_text.replace("<|eot_id|>", "").strip()
    cleaned_text = cleaned_text.replace("\n", "").strip()
    return cleaned_text

def split_gt_multi(gt_text: str):
    # gt '#'로 분리한 후 양쪽 공백 제거
    parts = [p.strip() for p in gt_text.split('#') if p.strip()]
    return parts

# 출력된 답변의 정답을 고려해 보상 점수를 계산하는 함수
def correctness_reward_func(completions: list[str], ground_truth: list[str], question_type: list[str], **kwargs) -> list[float]:
    rewards = []
    print("\n[후보 문장 전체 출력]")
    
    for i, (comp, gt) in enumerate(zip(completions, ground_truth)):
        
        # if "</최종정답>" not in comp:
        #     rewards.append(0.0)
        #     print(f"[correctness_reward_func] {i%4+1}번째 응답: 최종정답 태그 없음 → 0점")
        #     continue
        
        qtype = question_type[i] if question_type and i < len(question_type) else None
        comp_ans = extract_answer(comp)
        gt_ans = clean_special_tokens(extract_answer(gt))
        
        print(f"\n정답 추출: comp={comp_ans}  gt={gt_ans}\n")
        print(f"{i%4+1}번째 응답시작")
        print(comp)
        print(f"{i%4+1}번째 응답종료")
        
        if qtype == '선다형':
            reward = 1.0 if comp_ans == gt_ans else 0.0
            
        elif qtype == '단답형':
            gt_ans = split_gt_multi(extract_answer(gt).strip())
            reward = 1.0 if comp_ans in gt_ans else 0.0
            print("정답 판정" if reward == 1.0 else "오답 판정")
            
        elif qtype == '순서나열형':
            gt_ans = split_gt_multi(extract_answer(gt).strip())
            reward = 1.0 if comp_ans in gt_ans else 0.0
            print("정답 판정" if reward == 1.0 else "오답 판정")
            
        elif qtype == '서술형':
            rouge_1 = calc_ROUGE_1(pred=comp_ans, true=gt_ans)
            reward = (rouge_1 - 0.2) / (0.5 - 0.2)
            print(f"[rouge_1]: {rouge_1}")
            
        else:
            reward = 1.0 if comp_ans == gt_ans else 0.0
            
        print(f"[correctness_reward_func] Rewards: {reward}")
        rewards.append(reward)
           
    # print(f"[correctness_reward_func] Rewards: {rewards} | Mean: {sum(rewards)/len(rewards) if rewards else 0:.4f}")
    return rewards


def format_reward_func(completions: list[str], question_type: list[str], infer_mode=False, **kwargs) -> list[float]:
    rewards = []
    for i, comp in enumerate(completions):
        
        if "</정답>" not in comp:
            rewards.append(0.0)
            print(f"[correctness_reward_func] {i%4+1}번째 응답: 정답 태그 없음 → 0점")
            continue
        
        qtype = question_type[i] if question_type and i < len(question_type) else None
        answer_val = extract_answer(comp)
        reward = 0.0
        
        if qtype == '선다형':
            if answer_val.isdigit():
                reward = 1.0
                
        elif qtype == '단답형':
            if len(answer_val) <= 7:
                reward = 1.0
                
        elif qtype == '순서나열형':
            # 순서나열형: ㄱ ㄴ ㄷ ㄹ ㅁ - 이외의 단어 사용 시 불이익
            allowed_chars = set(['ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ', '-', ' '])
            answer_chars = set(answer_val)
            invalid_chars = answer_chars - allowed_chars
            
            if not invalid_chars:  # 허용된 문자만 사용
                reward = 0
                
                # 각 한글 자음이 한 번씩만 나오는지 확인
                korean_chars = ['ㄱ', 'ㄴ', 'ㄷ', 'ㄹ', 'ㅁ', 'ㅂ']
                char_counts = {}
                
                for char in korean_chars:
                    count = answer_val.count(char)
                    if count > 0:
                        char_counts[char] = count
                
                # 중복 사용된 문자 확인
                duplicate_chars = {char: count for char, count in char_counts.items() if count > 1}
                
                if not duplicate_chars:  # 중복 없음
                    reward = 1.0
                else:
                    # 중복 사용 시 페널티
                    reward = 0
                    
            else:
                # 불허용 문자 사용 시 불이익
                reward = 0
                
        elif qtype == '서술형':
            if len(answer_val) < 350: 
                reward = len(answer_val) / 350 / 2
            elif 350 <= len(answer_val) <= 500:
                reward = 1.0
                
        print(f"[answer_format_reward_func] Completion {i} Reward: {reward}")
        rewards.append(reward) # 1.0 or 0.0
        
    return rewards


# 출력된 답변의 정답을 고려해 보상 점수를 계산하는 함수
def correctness_reward_func(completions: list[str], ground_truth: list[str], question_type: list[str], **kwargs) -> list[float]:
    rewards = []
    print("\n[후보 문장 전체 출력]")
    
    for i, (comp, gt) in enumerate(zip(completions, ground_truth)):
        
        # if "</최종정답>" not in comp:
        #     rewards.append(0.0)
        #     print(f"[correctness_reward_func] {i%4+1}번째 응답: 최종정답 태그 없음 → 0점")
        #     continue
        
        qtype = question_type[i] if question_type and i < len(question_type) else None
        comp_ans = extract_answer(comp)
        gt_ans = clean_special_tokens(extract_answer(gt))
        
        print(f"\n정답 추출: comp={comp_ans}  gt={gt_ans}\n")
        print(f"{i%4+1}번째 응답시작")
        print(comp)
        print(f"{i%4+1}번째 응답종료")
        
        if qtype == '선다형':
            reward = 1.0 if comp_ans == gt_ans else 0.0
            
        elif qtype == '단답형':
            gt_ans = split_gt_multi(extract_answer(gt).strip())
            reward = 1.0 if comp_ans in gt_ans else 0.0
            print("정답 판정" if reward == 1.0 else "오답 판정")
            
        elif qtype == '순서나열형':
            gt_ans = split_gt_multi(extract_answer(gt).strip())
            reward = 1.0 if comp_ans in gt_ans else 0.0
            print("정답 판정" if reward == 1.0 else "오답 판정")
            
        elif qtype == '서술형':
            rouge_1 = calc_ROUGE_1(pred=comp_ans, true=gt_ans)
            reward = (rouge_1 - 0.2) / (0.5 - 0.2)
            print(f"[rouge_1]: {rouge_1}")
            
        else:
            reward = 1.0 if comp_ans == gt_ans else 0.0
            
        print(f"[correctness_reward_func] Rewards: {reward}")
        rewards.append(reward)
           
    # print(f"[correctness_reward_func] Rewards: {rewards} | Mean: {sum(rewards)/len(rewards) if rewards else 0:.4f}")
    return rewards


def soft_no_rethink_format_reward_func(completions, **kwargs) -> list[float]:
    rewards = []
    
    # 모든 태그가 올바른 순서로 포함되어야 하는 풀 패턴
    pattern_full = (
        r"<추론>\s*[\s\S]*?\s*</추론>\s*"
        r"<정답>\s*[\s\S]*?\s*</정답>\s*"
    )

    # 시작/종료 태그 목록
    tags = [
        r"<추론>", r"</추론>",
        r"<정답>", r"</정답>"
    ]

    for i, r in enumerate(completions):
        text = r.strip()
        reward = 0.0
        flag = 0

        # 태그 존재 여부를 루프로 체크
        for tag in tags:
            if len(re.findall(tag, text)) == 1:
                reward += 0.1
                flag += 1

         # </정답> 태그가 있으면 0.3점 추가
        if re.search(r"</정답>", text):
            reward += 0.3     

        # 태그가 딱 하나씩 있고 순서도 맞다면 보상 1점
        if flag == len(tags) and re.search(pattern_full, text, re.DOTALL):
            reward = 1.0

        print(f"[soft_no_rethink_format_reward_func] Completion {i} Reward: {reward}")
        rewards.append(reward)

    return rewards


def reflection_and_refinement(prompts, completions, completion_ids, **kwargs) -> list[float]:
    prompts = [p.strip() for p in prompts]
    completions = [c.strip() for c in completions]
    print("[Reflection and Refinement]")
    print(f"prompts: {prompts}")
    print(f"completions: {completions}")
    rewards = []
    for i, (prompt, completion) in enumerate(zip(prompts, completions)):
        # 예시: "질문: {prompt} 답변: {completion}"
        if prompt and completion:
            reward = 1.0