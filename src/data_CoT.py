import json

import torch
from torch.utils.data import Dataset
import re

from src.make_chat import make_chat

class CustomDataset(Dataset):
    def __init__(self, fname, tokenizer, prompt=None, mode=None):
        DEBUG = True
        IGNORE_INDEX=-100
        self.inp = []
        self.label = []
        self.att = []
        self.prompts = []
        self.ground_truth_text = [] ## 정답 "텍스트" 저장 
        self.question_type_list = []
        
        self.return_text = False
        self.question_type = {
            "선다형": 0,
            "서술형": 0,
            "단답형": 0,
            "순서나열형": 0
        }
        
        if prompt is not None:
            PROMPT = prompt
        else:
            # 기본 프롬프트 설정
            # 한국 문화와 역사, 문법, 사회, 과학기술 등 다양한 분야에 대한 질문에 답변하는 AI 어시스턴트
            # 동일한 문장을 반복하지 않도록 주의
            PROMPT = '''You are a helpful AI assistant. Please answer the user's questions kindly.\n 
                당신은 한국의 전통 문화와 역사, 문법, 사회, 과학기술 등 다양한 분야에 대해 잘 알고 있는 유능한 AI 어시스턴트이다. 사용자의 질문에 대해 친절하게 답변하라.\n 
                추론 과정은 <추론>{추론}</추론> 형식으로 명시하여 작성하세요. 반드시 열고 닫는 태그 <추론>와 </추론>를 포함해야 한다.\n 
                그 이후 최종 답안은 <자기검증>{답변}</자기검증> 형태로 명시하여 작성하세요. 반드시 열고 닫는 태그 <자기검증>와 </자기검증>를 포함해야 한다.\n '''

        with open(fname, "r") as f:
            data = json.load(f)

        for example in data:
            '''
            여기서 순서나열형인 경우, 포맷 "순서나열형"으로 변경
            '''
            if example["input"].get("question_type") == "단답형":
                raw_q = example["input"]["question"].replace("\\n", "\n").replace("\\t", "\t")

                # "배열" 또는 "나열" 키워드로 순서형 가능성 탐지
                if "배열" in raw_q or "나열" in raw_q:
                    # 질문 전체에서 보기 패턴 찾기 (줄바꿈 기준이 아닌)
                    # 더 유연한 패턴: ㄱ. ㄱ) ㄱ: ㄱ- 등 다양한 형태 지원, 각 보기를 개별적으로 매칭
                    pattern = re.compile(r'([ㄱ-ㅎ])[\.\)\:\-]*\s*([^ㄱ-ㅎ]+?)(?=\s*[ㄱ-ㅎ][\.\)\:\-]*\s*|$)')
                    choices_found = pattern.findall(raw_q)

                    if choices_found:
                        # 여기서는 포맷 정제 없이 type만 바꿈
                        example["input"]["question_type"] = "순서나열형"
            
            user_prompt = make_chat(example["input"])
            message = [
                {"role": "system", "content": PROMPT},
                {"role": "user", "content": user_prompt},
            ]
            
            user_prompt = tokenizer.apply_chat_template(
                message,
                add_generation_prompt=True,
                enable_thinking=True,
                tokenize=False,
            )
            
            source = tokenizer.apply_chat_template(
                message,
                add_generation_prompt=True,
                return_tensors="pt",
                enable_thinking=True
            )
            
            if mode != "test": # train / dev
                target = example["output"]["answer"] if isinstance(example["output"], dict) else example["output"]
                
                # 선다형 label 처리
                if example["input"]["question_type"] == "선다형":
                    _, choices = parse_mc_question(example["input"]["question"])
                    answer_map = {c.split('.')[0]: c for c in choices}
                    target = answer_map.get(target.strip(), target.strip())
                    
                    if '.' in target:
                        num = target.split('.', 1)[0]
                        target = f"{num}"
                    else:
                        target = f"{target}"
                 
                # 새로운 방식: 정답을 그대로 저장 (보상함수에서 #으로 쪼개서 평가)
                target = target.strip()
                self.ground_truth_text.append(target)
                target += tokenizer.eos_token
                
                # DEBUG = False
                # if DEBUG:
                #     print(f'\n[DBG] target: {self.ground_truth_text}')
                #     input()
                # DEBUG = False

                
                if self.return_text == False:
                    ans = tokenizer(target,
                            return_attention_mask=False,
                            return_tensors="pt",
                            # max_length=1024, 
                            # truncation=True
                            )

                    ans["input_ids"] = ans["input_ids"].type(torch.int64)
                    
                    labels = torch.concat((torch.LongTensor([IGNORE_INDEX] * source[0].shape[0]),
                                    ans["input_ids"][0]))
                else:
                    # labels = ans
                    labels = target 
                    
                input_ids = torch.concat((source[0],
                                        ans["input_ids"][0]))
                # labels = torch.concat((torch.LongTensor([IGNORE_INDEX] * source[0].shape[0]),
                #                     ans["input_ids"][0]))
                
                CHAT_DEBUG = False
                if CHAT_DEBUG:
                    # print(f'\n[DBG] ans: {labels}')
                    input_text = tokenizer.decode(input_ids, skip_special_tokens=False)
                    print(f'\n[DBG] input_text: {input_text}')
                    # print(f'\n[DBG] labels: {labels}')
                
                self.inp.append(input_ids)
                self.att.append(input_ids.ne(tokenizer.pad_token_id))
                self.label.append(labels)
                self.prompts.append(user_prompt)  # ← 각 샘플의 prompt 저장
                self.question_type_list.append(example["input"]["question_type"])
                        
            else: # test
                input_ids = source[0]
                labels = None
                
                CHAT_DEBUG = False
                if CHAT_DEBUG:
                    input_text = tokenizer.decode(input_ids, skip_special_tokens=False)
                    print(f'\n[DBG] input_text: {input_text}')
                    # input()
                
                self.inp.append(input_ids)
                self.prompts.append(user_prompt)
                self.att.append(input_ids.ne(tokenizer.pad_token_id))
                self.label.append(labels)
                self.question_type_list.append(example["input"]["question_type"])
                self.ground_truth_text.append(labels)
            
    
        self.question_type['선다형'] += copied_data_count

    def __len__(self):
        return len(self.inp)

    def get_question_type(self):
        return self.question_type
    
    def __getitem__(self, idx):
        return {    "input_ids": self.inp[idx],
                    "attention_mask": self.att[idx],
                    "labels": self.label[idx],
                    "prompt": self.prompts[idx],
                    "ground_truth": self.ground_truth_text[idx],
                    "question_type": self.question_type_list[idx]
                    }


class DataCollatorForSupervisedDataset(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, instances):
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(ids) for ids in input_ids], batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence([torch.tensor(lbls) for lbls in labels], batch_first=True, padding_value=-100)
        batch = {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': input_ids.ne(self.tokenizer.pad_token_id),
        }
        # token_type_ids가 있으면 제거 (더 확실하게)
        if 'token_type_ids' in batch:
            del batch['token_type_ids']
        return batch


class DataCollatorForInferenceDataset(object):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, instances):
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        return {
            'input_ids': input_ids,
            'labels': labels,
            'attention_mask': input_ids.ne(self.tokenizer.pad_token_id),
        }

def parse_mc_question(raw_question: str):
    raw_question = raw_question.replace("\\n", "\n").replace("\\t", "\t")

    # parts = raw_question.strip().split("\n", 1)
    parts = raw_question.strip().split("1\t", 1)
    q_text = parts[0].strip()
    
    choices_text = "1\t"+parts[1] if len(parts) > 1 else ""

    # choices = re.findall(r'(\d+)\s*[)\t.]\s*(\S+)', choices_text)
    # 정규표현식으로 선지 추출 (1\t보기 or 1. 보기 or 1) 보기 등 대응)
    choices = re.findall(r'(\d+)[\t\.\)]?\s*(.+?)(?=(?:\s\d[\t\.\)]|\s*$))', choices_text)
    
    # 현재 공백으로 번호와 텍스트 구분 [ (1\t보기 or 1. 보기 or 1) 보기 등 변경가능 ]
    formatted_choices = [f"{num}.{text.rstrip()}" for num, text in choices]
    
    return q_text, formatted_choices

'''
순서나열형 질문을 파싱하는 함수
'''
def parse_ordering_question(raw_question: str):
    raw_question = raw_question.replace("\\n", "\n").replace("\\t", "\t")
    
    # 질문 전체에서 보기 패턴 찾기
    # 더 유연한 패턴: ㄱ. ㄱ) ㄱ: ㄱ- 등 다양한 형태 지원, 각 보기를 개별적으로 매칭
    pattern = re.compile(r'([ㄱ-ㅎ])[\.\)\:\-]*\s*([^ㄱ-ㅎ]+?)(?=\s*[ㄱ-ㅎ][\.\)\:\-]*\s*|$)')
    choices_found = pattern.findall(raw_question)
    
    # 질문 본문과 보기 분리
    if choices_found:
        # 첫 번째 보기 이전까지를 질문으로, 나머지를 보기로
        first_choice_pos = raw_question.find(choices_found[0][0])
        if first_choice_pos != -1:
            q_main = raw_question[:first_choice_pos].strip()
            q_choices_text = raw_question[first_choice_pos:].strip()
        else:
            q_main, q_choices_text = raw_question, ""
    else:
        q_main, q_choices_text = raw_question, ""

    # 보기 정제 - 모든 보기를 ㄱ. 형태로 통일
    formatted_choices = [f"{char}. {text.strip()}" for char, text in choices_found]

    return q_main.strip(), formatted_choices
