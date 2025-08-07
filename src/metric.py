from sklearn.metrics import f1_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score
from nltk.translate.bleu_score import sentence_bleu
from src.rouge_metric import Rouge
import random
from konlpy.tag import Mecab
import evaluate
import tensorflow as tf

# GPU 메모리 증가를 허용하도록 설정
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)


bert_scorer = evaluate.load('bertscore')
bert_model_type = 'bert-base-multilingual-cased'

# from bleurt import score

# checkpoint = "BLEURT-20"

# scorer = score.BleurtScorer(checkpoint)

tokenizer = Mecab()


'''
2025 국립국어원 말평 한국문화 질의응답 평가 지표
선다형: Accuracy
단답형: EM
서술형: ROUGE, BERTScore, BLEURT
'''

# 선다형
# Accuracy
def calc_Accuracy(true_data, pred_data):
    return accuracy_score(true_data, pred_data)

# 단답형
# EM (Exact Match)
def calc_exact_match(true_data, pred_data):
    """
    Calculate Exact Match score where true_data may contain multiple acceptable answers separated by #
    """
    correct = 0
    total = len(true_data)
    
    for true, pred in zip(true_data, pred_data):
        # Split true answer into acceptable variations
        acceptable_answers = true.split('#')
        # Check if prediction matches any acceptable answer
        if any(pred.strip() == ans.strip() for ans in acceptable_answers):
            correct += 1
            
    return correct / total if total > 0 else 0

# 서술형
# ROUGE
def calc_ROUGE(true, pred):
    rouge_evaluator = Rouge(
        metrics=["rouge-n", "rouge-l"],
        max_n=2,
        limit_length=True,
        length_limit=1000,
        length_limit_type="words",
        use_tokenizer=True,
        apply_avg=True,
        apply_best=False,
        alpha=0.5,  # Default F1_score
        weight_factor=1.0,
    )

    scores = rouge_evaluator.get_scores(pred, true)
    
    return scores['rouge-1']['f'], scores['rouge-l']['f']
    return {
        'ROUGE_1' : scores['rouge-1']['f'],
        'ROUGE_L' : scores['rouge-l']['f']
        }

def calc_ROUGE_1(true, pred):
    rouge_evaluator = Rouge(
        metrics=["rouge-n", "rouge-l"],
        max_n=2,
        limit_length=True,
        length_limit=1000,
        length_limit_type="words",
        use_tokenizer=True,
        apply_avg=True,
        apply_best=False,
        alpha=0.5,  # Default F1_score
        weight_factor=1.0,
    )

    scores = rouge_evaluator.get_scores(pred, true)
    return scores['rouge-1']['f']
    


def calc_ROUGE_L(true, pred):
    rouge_evaluator = Rouge(
        metrics=["rouge-n", "rouge-l"],
        max_n=2,
        limit_length=True,
        length_limit=1000,
        length_limit_type="words",
        use_tokenizer=True,
        apply_avg=True,
        apply_best=False,
        alpha=0.5,  # Default F1_score
        weight_factor=1.0,
    )

    scores = rouge_evaluator.get_scores(pred, true)
    return scores['rouge-l']['f']

# # BLEURT
def calc_bleurt(true_data, pred_data):
    if type(true_data[0]) is list:
        true_data = list(map(lambda x: x[0], true_data))

    scores = scorer.score(references=true_data, candidates=pred_data, batch_size=64)

    return sum(scores) / len(scores)

# BERTScore
def calc_bertscore(true_data, pred_data):
    if type(true_data[0]) is list:
        true_data = list(map(lambda x: x[0], true_data))

    scores = bert_scorer.compute(predictions=pred_data, references=true_data, model_type=bert_model_type)

    return sum(scores['f1']) / len(scores['f1'])
