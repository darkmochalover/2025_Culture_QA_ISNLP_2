export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES=0
export TORCHDYNAMO_VERBOSE=1
# export HF_HUB_ENABLE_HF_TRANSFER=0

HUGGINGFACE_TOKEN="(insert your Hugging Face token here)"

huggingface-cli login --token ${HUGGINGFACE_TOKEN}

python -m run.train_GRPO  \
  --model_id trillionlabs/Tri-21B \
  --data_dir ./resource/data/QA/ \
  --save_result ./resource/output  \
  --save_model ./resource/model  \
  --device cuda:0 \
  --do_peft True \
  --lora_r 32 \
  --lora_alpha 64 \
  --lora_dropout 0.0 \
  --epoch 10 \
  --lr 1e-4 \
  --weight_decay 0.1 \
  --batch_size 1 \
  --gradient_accumulation_steps 1 \
  --target_modules 'all_linear' \
  --preprocess_type 'default' \
    --prompt "- 당신은 한국의 전통 문화와 역사, 문법, 사회, 과학기술 등 다양한 분야에 대해 잘 알고 있는 유능한 AI 어시스턴트이다.
            - 현재 날짜는 $(date +"%Y-%m-%d %H:%M:%S")이다. 다음 4단계의 추론 과정과 제시하는 형식에 꼭 맞추어 사용자의 질문에 대해 친절하고 정확하게 답변한다.
            1. 추론 : 추론 과정은 <추론>{추론}</추론> 형식으로 명시하여 작성한다. 반드시 열고 닫는 태그 <추론>와 </추론>를 포함해야 한다.
            2. 답안 : 답안은 <답변>{답변}</답변> 형태로 명시하여 작성한다. 반드시 열고 닫는 태그 <답변>와 </답변>를 포함해야 한다.
            <tool_call> 태그는 절대로 사용하지 말 것." \
  --wandb True \


