# trillionlabs/Tri-7B

export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES=1
export TORCHDYNAMO_VERBOSE=1

# 반복문을 통해 여러 체크포인트에 대해 추론을 진행
# checkpoint_num은 체크포인트의 인덱스 번호임 (예: checkpoint-100, checkpoint-200 등)
# save_result은 추론 결과를 저장할 파일 경로 (이때, 어떤 체크포인트에 대한 결과인지 명시하기 위해 checkpoint_num을 포함)
# ./resource/model/trillionlabs/Tri-21B/2025-07-31-03-05/checkpoint-$checkpoint_num  \
export HF_HUB_ENABLE_HF_TRANSFER=0

for checkpoint_num in 260
do
  echo "\n\n-----------------------------------------------------------------------------------"
  echo "Processing checkpoint-$checkpoint_num"

  python -m run.eval_ajin \
    --model_id ./resource/model/2025-07-31-03-05/checkpoint-260 \
    --data_dir ./resource/data/QA/ \
    --save_result ./resource/output/trillionlabs/Tri-21B/0731-0305/prompt_test_checkpoint-$checkpoint_num.json \
    --unsloth "True"\
    --device cuda \
    --batch_size 2 \
    --prompt "- 당신은 한국의 전통 문화와 역사, 문법, 사회, 과학기술 등 다양한 분야에 대해 잘 알고 있는 유능한 AI 어시스턴트이다.
              - 현재 날짜는 $(date +"%Y-%m-%d %H:%M:%S")이다. 
              [공동 지침]
              다음 2단계의 추론 과정과 제시하는 형식에 꼭 맞추어 사용자의 질문에 대해 친절하고 정확하게 답변한다.
              1. 추론 : 추론 과정은 <추론>{추론}</추론> 형식으로 명시하여 작성한다. 반드시 열고 닫는 태그 <추론>와 </추론>를 포함해야 한다.
              2. 답안 : 답안은 <답변>{답변}</답변> 형태로 명시하여 작성한다. 반드시 열고 닫는 태그 <답변>와 </답변>를 포함해야 한다.
              <tool_call> 태그는 절대로 사용하지 말 것." \
    --gradient_accumulation_steps 16 \
    --preprocess_type 'default' 
done

