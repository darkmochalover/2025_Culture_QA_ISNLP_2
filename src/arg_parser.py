import argparse

from datetime import datetime, timezone, timedelta

def get_args():
    parser = argparse.ArgumentParser(prog="train", description="Training about Conversational Context Inference.")
    
    g = parser.add_argument_group("Common Parameter")
    g.add_argument("--model_id", type=str, required=True, help="model file path")
    g.add_argument("--tokenizer", type=str, help="huggingface tokenizer path")
    g.add_argument("--experiment_desc", type=str, default="type_adapter(3)+cls_loss", help="model type (type_adapter(3)+cls_loss / baseline / type_adapter(3) + general / ...")
    
    g.add_argument("--device", type=str, required=True, help="device to load the model")
    g.add_argument("--use_auth_token", type=str, help="Hugging Face token for accessing gated models")
    g.add_argument("--target_modules", type=str, default="all_linear", help="all_linear / with_lm_head \ with_emb_token")
    g.add_argument("--saved_checkpoint_dir", type=str, default=None, help="saved checkpoint directory")
    
    g = parser.add_argument_group("Data Parameter")
    g.add_argument("--dataset_type", type=str, default="all", help="dataset type (all / span / choice / generative)")
    g.add_argument("--preprocess_type", type=str, default="default", help="preprocess type (default / special_token / ...)")
    g.add_argument("--data_dir", type=str, required=True, help="input filename")
    
    # save directory : 결과파일 및 모델 저장 경로
    g.add_argument("--save_result", type=str, required=True, help="output filename")
    g.add_argument("--save_model", type=str, default="resource/model", help="model save path")
    
    g = parser.add_argument_group("Trainer Parameter")
    g.add_argument("--trainer_type", type=str, default="Trainer", help="trainer type (ORPOTrainer / PPOTrainer / SFTTrainer / Trainer)")
    g.add_argument("--epoch", type=int, default=5, help="training epoch")
    g.add_argument("--lr", type=float, default=2e-5, help="learning rate")
    g.add_argument("--gradient_accumulation_steps", type=int, default=10, help="gradient accumulation steps")
    
    g.add_argument("--batch_size", type=int, default=2, help="batch size")
    g.add_argument("--seed", type=int, default=42, help="random seed")
    g.add_argument("--scheduler_type", type=str, default="linear", help="scheduler type")
    g.add_argument("--warmup_steps", type=int, default=20, help="warmup steps")
    g.add_argument("--weight_decay", type=float, default=0.01, help="weight decay")
    g.add_argument("--save_total_limit", type=int, default=5, help="save total limit")
    g.add_argument("--max_seq_len", type=int, default=1024, help="max sequence length")
    g.add_argument("--prompt_type", type=str, default='default_q', help="prompt type")
    g.add_argument("--prompt", type=str, default="You are a helpful AI assistant. Please answer the user's questions kindly. 당신은 유능한 AI 어시스턴트 입니다. 사용자의 질문에 대해 친절하게 답변해주세요.", help="prompt")
    
    g.add_argument("--mode", type = str, default="train" , help = "concat file others")
    
    g.add_argument("--unsloth", type = str , default="True" , help = "concat file others")
    g.add_argument("--question_type", type = str, default="all" , help = "question_type : (all / 선다형 / 서술형 / 단답형)")



    
    g = parser.add_argument_group("Quantization Parameter")
    g.add_argument("--do_peft", type=str, default="True", help="PEFT or not")
    g.add_argument("--quantization", action="store_true", help="quantization flag")
    g.add_argument("--4bit", action="store_true", help="4bit quantization flag")
    g.add_argument("--parallel_mode", default="dist_flash_attn", help="flash attention mode")
    
    g.add_argument("--lora_r", type=int, default=8, help="lora r value")
    g.add_argument("--lora_alpha", type=int, default=16, help="lora alpha value")
    g.add_argument("--lora_dropout", type=float, default=0.05, help="lora dropout value")
    
    g = parser.add_argument_group("Wandb Options")
    g.add_argument("--wandb", type = bool, default=False , help = "concat file others")
    g.add_argument("--wandb_run_name", type=str, default=f'{datetime.now(timezone(timedelta(hours=9))).strftime("%Y-%m-%d-%H-%M")}', help="wandb run name")
    g.add_argument("--wandb_project_name", type=str, default="Korean_DCS_2024", help="wandb project name")
    g.add_argument("--wandb_entity", type=str, default="darkmochalover", help="wandb entity name")
    
    g = parser.add_argument_group("Inference Strategy")
    g.add_argument("--num_beams", type=int, default=1, help="num beams")
    g.add_argument("--top_k", type=int, default=50, help="top k")
    g.add_argument("--top_p", type=float, default=1.0, help="top p")
    g.add_argument("--num_sc_samples", type=int, default=5, help="SC sampling num")
    
    g.add_argument("--trainer", type=bool, default=True, help="Trainer usage")
    
    g = parser.add_argument_group("Multi-Adapter Options")
    g.add_argument("--choice_adapter_dir", type=str, default="None", help="saved choice adapter directory")
    g.add_argument("--generation_adapter_dir", type=str, default="None", help="saved generative adapter directory")
    g.add_argument("--short_answer_adapter_dir", type=str, default="None", help="saved short answer adapter directory")
    g.add_argument("--general_adapter_dir", type=str, default="None", help="saved general adapter directory")
    
    args = parser.parse_args()
    return args
