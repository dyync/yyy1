import torch
import json
import yaml
from typing import List, Dict, Any
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import Dataset
import os
from datetime import datetime
import logging

class LoRATrainer:
    def __init__(self, config_path: str = "./config.yaml"):
        self.config = self.load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
    def load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def setup_model_and_tokenizer(self):
        """Initialize model and tokenizer with quantization"""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Setting up model and tokenizer")
        
        # Configure 4-bit quantization
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config["training"]["model_name"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config["training"]["model_name"],
            trust_remote_code=True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        # Configure LoRA
        peft_config = LoraConfig(
            lora_alpha=self.config["lora"]["lora_alpha"],
            lora_dropout=self.config["lora"]["lora_dropout"],
            r=self.config["lora"]["r"],
            target_modules=self.config["lora"]["target_modules"],
            task_type=self.config["lora"]["task_type"],
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()
    
    def prepare_dataset(self, training_data: List[Dict[str, str]]) -> Dataset:
        """Prepare dataset for training"""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Preparing dataset")
        
        # Format training examples
        formatted_data = []
        for example in training_data:
            if "instruction" in example and "input" in example and "output" in example:
                text = f"### Instruction:\n{example['instruction']}\n\n### Input:\n{example['input']}\n\n### Response:\n{example['output']}"
                formatted_data.append({"text": text})
        
        return Dataset.from_list(formatted_data)
    
    def setup_trainer(self, train_dataset: Dataset):
        """Set up the SFT trainer"""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Setting up trainer")
        
        training_args = TrainingArguments(
            output_dir=self.config["training"]["output_dir"],
            num_train_epochs=self.config["training"]["num_train_epochs"],
            per_device_train_batch_size=self.config["training"]["per_device_train_batch_size"],
            gradient_accumulation_steps=self.config["training"]["gradient_accumulation_steps"],
            learning_rate=self.config["training"]["learning_rate"],
            fp16=self.config["training"]["fp16"],
            save_steps=self.config["training"]["save_steps"],
            logging_steps=self.config["training"]["logging_steps"],
            max_steps=-1,
            optim="paged_adamw_8bit",
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            report_to="none"
        )
        
        self.trainer = SFTTrainer(
            model=self.model,
            train_dataset=train_dataset,
            peft_config=None,  # Already applied
            dataset_text_field="text",
            tokenizer=self.tokenizer,
            args=training_args,
            max_seq_length=self.config["training"]["max_seq_length"],
            packing=False
        )
    
    def train(self, training_data: List[Dict[str, str]]):
        """Execute the training process"""
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting training")
        
        # Setup model and tokenizer
        self.setup_model_and_tokenizer()
        
        # Prepare dataset
        dataset = self.prepare_dataset(training_data)
        
        # Setup trainer
        self.setup_trainer(dataset)
        
        # Start training
        self.trainer.train()
        
        # Save the final model
        output_dir = f"{self.config['training']['output_dir']}/final_model"
        self.trainer.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        
        print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Training completed. Model saved to {output_dir}")
        
        return output_dir
    
    def generate_plots(self, prompt: str, num_samples: int = 5, temperature: float = 0.8) -> List[str]:
        """Generate multiple plot variations"""
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model and tokenizer not initialized")
        
        generated_plots = []
        
        for _ in range(num_samples):
            inputs = self.tokenizer(
                f"### Instruction:\nWrite a detailed plot summary based on the following description:\n\n### Input:\n{prompt}\n\n### Response:\n",
                return_tensors="pt",
                truncation=True,
                max_length=512
            )
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids.cuda(),
                    max_new_tokens=self.config["evaluation"]["max_new_tokens"],
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract only the response part
            response_start = generated_text.find("### Response:") + len("### Response:")
            plot = generated_text[response_start:].strip()
            generated_plots.append(plot)
        
        return generated_plots

# Singleton instance
trainer_instance = None

def get_trainer(config_path: str = "./config.yaml"):
    """Get or create the trainer instance"""
    global trainer_instance
    if trainer_instance is None:
        trainer_instance = LoRATrainer(config_path)
    return trainer_instance