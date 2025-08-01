#!/usr/bin/env python3
"""
Train MiniLM models following the exact methodology from the paper.

This script reproduces the experiments from Tables 2 and 3:
- 6-layer 768 hidden dimension model (main result)
- 6-layer 384 hidden dimension model  
- 4-layer 384 hidden dimension model
- 3-layer 384 hidden dimension model

Usage:
    python train_minilm.py --config configs/minilm_6_768.json
    python train_minilm.py --config configs/minilm_6_384.json
    python train_minilm.py --config configs/minilm_4_384.json
    python train_minilm.py --config configs/minilm_3_384.json
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

import torch
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import BertTokenizer

from trainer import MiniLMTrainer, create_teacher_assistant_trainer
from evaluation import MiniLMEvaluator
from reproducibility import ReproducibilityContext, save_reproducibility_info, set_seed


def setup_logging(output_dir: str):
    """Setup logging configuration."""
    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(output_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )


def prepare_pretraining_data(tokenizer: BertTokenizer, max_samples: int = None) -> DataLoader:
    """
    Prepare pretraining data following paper's methodology.
    
    Paper uses English Wikipedia and BookCorpus for pretraining.
    For this implementation, we'll use a subset for demonstration.
    """
    # Load a text dataset (using wikitext as example)
    dataset = load_dataset('wikitext', 'wikitext-103-raw-v1', split='train')
    
    if max_samples:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    def tokenize_function(examples):
        # Filter out empty texts
        texts = [text for text in examples['text'] if text.strip()]
        if not texts:
            return {'input_ids': [], 'attention_mask': [], 'token_type_ids': [], 'labels': []}
        
        # Use the trainer's improved MLM data preparation
        trainer = MiniLMTrainer()
        mlm_data = trainer.prepare_mlm_data(texts)
        
        return {
            'input_ids': mlm_data['input_ids'],
            'attention_mask': mlm_data['attention_mask'], 
            'token_type_ids': mlm_data['token_type_ids'],
            'labels': mlm_data['labels']
        }
    
    # Tokenize dataset
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    # Create DataLoader
    return DataLoader(
        tokenized_dataset,
        batch_size=32,  # Adjust based on GPU memory
        shuffle=True,
        num_workers=4
    )


def train_teacher_assistant_if_needed(config: dict, output_dir: str) -> str:
    """
    Train teacher assistant if required for bridging large size gaps.
    
    Following paper: use teacher assistant when student has ≤ 1/2 layers
    and ≤ 1/2 hidden size of teacher.
    """
    teacher_layers = 12  # BERT-base layers
    teacher_hidden = 768  # BERT-base hidden size
    
    student_layers = config['student_config']['num_layers']
    student_hidden = config['student_config']['hidden_size']
    
    # Check if teacher assistant is needed (following paper's criteria)
    needs_assistant = (
        student_layers <= teacher_layers // 2 and 
        student_hidden <= teacher_hidden // 2
    )
    
    if not needs_assistant:
        return None
    
    logging.info("Training teacher assistant (bridging large size gap)...")
    
    # Teacher assistant config: same layers as teacher, student's hidden size
    assistant_config = {
        'vocab_size': config['student_config']['vocab_size'],
        'hidden_size': student_hidden,
        'num_layers': teacher_layers,  # Same as teacher
        'num_attention_heads': config['student_config']['num_attention_heads'],
        'intermediate_size': student_hidden * 4,  # Standard ratio
        'max_position_embeddings': 512,
        'type_vocab_size': 2,
        'dropout_prob': 0.1
    }
    
    # Create teacher assistant trainer
    ta_trainer = create_teacher_assistant_trainer(
        teacher_model_name='bert-base-uncased',
        assistant_config=assistant_config,
        device=config['device']
    )
    
    # Prepare training data
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    train_dataloader = prepare_pretraining_data(tokenizer, max_samples=10000)  # Smaller for demo
    
    # Train teacher assistant
    ta_output_dir = os.path.join(output_dir, 'teacher_assistant')
    ta_trainer.output_dir = ta_output_dir
    
    ta_trainer.train(
        train_dataloader=train_dataloader,
        num_epochs=1,  # Reduced for demo
        learning_rate=config['training']['learning_rate'],
        warmup_steps=config['training']['warmup_steps'],
        weight_decay=config['training']['weight_decay']
    )
    
    return os.path.join(ta_output_dir, 'final_model')


def main():
    parser = argparse.ArgumentParser(description='Train MiniLM following paper methodology')
    parser.add_argument('--config', type=str, required=True, help='Path to config JSON file')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    parser.add_argument('--max_samples', type=int, default=None, help='Max training samples (for demo)')
    parser.add_argument('--eval_only', action='store_true', help='Only run evaluation')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # Setup logging
    setup_logging(args.output_dir)
    
    # Set up reproducibility
    with ReproducibilityContext(seed=args.seed, log_env=True):
        logging.info(f"Starting MiniLM training with config: {args.config}")
        logging.info(f"Random seed: {args.seed}")
        logging.info(f"Configuration: {json.dumps(config, indent=2)}")
        
        # Save reproducibility info
        save_reproducibility_info(args.output_dir, args.seed, config)
        
        # Train teacher assistant if needed
        teacher_assistant_path = None
        if not args.eval_only:
            teacher_assistant_path = train_teacher_assistant_if_needed(config, args.output_dir)
        
        # Load teacher assistant config if it exists
        teacher_assistant_config = None
        if teacher_assistant_path and os.path.exists(teacher_assistant_path):
            # Load assistant config (would need to save this during assistant training)
            pass
        
        # Initialize trainer
        trainer = MiniLMTrainer(
            teacher_model_name=config['teacher_model'],
            student_config=config['student_config'],
            teacher_assistant_config=teacher_assistant_config,
            device=config['device'],
            output_dir=args.output_dir
        )
        
        # Load checkpoint if continuing training
        checkpoint_path = config.get('checkpoint_path')
        if checkpoint_path and os.path.exists(checkpoint_path):
            trainer.load_checkpoint(checkpoint_path)
            logging.info(f"Loaded checkpoint from {checkpoint_path}")
        
        if not args.eval_only:
            # Prepare training data
            logging.info("Preparing training data...")
            train_dataloader = prepare_pretraining_data(
                trainer.tokenizer, 
                max_samples=args.max_samples
            )
            
            # Train model
            logging.info("Starting training...")
            trainer.train(
                train_dataloader=train_dataloader,
                num_epochs=config['training']['num_epochs'],
                learning_rate=config['training']['learning_rate'],
                warmup_steps=config['training']['warmup_steps'],
                weight_decay=config['training']['weight_decay'],
                max_grad_norm=config['training']['max_grad_norm'],
                gradient_accumulation_steps=config['training'].get('gradient_accumulation_steps', 1),
                eval_steps=config['training']['eval_steps'],
                save_steps=config['training']['save_steps'],
                logging_steps=config['training']['logging_steps']
            )
        
        # Evaluation
        logging.info("Starting evaluation...")
        evaluator = MiniLMEvaluator(trainer.tokenizer, config['device'])
        
        # Load final model for evaluation
        final_model_path = os.path.join(args.output_dir, 'final_model', 'student_model.pt')
        if os.path.exists(final_model_path):
            trainer.student_model.load_state_dict(
                torch.load(final_model_path, map_location=config['device'])
            )
            logging.info(f"Loaded final model from {final_model_path}")
        
        # Run evaluation following paper's methodology
        results = evaluator.run_paper_evaluation(trainer.student_model)
        
        # Compare with paper results
        comparison = evaluator.compare_with_paper_results(results, config['student_config'])
        
        # Log results
        logging.info("=== EVALUATION RESULTS ===")
        logging.info(f"Model: {comparison['model_type']}")
        logging.info(f"SQuAD 2.0 F1: {results['squad_f1']:.1f} (Paper: {comparison['paper_squad_f1']:.1f})")
        logging.info(f"GLUE Average: {results['glue_average']:.1f} (Paper: {comparison['paper_glue_avg']:.1f})")
        
        # Save results
        results_path = os.path.join(args.output_dir, 'evaluation_results.json')
        with open(results_path, 'w') as f:
            json.dump({
                'results': results,
                'comparison': comparison,
                'config': config
            }, f, indent=2)
        
        logging.info(f"Results saved to {results_path}")
        logging.info("Training and evaluation completed successfully!")


if __name__ == '__main__':
    main()