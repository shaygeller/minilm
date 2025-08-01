import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import BertModel, BertTokenizer, get_linear_schedule_with_warmup
from typing import Optional, Dict, List
import logging
import os
from tqdm import tqdm
import json
import numpy as np
from .distillation import MiniLMDistiller
from .model import MiniLMTransformer, TeacherAssistant


class MiniLMForMaskedLM(nn.Module):
    """MiniLM model with MLM head for combined distillation + MLM training"""
    
    def __init__(self, minilm_model: MiniLMTransformer):
        super().__init__()
        self.minilm = minilm_model
        # MLM prediction head
        self.mlm_head = nn.Linear(minilm_model.hidden_size, minilm_model.word_embeddings.num_embeddings)
        
    def forward(self, input_ids, attention_mask=None, token_type_ids=None, labels=None):
        # Get MiniLM outputs
        hidden_states, pooled_output, attention_probs, value_relation, values = self.minilm(
            input_ids, attention_mask, token_type_ids
        )
        
        # MLM predictions
        mlm_logits = self.mlm_head(hidden_states)
        
        mlm_loss = None
        if labels is not None:
            # Compute MLM loss only on masked tokens (labels != -100)
            loss_fct = nn.CrossEntropyLoss()
            mlm_loss = loss_fct(mlm_logits.view(-1, mlm_logits.size(-1)), labels.view(-1))
        
        return {
            'mlm_loss': mlm_loss,
            'mlm_logits': mlm_logits,
            'hidden_states': hidden_states,
            'attention_probs': attention_probs,
            'value_relation': value_relation,
            'values': values
        }


class MiniLMTrainer:
    """
    MiniLM trainer implementing the exact methodology from the paper.
    
    Key features:
    1. Task-agnostic distillation using masked language modeling
    2. Deep self-attention distillation from teacher's last layer
    3. Support for teacher assistant for bridging large size gaps
    4. Follows paper's hyperparameters and training procedure
    """
    
    def __init__(
        self,
        teacher_model_name: str = 'bert-base-uncased',
        student_config: Dict = None,
        teacher_assistant_config: Optional[Dict] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        output_dir: str = './outputs'
    ):
        self.device = device
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Initialize tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(teacher_model_name)
        
        # Initialize teacher model
        self.teacher_model = BertModel.from_pretrained(teacher_model_name)
        
        # Default student config (6-layer, 768 hidden as in paper)
        if student_config is None:
            student_config = {
                'vocab_size': self.tokenizer.vocab_size,
                'hidden_size': 768,
                'num_layers': 6,
                'num_attention_heads': 12,
                'intermediate_size': 3072,
                'max_position_embeddings': 512,
                'type_vocab_size': 2,
                'dropout_prob': 0.1,
                'pad_token_id': self.tokenizer.pad_token_id
            }
        
        # Initialize student model with MLM head
        base_student_model = MiniLMTransformer(**student_config)
        self.student_model = MiniLMForMaskedLM(base_student_model)
        
        # Initialize teacher assistant if config provided
        self.teacher_assistant = None
        if teacher_assistant_config is not None:
            self.teacher_assistant = TeacherAssistant(**teacher_assistant_config)
        
        # Initialize distiller
        self.distiller = MiniLMDistiller(
            teacher_model=self.teacher_model,
            student_model=self.student_model,
            teacher_assistant=self.teacher_assistant,
            device=device
        )
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
    
    def prepare_mlm_data(self, texts: List[str], mask_prob: float = 0.15) -> Dict:
        """
        Prepare masked language modeling data following BERT's exact procedure.
        
        BERT's masking strategy:
        - 15% of tokens are selected for masking
        - Of these 15%: 80% replaced with [MASK], 10% with random token, 10% unchanged
        - Special tokens ([CLS], [SEP], [PAD]) are never masked
        
        Args:
            texts: List of input texts
            mask_prob: Probability of selecting tokens for masking (default 0.15)
        
        Returns:
            Dictionary with tokenized and masked inputs
        """
        # Tokenize texts
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        token_type_ids = encoded.get('token_type_ids', torch.zeros_like(input_ids))
        
        # Create MLM labels (copy of original input_ids)
        labels = input_ids.clone()
        
        # Create probability matrix for token selection
        probability_matrix = torch.full(labels.shape, mask_prob)
        
        # Don't mask special tokens ([CLS], [SEP], [PAD])
        special_tokens_mask = [
            self.tokenizer.get_special_tokens_mask(val, already_has_special_tokens=True)
            for val in labels.tolist()
        ]
        probability_matrix.masked_fill_(torch.tensor(special_tokens_mask, dtype=torch.bool), value=0.0)
        
        # Don't mask padding tokens
        probability_matrix.masked_fill_(attention_mask == 0, value=0.0)
        
        # Select tokens to be masked/changed (15% of non-special tokens)
        masked_indices = torch.bernoulli(probability_matrix).bool()
        
        # Set labels to -100 for tokens we don't want to predict (not selected for masking)
        labels[~masked_indices] = -100
        
        # Of the selected tokens (15%):
        # 80% of the time: replace with [MASK] token
        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.convert_tokens_to_ids(self.tokenizer.mask_token)
        
        # 10% of the time: replace with random token (excluding special tokens)
        indices_random = torch.bernoulli(torch.full(labels.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        # Generate random token IDs (excluding special tokens)
        vocab_size = len(self.tokenizer)
        special_token_ids = set([
            self.tokenizer.cls_token_id,
            self.tokenizer.sep_token_id, 
            self.tokenizer.pad_token_id,
            self.tokenizer.mask_token_id,
            self.tokenizer.unk_token_id
        ])
        
        # Create list of valid token IDs (excluding special tokens)
        valid_token_ids = [i for i in range(vocab_size) if i not in special_token_ids]
        random_words = torch.randint(len(valid_token_ids), labels.shape, dtype=torch.long)
        random_words = torch.tensor([valid_token_ids[i] for i in random_words.flatten()]).reshape(labels.shape)
        input_ids[indices_random] = random_words[indices_random]
        
        # 10% of the time: keep original token (no change needed)
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'token_type_ids': token_type_ids,
            'labels': labels
        }
    
    def train(
        self,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        num_epochs: int = 1,
        learning_rate: float = 5e-4,
        warmup_steps: int = 4000,
        weight_decay: float = 0.01,
        max_grad_norm: float = 1.0,
        gradient_accumulation_steps: int = 1,
        eval_steps: int = 5000,
        save_steps: int = 10000,
        logging_steps: int = 100
    ):
        """
        Train MiniLM student model following paper's methodology.
        
        Paper's hyperparameters:
        - Learning rate: 5e-4 for 6-layer 768d model
        - Batch size: 1024 (adjust based on GPU memory)
        - Training steps: 400,000
        - Warmup steps: 4,000
        - Linear decay after warmup
        """
        # Calculate total training steps
        total_steps = len(train_dataloader) * num_epochs
        
        # Initialize optimizer and scheduler following paper
        optimizer = optim.Adam(
            self.student_model.parameters(),
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=weight_decay
        )
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Training loop
        self.student_model.train()
        running_loss = 0.0
        running_att_loss = 0.0
        running_vr_loss = 0.0
        running_mlm_loss = 0.0
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            epoch_iterator = tqdm(train_dataloader, desc=f"Epoch {epoch}")
            
            for step, batch in enumerate(epoch_iterator):
                # Move batch to device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                token_type_ids = batch.get('token_type_ids', None)
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(self.device)
                labels = batch.get('labels', None)
                if labels is not None:
                    labels = labels.to(self.device)
                
                # Forward pass through distillation with MLM
                loss, loss_dict = self.distiller.distill_step(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                    labels=labels,
                    alpha=1.0,  # Attention transfer loss weight
                    beta=1.0    # Value relation transfer loss weight
                )
                
                # Scale loss for gradient accumulation
                loss = loss / gradient_accumulation_steps
                
                # Backward pass
                loss.backward()
                
                # Update running losses
                running_loss += loss_dict['total_loss']
                running_att_loss += loss_dict['attention_loss']
                running_vr_loss += loss_dict['value_relation_loss']
                running_mlm_loss += loss_dict['mlm_loss']
                
                # Gradient accumulation: only update weights every N steps
                if (step + 1) % gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    
                    self.global_step += 1
                
                # Logging (only after optimizer steps)
                if self.global_step % logging_steps == 0 and (step + 1) % gradient_accumulation_steps == 0:
                    # Account for gradient accumulation in averaging
                    effective_steps = logging_steps * gradient_accumulation_steps
                    avg_loss = running_loss / effective_steps
                    avg_att_loss = running_att_loss / effective_steps
                    avg_vr_loss = running_vr_loss / effective_steps
                    avg_mlm_loss = running_mlm_loss / effective_steps
                    
                    self.logger.info(
                        f"Step {self.global_step}: Loss={avg_loss:.4f}, "
                        f"MLM_Loss={avg_mlm_loss:.4f}, "
                        f"Att_Loss={avg_att_loss:.4f}, VR_Loss={avg_vr_loss:.4f}, "
                        f"LR={scheduler.get_last_lr()[0]:.2e}"
                    )
                    
                    running_loss = 0.0
                    running_att_loss = 0.0
                    running_vr_loss = 0.0
                    running_mlm_loss = 0.0
                
                # Evaluation
                if eval_dataloader and self.global_step % eval_steps == 0:
                    eval_results = self.evaluate(eval_dataloader)
                    self.logger.info(f"Eval results at step {self.global_step}: {eval_results}")
                    self.student_model.train()
                
                # Save checkpoint
                if self.global_step % save_steps == 0:
                    self.save_checkpoint()
                
                # Update progress bar
                epoch_iterator.set_postfix({
                    'loss': f"{loss_dict['total_loss']:.4f}",
                    'att_loss': f"{loss_dict['attention_loss']:.4f}",
                    'vr_loss': f"{loss_dict['value_relation_loss']:.4f}"
                })
        
        # Final save
        self.save_checkpoint(is_final=True)
    
    def evaluate(self, eval_dataloader: DataLoader) -> Dict:
        """Evaluate student model on validation data."""
        self.student_model.eval()
        total_loss = 0.0
        total_att_loss = 0.0
        total_vr_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Evaluating"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                token_type_ids = batch.get('token_type_ids', None)
                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(self.device)
                
                loss, loss_dict = self.distiller.distill_step(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )
                
                total_loss += loss_dict['total_loss']
                total_att_loss += loss_dict['attention_loss']
                total_vr_loss += loss_dict['value_relation_loss']
                num_batches += 1
        
        return {
            'eval_loss': total_loss / num_batches,
            'eval_attention_loss': total_att_loss / num_batches,
            'eval_value_relation_loss': total_vr_loss / num_batches
        }
    
    def save_checkpoint(self, is_final: bool = False):
        """Save model checkpoint."""
        if is_final:
            checkpoint_dir = os.path.join(self.output_dir, 'final_model')
        else:
            checkpoint_dir = os.path.join(self.output_dir, f'checkpoint-{self.global_step}')
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save student model state dict
        torch.save(self.student_model.state_dict(), 
                  os.path.join(checkpoint_dir, 'student_model.pt'))
        
        # Save teacher assistant if exists
        if self.teacher_assistant:
            torch.save(self.teacher_assistant.state_dict(),
                      os.path.join(checkpoint_dir, 'teacher_assistant.pt'))
        
        # Save training state
        training_state = {
            'global_step': self.global_step,
            'epoch': self.epoch
        }
        
        with open(os.path.join(checkpoint_dir, 'training_state.json'), 'w') as f:
            json.dump(training_state, f)
        
        self.logger.info(f"Saved checkpoint to {checkpoint_dir}")
    
    def load_checkpoint(self, checkpoint_dir: str):
        """Load model checkpoint."""
        # Load student model
        student_path = os.path.join(checkpoint_dir, 'student_model.pt')
        if os.path.exists(student_path):
            self.student_model.load_state_dict(torch.load(student_path, map_location=self.device))
            self.logger.info(f"Loaded student model from {student_path}")
        
        # Load teacher assistant if exists
        if self.teacher_assistant:
            ta_path = os.path.join(checkpoint_dir, 'teacher_assistant.pt')
            if os.path.exists(ta_path):
                self.teacher_assistant.load_state_dict(torch.load(ta_path, map_location=self.device))
                self.logger.info(f"Loaded teacher assistant from {ta_path}")
        
        # Load training state
        state_path = os.path.join(checkpoint_dir, 'training_state.json')
        if os.path.exists(state_path):
            with open(state_path, 'r') as f:
                training_state = json.load(f)
            self.global_step = training_state['global_step']
            self.epoch = training_state['epoch']
            self.logger.info(f"Loaded training state: step {self.global_step}, epoch {self.epoch}")


def create_teacher_assistant_trainer(
    teacher_model_name: str,
    assistant_config: Dict,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> MiniLMTrainer:
    """
    Create trainer for teacher assistant model.
    
    Following paper: first distill teacher into assistant with same layer count
    but smaller hidden size, then use assistant to train final student.
    """
    return MiniLMTrainer(
        teacher_model_name=teacher_model_name,
        student_config=assistant_config,
        teacher_assistant_config=None,  # No assistant for the assistant
        device=device
    )