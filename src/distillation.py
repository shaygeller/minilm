import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
from transformers import BertModel, BertTokenizer


class MiniLMDistillationLoss(nn.Module):
    """
    MiniLM distillation loss implementing deep self-attention distillation.
    
    Following the paper's methodology:
    1. Self-attention distribution transfer (KL-divergence on queries-keys scaled dot-product)
    2. Self-attention value-relation transfer (KL-divergence on values-values scaled dot-product)
    """
    
    def __init__(self):
        super().__init__()
        
    def kl_divergence_loss(self, student_probs: torch.Tensor, teacher_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute KL divergence loss between teacher and student probability distributions.
        
        Following the correct KL divergence formula: KL(P||Q) = sum(P * log(P/Q))
        For distillation, we want KL(teacher||student) to minimize difference.
        
        Args:
            student_probs: Student attention probabilities [batch_size, num_heads, seq_len, seq_len]
            teacher_probs: Teacher attention probabilities [batch_size, num_heads, seq_len, seq_len]
        
        Returns:
            KL divergence loss scalar
        """
        # Ensure probabilities are properly normalized and add numerical stability
        eps = 1e-8
        teacher_probs = teacher_probs + eps
        student_probs = student_probs + eps
        
        # Normalize to ensure valid probability distributions
        teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)
        student_probs = student_probs / student_probs.sum(dim=-1, keepdim=True)
        
        # Use PyTorch's KL divergence: KL(teacher||student)
        # F.kl_div expects log probabilities as first argument
        log_student = torch.log(student_probs)
        kl_div = F.kl_div(log_student, teacher_probs, reduction='none')
        
        # Sum over sequence length, average over batch and heads
        kl_div = kl_div.sum(dim=-1)  # Sum over attention distribution
        return kl_div.mean()  # Average over batch, heads, and positions
    
    def attention_transfer_loss(
        self, 
        student_attention: torch.Tensor, 
        teacher_attention: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute self-attention distribution transfer loss.
        
        Following Equation (6) in the paper:
        L_AT = (1 / (A_h * |x|)) * sum(sum(D_KL(A^T_{L,a,t} || A^S_{M,a,t})))
        
        Args:
            student_attention: Student attention distributions [batch_size, num_heads, seq_len, seq_len]
            teacher_attention: Teacher attention distributions [batch_size, num_heads, seq_len, seq_len]
        
        Returns:
            Attention transfer loss
        """
        # Attention distributions are already softmaxed in the model
        # No need to apply softmax again - this was the critical error
        
        # Compute KL divergence directly on the attention distributions
        # The distributions are already normalized probability distributions
        kl_loss = self.kl_divergence_loss(student_attention, teacher_attention)
        
        return kl_loss
    
    def value_relation_transfer_loss(
        self,
        student_value_relation: torch.Tensor,
        teacher_value_relation: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute self-attention value-relation transfer loss.
        
        Following Equations (7-9) in the paper:
        VR^T_{L,a} = softmax(V^T_{L,a} * (V^T_{L,a})^T / sqrt(d_k))
        L_VR = (1 / (A_h * |x|)) * sum(sum(D_KL(VR^T_{L,a,t} || VR^S_{M,a,t})))
        
        Args:
            student_value_relation: Student value relations [batch_size, num_heads, seq_len, seq_len]
            teacher_value_relation: Teacher value relations [batch_size, num_heads, seq_len, seq_len]
        
        Returns:
            Value relation transfer loss
        """
        # Value relations are already softmax-normalized in the model
        # Compute KL divergence directly as with attention transfer
        kl_loss = self.kl_divergence_loss(student_value_relation, teacher_value_relation)
        
        return kl_loss
    
    def forward(
        self,
        student_attention: torch.Tensor,
        teacher_attention: torch.Tensor,
        student_value_relation: torch.Tensor,
        teacher_value_relation: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute total MiniLM distillation loss.
        
        Following Equation (10) in the paper:
        L = L_AT + L_VR
        
        Args:
            student_attention: Student attention distributions
            teacher_attention: Teacher attention distributions  
            student_value_relation: Student value relations
            teacher_value_relation: Teacher value relations
        
        Returns:
            Tuple of (total_loss, attention_loss, value_relation_loss)
        """
        attention_loss = self.attention_transfer_loss(student_attention, teacher_attention)
        value_relation_loss = self.value_relation_transfer_loss(student_value_relation, teacher_value_relation)
        
        total_loss = attention_loss + value_relation_loss
        
        return total_loss, attention_loss, value_relation_loss


class MiniLMDistiller:
    """
    MiniLM distillation trainer implementing the paper's methodology.
    
    Key features:
    1. Uses only the last layer of the teacher (not layer-to-layer)
    2. Implements deep self-attention distillation
    3. Supports teacher assistant for bridging large size gaps
    """
    
    def __init__(
        self,
        teacher_model: BertModel,
        student_model: nn.Module,
        teacher_assistant: Optional[nn.Module] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.teacher_model = teacher_model.to(device)
        self.student_model = student_model.to(device)
        self.teacher_assistant = teacher_assistant.to(device) if teacher_assistant else None
        self.device = device
        
        # Set teacher to eval mode
        self.teacher_model.eval()
        if self.teacher_assistant:
            self.teacher_assistant.eval()
        
        self.distillation_loss = MiniLMDistillationLoss()
    
    def get_teacher_representations(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract attention distributions and value relations from teacher's last layer.
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            token_type_ids: Token type ids
        
        Returns:
            Tuple of (attention_distributions, value_relations)
        """
        with torch.no_grad():
            # Get teacher outputs with attention weights
            outputs = self.teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                output_attentions=True,
                output_hidden_states=True
            )
            
            # Get last layer attention (this is what MiniLM uses)
            last_layer_attention = outputs.attentions[-1]  # [batch_size, num_heads, seq_len, seq_len]
            
            # Get last layer hidden states to compute value relations
            last_hidden_states = outputs.hidden_states[-1]  # [batch_size, seq_len, hidden_size]
            
            # We need to extract values from the teacher's last attention layer
            # This requires accessing the teacher's internal structure
            # For BERT, we need to compute the value relations manually
            teacher_layer = self.teacher_model.encoder.layer[-1].attention.self
            
            batch_size, seq_len, hidden_size = last_hidden_states.shape
            num_heads = teacher_layer.num_attention_heads
            head_size = teacher_layer.attention_head_size
            
            # Compute values
            values = teacher_layer.value(last_hidden_states)  # [batch_size, seq_len, hidden_size]
            values = values.view(batch_size, seq_len, num_heads, head_size)
            values = values.permute(0, 2, 1, 3)  # [batch_size, num_heads, seq_len, head_size]
            
            # Compute value relations (V * V^T / sqrt(d_k))
            value_relations = torch.matmul(values, values.transpose(-1, -2))
            value_relations = value_relations / (head_size ** 0.5)
            value_relations = F.softmax(value_relations, dim=-1)
            
            return last_layer_attention, value_relations
    
    def distill_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        alpha: float = 1.0,
        beta: float = 1.0
    ) -> Tuple[torch.Tensor, dict]:
        """
        Perform one distillation step with combined MLM + distillation loss.
        
        Following Equation (10) from paper: L = L_MLM + α*L_AT + β*L_VR
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask  
            token_type_ids: Token type ids
            labels: MLM labels for computing MLM loss
            alpha: Weight for attention transfer loss
            beta: Weight for value relation transfer loss
        
        Returns:
            Tuple of (total_loss, loss_dict)
        """
        # Get teacher representations (use teacher assistant if available)
        if self.teacher_assistant:
            with torch.no_grad():
                if hasattr(self.teacher_assistant, 'minilm'):
                    # Teacher assistant is also a MiniLMForMaskedLM
                    ta_outputs = self.teacher_assistant(input_ids, attention_mask, token_type_ids)
                    teacher_attention = ta_outputs['attention_probs']
                    teacher_value_relation = ta_outputs['value_relation']
                else:
                    # Teacher assistant is a regular MiniLMTransformer
                    _, _, teacher_attention, teacher_value_relation, _ = self.teacher_assistant(
                        input_ids, attention_mask, token_type_ids
                    )
        else:
            teacher_attention, teacher_value_relation = self.get_teacher_representations(
                input_ids, attention_mask, token_type_ids
            )
        
        # Get student representations (now includes MLM)
        student_outputs = self.student_model(
            input_ids, attention_mask, token_type_ids, labels
        )
        
        # Extract components
        mlm_loss = student_outputs['mlm_loss']
        student_attention = student_outputs['attention_probs']
        student_value_relation = student_outputs['value_relation']
        
        # Compute distillation losses
        distill_total_loss, attention_loss, value_relation_loss = self.distillation_loss(
            student_attention, teacher_attention,
            student_value_relation, teacher_value_relation
        )
        
        # Combined loss following Equation (10): L = L_MLM + α*L_AT + β*L_VR
        if mlm_loss is not None:
            total_loss = mlm_loss + alpha * attention_loss + beta * value_relation_loss
        else:
            # If no MLM labels provided, just use distillation loss
            total_loss = alpha * attention_loss + beta * value_relation_loss
        
        loss_dict = {
            'total_loss': total_loss.item(),
            'mlm_loss': mlm_loss.item() if mlm_loss is not None else 0.0,
            'attention_loss': attention_loss.item(),
            'value_relation_loss': value_relation_loss.item(),
            'distillation_loss': distill_total_loss.item()
        }
        
        return total_loss, loss_dict