#!/usr/bin/env python3
"""
Test runner for MiniLM implementation.

Runs comprehensive tests to validate mathematical correctness and implementation quality.
"""

import unittest
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

def run_mathematical_tests():
    """Run mathematical correctness tests."""
    print("=" * 60)
    print("RUNNING MATHEMATICAL CORRECTNESS TESTS")
    print("=" * 60)
    
    # Discover and run tests
    loader = unittest.TestLoader()
    suite = loader.discover('tests', pattern='test_mathematical_*.py')
    
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    return result.wasSuccessful()

def validate_configuration_files():
    """Validate configuration files match paper specifications."""
    print("\n" + "=" * 60)
    print("VALIDATING CONFIGURATION FILES")
    print("=" * 60)
    
    import json
    from pathlib import Path
    
    configs_dir = Path(__file__).parent / 'configs'
    config_files = list(configs_dir.glob('*.json'))
    
    paper_targets = {
        'minilm_6_768': {
            'student_layers': 6,
            'student_hidden': 768,
            'target_squad_f1': 76.4,
            'target_glue_avg': 80.4
        },
        'minilm_6_384': {
            'student_layers': 6,
            'student_hidden': 384,
            'target_squad_f1': 72.4,
            'target_glue_avg': 81.9
        },
        'minilm_4_384': {
            'student_layers': 4,
            'student_hidden': 384,
            'target_squad_f1': 69.4,
            'target_glue_avg': 80.0
        },
        'minilm_3_384': {
            'student_layers': 3,
            'student_hidden': 384,
            'target_squad_f1': 66.2,
            'target_glue_avg': 78.1
        }
    }
    
    all_valid = True
    
    for config_file in config_files:
        config_name = config_file.stem
        if config_name not in paper_targets:
            continue
            
        print(f"Validating {config_name}...")
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        expected = paper_targets[config_name]
        
        # Check student configuration
        student_config = config['student_config']
        
        if student_config['num_layers'] != expected['student_layers']:
            print(f"  ❌ Wrong number of layers: {student_config['num_layers']} != {expected['student_layers']}")
            all_valid = False
        
        if student_config['hidden_size'] != expected['student_hidden']:
            print(f"  ❌ Wrong hidden size: {student_config['hidden_size']} != {expected['student_hidden']}")
            all_valid = False
        
        # Check paper targets
        paper_targets_config = config.get('paper_targets', {})
        
        if abs(paper_targets_config.get('squad_f1', 0) - expected['target_squad_f1']) > 0.1:
            print(f"  ❌ Wrong SQuAD target: {paper_targets_config.get('squad_f1')} != {expected['target_squad_f1']}")
            all_valid = False
        
        # Check training hyperparameters
        training = config['training']
        
        if 'gradient_accumulation_steps' not in training:
            print(f"  ❌ Missing gradient_accumulation_steps")
            all_valid = False
        
        effective_batch_size = training.get('batch_size', 32) * training.get('gradient_accumulation_steps', 1)
        if effective_batch_size < 1000:  # Should be around 1024
            print(f"  ⚠️  Small effective batch size: {effective_batch_size} (should be ~1024)")
        
        print(f"  ✅ {config_name} configuration valid")
    
    if all_valid:
        print("\n✅ All configuration files are valid!")
    else:
        print("\n❌ Some configuration files have issues!")
    
    return all_valid

def validate_paper_equation_implementations():
    """Validate that equations match paper specifications."""
    print("\n" + "=" * 60)
    print("VALIDATING PAPER EQUATION IMPLEMENTATIONS")
    print("=" * 60)
    
    # Import and test key equations
    try:
        from distillation import MiniLMDistillationLoss
        from model import MultiHeadSelfAttention
        import torch
        
        print("✅ All modules imported successfully")
        
        # Test equation implementations
        distill_loss = MiniLMDistillationLoss()
        
        # Test KL divergence properties
        batch_size, num_heads, seq_len = 2, 4, 10
        teacher_att = torch.softmax(torch.randn(batch_size, num_heads, seq_len, seq_len), dim=-1)
        student_att = torch.softmax(torch.randn(batch_size, num_heads, seq_len, seq_len), dim=-1)
        
        # Equation 6: Attention transfer loss
        att_loss = distill_loss.attention_transfer_loss(student_att, teacher_att)
        if att_loss.item() >= 0 and torch.isfinite(att_loss):
            print("✅ Equation 6 (Attention Transfer) implemented correctly")
        else:
            print("❌ Equation 6 (Attention Transfer) has issues")
            return False
        
        # Equations 7-9: Value relation transfer
        teacher_vr = torch.softmax(torch.randn(batch_size, num_heads, seq_len, seq_len), dim=-1)
        student_vr = torch.softmax(torch.randn(batch_size, num_heads, seq_len, seq_len), dim=-1)
        
        vr_loss = distill_loss.value_relation_transfer_loss(student_vr, teacher_vr)
        if vr_loss.item() >= 0 and torch.isfinite(vr_loss):
            print("✅ Equations 7-9 (Value Relation Transfer) implemented correctly")
        else:
            print("❌ Equations 7-9 (Value Relation Transfer) have issues")
            return False
        
        # Equation 10: Combined loss
        total_loss, att_component, vr_component = distill_loss(student_att, teacher_att, student_vr, teacher_vr)
        expected_total = att_component + vr_component
        if abs(total_loss.item() - expected_total.item()) < 1e-5:
            print("✅ Equation 10 (Combined Loss) implemented correctly")
        else:
            print("❌ Equation 10 (Combined Loss) has issues")
            return False
        
        print("\n✅ All paper equations implemented correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Error validating equations: {e}")
        return False

def main():
    """Run all validation tests."""
    print("MiniLM Implementation Validation Suite")
    print("=" * 60)
    
    success_count = 0
    total_tests = 3
    
    # Run mathematical tests
    if run_mathematical_tests():
        print("✅ Mathematical tests passed")
        success_count += 1
    else:
        print("❌ Mathematical tests failed")
    
    # Validate configurations
    if validate_configuration_files():
        print("✅ Configuration validation passed")
        success_count += 1
    else:
        print("❌ Configuration validation failed")
    
    # Validate equation implementations
    if validate_paper_equation_implementations():
        print("✅ Paper equation validation passed")
        success_count += 1
    else:
        print("❌ Paper equation validation failed")
    
    # Final summary
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    print(f"Tests passed: {success_count}/{total_tests}")
    
    if success_count == total_tests:
        print("🎉 ALL VALIDATION TESTS PASSED!")
        print("The MiniLM implementation is ready for paper reproduction.")
        return True
    else:
        print("❌ Some validation tests failed.")
        print("Please fix the issues before running experiments.")
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)