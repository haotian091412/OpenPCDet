import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.models import build_network, load_data_to_gpu
from pcdet.datasets import build_dataloader


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for demo')
    parser.add_argument('--ckpt', type=str, default=None, help='specify the pretrained model')
    parser.add_argument('--data_path', type=str, default=None, help='specify the point cloud data file or directory')
    parser.add_argument('--num_samples', type=int, default=50, help='number of samples to test')
    parser.add_argument('--warmup_iterations', type=int, default=10, help='number of warmup iterations')
    parser.add_argument('--test_iterations', type=int, default=100, help='number of test iterations')
    
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg


class InferenceTester:
    def __init__(self, model_cfg, checkpoint_path, dataset, class_names):
        self.model = build_network(model_cfg=model_cfg, num_class=len(class_names), dataset=dataset)
        self.model.load_params_from_file(filename=checkpoint_path, to_cpu=False, logger=None)
        self.model.cuda()
        self.model.eval()
    
    @torch.no_grad()
    def inference(self, batch_dict):
        load_data_to_gpu(batch_dict)
        torch.cuda.synchronize()
        
        start_time = time.time()
        
        pred_dicts, _ = self.model(batch_dict)
        
        torch.cuda.synchronize()
        end_time = time.time()
        
        latency = (end_time - start_time) * 1000
        return pred_dicts, latency
    
    @torch.no_grad()
    def measure_performance(self, dataloader, num_samples=50, warmup_iterations=10, test_iterations=100):
        print("=" * 60)
        print("Starting Performance Measurement")
        print("=" * 60)
        
        latencies = []
        sample_count = 0
        
        print(f"\nWarming up for {warmup_iterations} iterations...")
        for batch_idx, batch_dict in enumerate(dataloader):
            if sample_count >= warmup_iterations:
                break
            
            try:
                _, _ = self.inference(batch_dict)
                sample_count += 1
            except Exception as e:
                print(f"Warning: Error during warmup: {e}")
                continue
        
        print(f"\nRunning {test_iterations} test iterations...")
        sample_count = 0
        for batch_idx, batch_dict in enumerate(dataloader):
            if sample_count >= test_iterations:
                break
            
            try:
                _, latency = self.inference(batch_dict)
                latencies.append(latency)
                sample_count += 1
                
                if sample_count % 10 == 0:
                    print(f"  Progress: {sample_count}/{test_iterations}")
            except Exception as e:
                print(f"Warning: Error during test: {e}")
                continue
        
        latencies = np.array(latencies)
        
        stats = {
            'mean_latency': np.mean(latencies),
            'std_latency': np.std(latencies),
            'min_latency': np.min(latencies),
            'max_latency': np.max(latencies),
            'median_latency': np.median(latencies),
            'p90_latency': np.percentile(latencies, 90),
            'p95_latency': np.percentile(latencies, 95),
            'p99_latency': np.percentile(latencies, 99),
            'mean_fps': 1000.0 / np.mean(latencies),
            'num_samples': len(latencies)
        }
        
        return stats, latencies


def main():
    args, cfg = parse_config()
    
    print("=" * 60)
    print("Python Inference Performance Test")
    print("=" * 60)
    print(f"Config file: {args.cfg_file}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Number of samples: {args.num_samples}")
    print(f"Warmup iterations: {args.warmup_iterations}")
    print(f"Test iterations: {args.test_iterations}")
    
    print("\nBuilding dataset and dataloader...")
    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=4,
        logger=None,
        training=False
    )
    
    print(f"\nBuilding model from checkpoint: {args.ckpt}")
    tester = InferenceTester(
        model_cfg=cfg.MODEL,
        checkpoint_path=args.ckpt,
        dataset=test_set,
        class_names=cfg.CLASS_NAMES
    )
    
    stats, latencies = tester.measure_performance(
        test_loader,
        num_samples=args.num_samples,
        warmup_iterations=args.warmup_iterations,
        test_iterations=args.test_iterations
    )
    
    print("\n" + "=" * 60)
    print("Performance Results")
    print("=" * 60)
    print(f"\nLatency Statistics (ms):")
    print(f"  Mean:     {stats['mean_latency']:.2f} ms")
    print(f"  Std:      {stats['std_latency']:.2f} ms")
    print(f"  Min:      {stats['min_latency']:.2f} ms")
    print(f"  Max:      {stats['max_latency']:.2f} ms")
    print(f"  Median:   {stats['median_latency']:.2f} ms")
    print(f"  P90:      {stats['p90_latency']:.2f} ms")
    print(f"  P95:      {stats['p95_latency']:.2f} ms")
    print(f"  P99:      {stats['p99_latency']:.2f} ms")
    print(f"\nFPS Statistics:")
    print(f"  Mean FPS: {stats['mean_fps']:.2f}")
    print(f"\nNumber of samples: {stats['num_samples']}")
    
    output_file = Path(args.cfg_file).stem + '_python_performance.txt'
    with open(output_file, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("Python Inference Performance Results\n")
        f.write("=" * 60 + "\n")
        f.write(f"\nConfig file: {args.cfg_file}\n")
        f.write(f"Checkpoint: {args.ckpt}\n")
        f.write(f"\nLatency Statistics (ms):\n")
        f.write(f"  Mean:     {stats['mean_latency']:.2f} ms\n")
        f.write(f"  Std:      {stats['std_latency']:.2f} ms\n")
        f.write(f"  Min:      {stats['min_latency']:.2f} ms\n")
        f.write(f"  Max:      {stats['max_latency']:.2f} ms\n")
        f.write(f"  Median:   {stats['median_latency']:.2f} ms\n")
        f.write(f"  P90:      {stats['p90_latency']:.2f} ms\n")
        f.write(f"  P95:      {stats['p95_latency']:.2f} ms\n")
        f.write(f"  P99:      {stats['p99_latency']:.2f} ms\n")
        f.write(f"\nFPS Statistics:\n")
        f.write(f"  Mean FPS: {stats['mean_fps']:.2f}\n")
        f.write(f"\nNumber of samples: {stats['num_samples']}\n")
        
        f.write("\nRaw Latencies (ms):\n")
        for i, lat in enumerate(latencies):
            f.write(f"  {i}: {lat:.2f}\n")
    
    print(f"\nResults saved to: {output_file}")
    
    return stats


if __name__ == '__main__':
    main()
