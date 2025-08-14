#!/usr/bin/env python3
"""
CacheBlend Performance Visualization Script
Creates charts comparing TTFT and F1 scores between cached and full prefill methods
"""

import matplotlib.pyplot as plt
import numpy as np
import os

# Performance data from blend_musique.py results
data = {
    'TTFT (seconds)': {
        'With Cache': 0.22942073663075765,
        'Full Prefill': 0.9826242113113404
    },
    'F1 Score': {
        'With Cache': 0.28004121394688863,
        'Full Prefill': 0.28212401852312485
    }
}

def create_ttft_comparison():
    """Create TTFT performance comparison chart"""
    methods = list(data['TTFT (seconds)'].keys())
    values = list(data['TTFT (seconds)'].values())
    
    # Calculate speedup
    speedup = values[1] / values[0]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, values, color=['#2E8B57', '#DC143C'], alpha=0.8)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}s', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.title('CacheBlend TTFT Performance Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('Time to First Token (seconds)', fontsize=12)
    plt.xlabel('Method', fontsize=12)
    
    # Add speedup annotation
    plt.text(0.5, max(values) * 0.8, f'Speedup: {speedup:.1f}x', 
             ha='center', fontsize=14, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Save the chart
    output_path = '/home/jambo/Lab/CacheBlend/CacheBlend/picture/ttft_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"TTFT comparison chart saved to: {output_path}")
    plt.close()

def create_f1_comparison():
    """Create F1 score comparison chart"""
    methods = list(data['F1 Score'].keys())
    values = list(data['F1 Score'].values())
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, values, color=['#4169E1', '#FF6347'], alpha=0.8)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                f'{value:.4f}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.title('CacheBlend F1 Score Comparison', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('F1 Score', fontsize=12)
    plt.xlabel('Method', fontsize=12)
    
    # Set y-axis to show the small difference more clearly
    plt.ylim(min(values) * 0.995, max(values) * 1.005)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    
    # Save the chart
    output_path = '/home/jambo/Lab/CacheBlend/CacheBlend/picture/f1_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"F1 comparison chart saved to: {output_path}")
    plt.close()

def create_combined_dashboard():
    """Create a combined dashboard with both metrics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # TTFT subplot
    methods = list(data['TTFT (seconds)'].keys())
    ttft_values = list(data['TTFT (seconds)'].values())
    speedup = ttft_values[1] / ttft_values[0]
    
    bars1 = ax1.bar(methods, ttft_values, color=['#2E8B57', '#DC143C'], alpha=0.8)
    for bar, value in zip(bars1, ttft_values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.set_title('TTFT Performance', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Time to First Token (seconds)', fontsize=10)
    ax1.grid(axis='y', alpha=0.3)
    ax1.text(0.5, max(ttft_values) * 0.8, f'{speedup:.1f}x faster', 
             ha='center', fontsize=12, fontweight='bold',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    # F1 subplot
    f1_values = list(data['F1 Score'].values())
    bars2 = ax2.bar(methods, f1_values, color=['#4169E1', '#FF6347'], alpha=0.8)
    for bar, value in zip(bars2, f1_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.0005,
                f'{value:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.set_title('F1 Score Accuracy', fontsize=14, fontweight='bold')
    ax2.set_ylabel('F1 Score', fontsize=10)
    ax2.set_ylim(min(f1_values) * 0.998, max(f1_values) * 1.002)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.suptitle('CacheBlend Performance Dashboard', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save the dashboard
    output_path = '/home/jambo/Lab/CacheBlend/CacheBlend/picture/performance_dashboard.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Performance dashboard saved to: {output_path}")
    plt.close()

def create_efficiency_chart():
    """Create an efficiency visualization showing speed vs accuracy tradeoff"""
    plt.figure(figsize=(10, 8))
    
    methods = ['With Cache', 'Full Prefill']
    ttft_values = [data['TTFT (seconds)'][m] for m in methods]
    f1_values = [data['F1 Score'][m] for m in methods]
    colors = ['#2E8B57', '#DC143C']
    sizes = [100, 80]  # Different sizes for visual distinction
    
    scatter = plt.scatter(ttft_values, f1_values, c=colors, s=sizes, alpha=0.8, edgecolors='black')
    
    # Add labels for each point
    for i, method in enumerate(methods):
        plt.annotate(method, (ttft_values[i], f1_values[i]), 
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=12, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.7))
    
    plt.xlabel('Time to First Token (seconds)', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title('CacheBlend Efficiency: Speed vs Accuracy Trade-off', fontsize=14, fontweight='bold', pad=20)
    plt.grid(True, alpha=0.3)
    
    # Add efficiency annotation
    plt.text(0.02, 0.98, 'Lower TTFT = Better\nHigher F1 = Better', 
             transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
    
    plt.tight_layout()
    
    # Save the efficiency chart
    output_path = '/home/jambo/Lab/CacheBlend/CacheBlend/picture/efficiency_chart.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Efficiency chart saved to: {output_path}")
    plt.close()

def print_performance_summary():
    """Print a summary of the performance results"""
    print("\n" + "="*60)
    print("CACHEBLEND PERFORMANCE SUMMARY")
    print("="*60)
    
    ttft_cache = data['TTFT (seconds)']['With Cache']
    ttft_full = data['TTFT (seconds)']['Full Prefill']
    f1_cache = data['F1 Score']['With Cache']
    f1_full = data['F1 Score']['Full Prefill']
    
    speedup = ttft_full / ttft_cache
    f1_diff = abs(f1_cache - f1_full)
    f1_retention = (min(f1_cache, f1_full) / max(f1_cache, f1_full)) * 100
    
    print(f"TTFT Performance:")
    print(f"  • With Cache:    {ttft_cache:.3f} seconds")
    print(f"  • Full Prefill:  {ttft_full:.3f} seconds")
    print(f"  • Speedup:       {speedup:.1f}x faster")
    print(f"\nF1 Score Accuracy:")
    print(f"  • With Cache:    {f1_cache:.4f}")
    print(f"  • Full Prefill:  {f1_full:.4f}")
    print(f"  • Difference:    {f1_diff:.4f}")
    print(f"  • Retention:     {f1_retention:.1f}%")
    print(f"\nConclusion:")
    print(f"  CacheBlend achieves {speedup:.1f}x speedup while maintaining")
    print(f"  {f1_retention:.1f}% accuracy retention!")
    print("="*60)

if __name__ == "__main__":
    print("Creating CacheBlend performance visualizations...")
    
    # Create all charts
    create_ttft_comparison()
    create_f1_comparison() 
    create_combined_dashboard()
    create_efficiency_chart()
    
    # Print summary
    print_performance_summary()
    
    print(f"\nAll charts have been saved to: /home/jambo/Lab/CacheBlend/CacheBlend/picture/")