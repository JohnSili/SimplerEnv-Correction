#!/usr/bin/env python
"""
Скрипт для анализа и сравнения результатов тестирования разных фидбеков.

Usage:
    python analyze_feedback_results.py --results-dir ./results_feedback_test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def load_results(results_dir: str) -> List[Dict[str, Any]]:
    """Загружает результаты из JSON файла."""
    results_file = os.path.join(results_dir, "final_results.json")
    if not os.path.exists(results_file):
        results_file = os.path.join(results_dir, "results.json")
    
    if not os.path.exists(results_file):
        raise FileNotFoundError(f"Results file not found in {results_dir}")
    
    with open(results_file, 'r') as f:
        return json.load(f)


def analyze_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Анализирует результаты и вычисляет статистику."""
    analysis = {
        "baseline": None,
        "best_feedback": None,
        "worst_feedback": None,
        "improvements": {},
        "statistics": {},
    }
    
    # Находим baseline (no_feedback)
    baseline_result = None
    for result in results:
        if result["feedback_name"] == "no_feedback":
            baseline_result = result
            analysis["baseline"] = result
            break
    
    # Сортируем по success rate
    valid_results = [r for r in results if r.get("success_rate") is not None]
    if not valid_results:
        return analysis
    
    sorted_results = sorted(valid_results, key=lambda x: x.get("success_rate", 0), reverse=True)
    
    analysis["best_feedback"] = sorted_results[0]
    analysis["worst_feedback"] = sorted_results[-1]
    
    # Вычисляем улучшения относительно baseline
    if baseline_result and baseline_result.get("success_rate") is not None:
        baseline_rate = baseline_result["success_rate"]
        for result in valid_results:
            if result["feedback_name"] != "no_feedback":
                rate = result.get("success_rate", 0)
                improvement = rate - baseline_rate
                analysis["improvements"][result["feedback_name"]] = {
                    "absolute": improvement,
                    "relative": (improvement / baseline_rate * 100) if baseline_rate > 0 else 0,
                    "success_rate": rate,
                }
    
    # Общая статистика
    success_rates = [r.get("success_rate", 0) for r in valid_results if r.get("success_rate") is not None]
    if success_rates:
        analysis["statistics"] = {
            "mean": np.mean(success_rates),
            "std": np.std(success_rates),
            "min": np.min(success_rates),
            "max": np.max(success_rates),
            "median": np.median(success_rates),
        }
    
    return analysis


def create_comparison_plot(results: List[Dict[str, Any]], output_path: str):
    """Создает график сравнения результатов."""
    # Подготавливаем данные
    data = []
    for result in results:
        if result.get("success_rate") is not None:
            data.append({
                "Feedback": result["feedback_name"],
                "Success Rate": result["success_rate"],
                "Episodes": result.get("num_episodes", 0),
            })
    
    if not data:
        print("No data to plot")
        return
    
    df = pd.DataFrame(data)
    df = df.sort_values("Success Rate", ascending=True)
    
    # Создаем график
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['red' if 'no_feedback' in name else 'green' if rate > df[df['Feedback'] == 'no_feedback']['Success Rate'].values[0] if 'no_feedback' in df['Feedback'].values else 0 else 'blue' 
              for name, rate in zip(df['Feedback'], df['Success Rate'])]
    
    bars = ax.barh(df['Feedback'], df['Success Rate'], color=colors, alpha=0.7)
    
    # Добавляем значения на столбцы
    for i, (bar, rate, episodes) in enumerate(zip(bars, df['Success Rate'], df['Episodes'])):
        ax.text(rate + 0.01, i, f'{rate:.3f} (n={episodes})', 
                va='center', fontsize=9)
    
    # Выделяем baseline
    if 'no_feedback' in df['Feedback'].values:
        baseline_idx = df[df['Feedback'] == 'no_feedback'].index[0]
        bars[baseline_idx].set_edgecolor('black')
        bars[baseline_idx].set_linewidth(2)
    
    ax.set_xlabel('Success Rate', fontsize=12)
    ax.set_ylabel('Feedback Variant', fontsize=12)
    ax.set_title('Feedback Variants Comparison', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 1.1)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved to: {output_path}")
    plt.close()


def create_improvement_plot(analysis: Dict[str, Any], output_path: str):
    """Создает график улучшений относительно baseline."""
    improvements = analysis.get("improvements", {})
    if not improvements:
        print("No improvements to plot")
        return
    
    # Сортируем по абсолютному улучшению
    sorted_improvements = sorted(
        improvements.items(),
        key=lambda x: x[1]["absolute"],
        reverse=True
    )
    
    names = [name for name, _ in sorted_improvements]
    absolute_improvements = [imp["absolute"] for _, imp in sorted_improvements]
    relative_improvements = [imp["relative"] for _, imp in sorted_improvements]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Абсолютное улучшение
    colors = ['green' if imp > 0 else 'red' for imp in absolute_improvements]
    bars1 = ax1.barh(names, absolute_improvements, color=colors, alpha=0.7)
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax1.set_xlabel('Absolute Improvement', fontsize=12)
    ax1.set_title('Absolute Improvement vs Baseline', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    for i, (bar, imp) in enumerate(zip(bars1, absolute_improvements)):
        ax1.text(imp + 0.01 if imp > 0 else imp - 0.01, i, f'{imp:+.3f}', 
                va='center', ha='left' if imp > 0 else 'right', fontsize=9)
    
    # Относительное улучшение
    colors2 = ['green' if imp > 0 else 'red' for imp in relative_improvements]
    bars2 = ax2.barh(names, relative_improvements, color=colors2, alpha=0.7)
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=1)
    ax2.set_xlabel('Relative Improvement (%)', fontsize=12)
    ax2.set_title('Relative Improvement vs Baseline (%)', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    for i, (bar, imp) in enumerate(zip(bars2, relative_improvements)):
        ax2.text(imp + 1 if imp > 0 else imp - 1, i, f'{imp:+.1f}%', 
                va='center', ha='left' if imp > 0 else 'right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Improvement plot saved to: {output_path}")
    plt.close()


def print_summary(analysis: Dict[str, Any], results: List[Dict[str, Any]]):
    """Выводит текстовую сводку результатов."""
    print("\n" + "="*80)
    print("FEEDBACK TESTING RESULTS ANALYSIS")
    print("="*80)
    
    # Baseline
    if analysis["baseline"]:
        baseline = analysis["baseline"]
        print(f"\n📊 BASELINE (no feedback):")
        print(f"   Success Rate: {baseline.get('success_rate', 'N/A'):.3f}")
        print(f"   Episodes: {baseline.get('num_episodes', 0)}")
    
    # Best feedback
    if analysis["best_feedback"]:
        best = analysis["best_feedback"]
        print(f"\n🏆 BEST FEEDBACK: {best['feedback_name']}")
        print(f"   Success Rate: {best.get('success_rate', 'N/A'):.3f}")
        print(f"   Feedback Text: {best.get('feedback_text', 'N/A')}")
        print(f"   Episodes: {best.get('num_episodes', 0)}")
        
        if analysis["baseline"] and analysis["baseline"].get("success_rate") is not None:
            improvement = best.get("success_rate", 0) - analysis["baseline"]["success_rate"]
            print(f"   Improvement: {improvement:+.3f} ({improvement/analysis['baseline']['success_rate']*100:+.1f}%)")
    
    # Worst feedback
    if analysis["worst_feedback"]:
        worst = analysis["worst_feedback"]
        print(f"\n⚠️  WORST FEEDBACK: {worst['feedback_name']}")
        print(f"   Success Rate: {worst.get('success_rate', 'N/A'):.3f}")
        print(f"   Feedback Text: {worst.get('feedback_text', 'N/A')}")
    
    # Top improvements
    if analysis["improvements"]:
        print(f"\n📈 TOP IMPROVEMENTS vs BASELINE:")
        sorted_improvements = sorted(
            analysis["improvements"].items(),
            key=lambda x: x[1]["absolute"],
            reverse=True
        )
        for i, (name, imp) in enumerate(sorted_improvements[:5], 1):
            print(f"   {i}. {name}: {imp['absolute']:+.3f} ({imp['relative']:+.1f}%)")
    
    # Statistics
    if analysis["statistics"]:
        stats = analysis["statistics"]
        print(f"\n📊 OVERALL STATISTICS:")
        print(f"   Mean Success Rate: {stats['mean']:.3f}")
        print(f"   Std Deviation: {stats['std']:.3f}")
        print(f"   Min: {stats['min']:.3f}")
        print(f"   Max: {stats['max']:.3f}")
        print(f"   Median: {stats['median']:.3f}")
    
    print("\n" + "="*80)


def main():
    parser = argparse.ArgumentParser(description="Analyze feedback testing results")
    parser.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing test results",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for plots (default: same as results-dir)",
    )
    
    args = parser.parse_args()
    
    # Загружаем результаты
    results = load_results(args.results_dir)
    
    # Анализируем
    analysis = analyze_results(results)
    
    # Выводим сводку
    print_summary(analysis, results)
    
    # Создаем графики
    output_dir = args.output_dir or args.results_dir
    os.makedirs(output_dir, exist_ok=True)
    
    comparison_plot = os.path.join(output_dir, "feedback_comparison.png")
    create_comparison_plot(results, comparison_plot)
    
    improvement_plot = os.path.join(output_dir, "feedback_improvements.png")
    create_improvement_plot(analysis, improvement_plot)
    
    # Сохраняем анализ
    analysis_file = os.path.join(output_dir, "analysis.json")
    with open(analysis_file, 'w') as f:
        json.dump(analysis, f, indent=2)
    print(f"\nAnalysis saved to: {analysis_file}")


if __name__ == "__main__":
    main()

