"""
Movie Recommendation System - Main Entry Point
Cognevance Technologies | AI & ML Project - Level 1
Architecture & Workflow reviewed with Mr. Panda

This script runs the complete pipeline:
  1. Download dataset
  2. Preprocess data
  3. Run all 3 recommender engines
  4. Generate visualizations
  5. Print summary report
"""

import os
import sys

def main():
    print("=" * 60)
    print("🎬 MOVIE RECOMMENDATION SYSTEM")
    print("   Cognevance Technologies | AI & ML Level 1")
    print("=" * 60)

    # Step 1: Download dataset
    print("\n📥 STEP 1: Downloading Dataset...")
    print("-" * 40)
    from download_dataset import download_dataset
    download_dataset()

    # Step 2 & 3: Run recommender (includes preprocessing)
    print("\n\n🤖 STEP 2-3: Running Recommendation Engine...")
    print("-" * 40)
    from recommender import main as run_recommender
    run_recommender()

    # Step 4: Generate visualizations
    print("\n\n📊 STEP 4: Generating Visualizations...")
    print("-" * 40)
    from visualize import generate_all_visualizations
    generate_all_visualizations()

    # Step 5: Summary
    output_dir = os.path.join(os.path.dirname(__file__), "output")
    files = os.listdir(output_dir)
    print("\n\n" + "=" * 60)
    print("✅ PROJECT COMPLETE!")
    print("=" * 60)
    print(f"\n📁 Output files ({len(files)}):")
    for f in sorted(files):
        size = os.path.getsize(os.path.join(output_dir, f))
        print(f"   📄 {f} ({size/1024:.1f} KB)")

    print(f"\n🎯 Recommendations generated for multiple users")
    print(f"📊 {len([f for f in files if f.endswith('.png')])} visualizations created")
    print(f"📄 {len([f for f in files if f.endswith('.csv')])} CSV data files exported")
    print(f"\n🚀 All outputs saved in: {output_dir}")


if __name__ == "__main__":
    main()
