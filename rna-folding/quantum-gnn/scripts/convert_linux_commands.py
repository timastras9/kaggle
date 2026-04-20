#!/usr/bin/env python3
"""
Convert Linux/macOS commands CSV to JSON training format.
Creates Q&A pairs about command usage.

Usage:
    python scripts/convert_linux_commands.py data/linux_commands.csv data/linux_cmd_dialogs.json
"""

import json
import csv
import sys
import argparse
import random

def convert_commands_to_dialogs(input_file, output_file):
    """Convert command reference to Q&A dialog format."""
    conversations = []

    # Question templates
    question_templates = [
        "What does the {} command do?",
        "How do I use the {} command?",
        "Explain the {} command",
        "What is {}?",
        "Tell me about the {} command",
    ]

    # Answer templates
    answer_templates = [
        "The {} command is used to {}",
        "{} - {}",
        "Use {} to {}",
        "The {} command: {}",
    ]

    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get('name', '').strip()
            description = row.get('description', '').strip()

            if name and description:
                # Create multiple Q&A variations for each command
                for q_template in random.sample(question_templates, min(3, len(question_templates))):
                    question = q_template.format(name)
                    answer_template = random.choice(answer_templates)
                    answer = answer_template.format(name, description)

                    conversations.append({
                        "user": question,
                        "assistant": answer
                    })

    # Shuffle to mix up templates
    random.shuffle(conversations)

    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(conversations, f, indent=2, ensure_ascii=False)

    return len(conversations)

def main():
    parser = argparse.ArgumentParser(description='Convert Linux commands CSV to JSON training format')
    parser.add_argument('input', help='Input CSV file')
    parser.add_argument('output', help='Output JSON file')

    args = parser.parse_args()

    print(f"Converting {args.input} to {args.output}...")
    count = convert_commands_to_dialogs(args.input, args.output)
    print(f"Successfully converted {count} conversation pairs!")
    print(f"Output saved to: {args.output}")

if __name__ == "__main__":
    main()
