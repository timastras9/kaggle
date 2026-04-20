#!/usr/bin/env python3
"""
Convert Ubuntu Dialogue Corpus to our JSON training format.
Extracts Q&A pairs from IRC-style chat logs.

Usage:
    python scripts/convert_ubuntu_dialogs.py data/Ubuntu-dialogue-corpus/dialogueText.csv data/ubuntu_dialogs.json --max 10000
"""

import json
import csv
import sys
import argparse
from collections import defaultdict

def convert_ubuntu_dialogs(input_file, output_file, max_pairs=None):
    """Convert Ubuntu IRC dialogues to JSON training format."""
    conversations = []

    # Group messages by dialogue ID
    dialogues = defaultdict(list)

    print(f"Reading {input_file}...")
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.DictReader(f)
        for row in reader:
            dialogue_id = row.get('dialogueID', '')
            from_user = row.get('from', '')
            to_user = row.get('to', '')
            text = row.get('text', '').strip()

            if text and len(text) > 5:  # Skip very short messages
                dialogues[dialogue_id].append({
                    'from': from_user,
                    'to': to_user,
                    'text': text
                })

    print(f"Found {len(dialogues)} dialogues, extracting Q&A pairs...")

    # Extract Q&A pairs from dialogues
    for dialogue_id, messages in dialogues.items():
        if len(messages) < 2:
            continue

        # Look for question-response pairs
        for i in range(len(messages) - 1):
            msg = messages[i]
            next_msg = messages[i + 1]

            # If message is directed to someone and next message is from that person
            if msg['to'] and next_msg['from'] == msg['to']:
                question = msg['text']
                answer = next_msg['text']

                # Quality filters
                if (len(question) > 10 and len(answer) > 10 and
                    len(question) < 500 and len(answer) < 500 and
                    '?' in question or question.lower().startswith(('how', 'what', 'why', 'can', 'is', 'does', 'do', 'where', 'which'))):

                    conversations.append({
                        "user": question,
                        "assistant": answer
                    })

                    if max_pairs and len(conversations) >= max_pairs:
                        break

        if max_pairs and len(conversations) >= max_pairs:
            break

    print(f"Extracted {len(conversations)} Q&A pairs")

    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(conversations, f, indent=2, ensure_ascii=False)

    return len(conversations)

def main():
    parser = argparse.ArgumentParser(description='Convert Ubuntu Dialogue Corpus to JSON training format')
    parser.add_argument('input', help='Input CSV file')
    parser.add_argument('output', help='Output JSON file')
    parser.add_argument('--max', type=int, default=None, help='Maximum number of pairs to extract')

    args = parser.parse_args()

    count = convert_ubuntu_dialogs(args.input, args.output, args.max)
    print(f"Successfully converted {count} conversation pairs!")
    print(f"Output saved to: {args.output}")

if __name__ == "__main__":
    main()
