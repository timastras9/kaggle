#!/usr/bin/env python3
"""
Convert Kaggle chatbot datasets to our JSON training format.
Supports multiple input formats: CSV, TSV, or plain text with separators.

Usage:
    python scripts/convert_kaggle_dialogs.py input.csv output.json
    python scripts/convert_kaggle_dialogs.py dialogs.txt output.json --separator "\t"
"""

import json
import csv
import sys
import argparse

def convert_csv_to_json(input_file, output_file, separator=','):
    """Convert CSV/TSV dialog file to JSON training format."""
    conversations = []

    # Try to detect file format
    with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline().strip()
        f.seek(0)

        # Check if it's CSV with headers
        has_header = any(keyword in first_line.lower() for keyword in ['question', 'answer', 'input', 'output', 'user', 'bot'])

        if has_header:
            reader = csv.DictReader(f, delimiter=separator)
            for row in reader:
                # Try to find question/answer columns
                question = None
                answer = None

                # Common column names for questions
                for col in ['question', 'Question', 'QUESTION', 'input', 'Input', 'user', 'User', 'human', 'Human']:
                    if col in row:
                        question = row[col]
                        break

                # Common column names for answers
                for col in ['answer', 'Answer', 'ANSWER', 'output', 'Output', 'bot', 'Bot', 'assistant', 'Assistant', 'response', 'Response']:
                    if col in row:
                        answer = row[col]
                        break

                # If no specific columns found, use first two columns
                if question is None or answer is None:
                    keys = list(row.keys())
                    if len(keys) >= 2:
                        question = row[keys[0]]
                        answer = row[keys[1]]

                if question and answer and len(question.strip()) > 0 and len(answer.strip()) > 0:
                    conversations.append({
                        "user": question.strip(),
                        "assistant": answer.strip()
                    })
        else:
            # No header - assume first column is question, second is answer
            reader = csv.reader(f, delimiter=separator)
            for row in reader:
                if len(row) >= 2:
                    question = row[0].strip()
                    answer = row[1].strip()
                    if question and answer:
                        conversations.append({
                            "user": question,
                            "assistant": answer
                        })

    # Save to JSON
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(conversations, f, indent=2, ensure_ascii=False)

    return len(conversations)

def main():
    parser = argparse.ArgumentParser(description='Convert Kaggle chatbot datasets to JSON training format')
    parser.add_argument('input', help='Input CSV/TSV file')
    parser.add_argument('output', help='Output JSON file')
    parser.add_argument('--separator', '-s', default=',', help='Column separator (default: comma)')

    args = parser.parse_args()

    print(f"Converting {args.input} to {args.output}...")
    count = convert_csv_to_json(args.input, args.output, args.separator)
    print(f"Successfully converted {count} conversation pairs!")
    print(f"Output saved to: {args.output}")

if __name__ == "__main__":
    main()
