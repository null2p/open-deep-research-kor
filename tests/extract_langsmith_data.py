#!/usr/bin/env python3
"""LangSmith에서 데이터를 추출하고 구성 가능한 데이터셋으로 JSONL 파일로 저장합니다."""

import os
import json
import argparse
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()


def extract_langsmith_data(project_name, model_name, dataset_name, api_key):
    """LangSmith에서 데이터를 추출하고 JSONL 파일로 저장합니다."""
    print(f"LangSmith 프로젝트에서 데이터 추출 중: {project_name}")
    print(f"사용 중인 데이터셋: {dataset_name}")

    client = Client(api_key=api_key)

    # reference dataset id를 얻기 위해 프로젝트 읽기
    project_data = client.read_project(project_name=project_name)

    # 예제를 얻기 위해 reference dataset 읽기
    examples_gen = client.list_examples(dataset_id=project_data.reference_dataset_id)
    examples = []
    for example in examples_gen:
        examples.append(example)
    examples_dict = {example.id: example for example in examples}

    # 실행의 입력, 출력 및 reference_example_ids를 얻기 위해 프로젝트 실행 읽기
    output_runs = client.list_runs(
        project_name=project_name,
        is_root=True
    )

    runs = []
    for run in output_runs:
        if run.outputs is not None and run.outputs.get("final_report") is not None:
            runs.append(run)

    output_jsonl = [
        {
            "id": examples_dict[run.reference_example_id].metadata["id"],
            "prompt": run.inputs["inputs"]["messages"][0]["content"],
            "article": run.outputs["final_report"],
        } for run in runs
    ]

    # tests/expt_results 디렉토리에 JSONL 파일로 output_jsonl 작성
    output_file_path = f"tests/expt_results/{dataset_name}_{model_name}.jsonl"
    os.makedirs(os.path.dirname(output_file_path), exist_ok=True)
    with open(output_file_path, 'w', encoding='utf-8') as f:
        for item in output_jsonl:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"데이터가 {output_file_path}에 작성되었습니다")
    print(f"총 레코드 수: {len(output_jsonl)}")
    return output_file_path


def main():
    parser = argparse.ArgumentParser(description='LangSmith 프로젝트에서 데이터 추출')
    parser.add_argument('--project-name', required=True, help='LangSmith 프로젝트 이름')
    parser.add_argument('--model-name', required=True, help='출력 파일명에 사용할 모델 이름')
    parser.add_argument('--dataset-name', required=True, help='출력 파일명에 사용할 데이터셋 이름')
    parser.add_argument('--api-key', help='LangSmith API 키 (기본값: LANGSMITH_API_KEY 환경 변수)')

    args = parser.parse_args()

    api_key = args.api_key or os.getenv('LANGSMITH_API_KEY')
    if not api_key:
        raise ValueError("API 키는 --api-key 또는 LANGSMITH_API_KEY 환경 변수를 통해 제공되어야 합니다")

    extract_langsmith_data(
        project_name=args.project_name,
        model_name=args.model_name,
        dataset_name=args.dataset_name,
        api_key=api_key
    )


if __name__ == "__main__":
    main()