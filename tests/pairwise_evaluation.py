from langchain_anthropic import ChatAnthropic
from langsmith.evaluation import evaluate_comparative
from pydantic import BaseModel, Field

HEAD_TO_HEAD_PROMPT = """
딥 리서치 에이전트의 두 가지 다른 구현을 테스트하고 있습니다. 이 리서치 에이전트는 주어진 질문에 대해 깊이 있는 리서치를 수행하도록 설계되었습니다.

질문은 다음과 같았습니다:
{question}

첫 번째 구현의 응답:
{answer_a}

두 번째 구현의 응답:
{answer_b}

이러한 에이전트를 평가하기 위해 다음 기준을 염두에 두세요:
- 좋은 리서치 에이전트는 질문에 답하기에 충분한 출처를 조사해야 합니다. 이러한 출처는 다양하고 고품질이어야 합니다. 더 많은 출처가 항상 더 좋은 것은 아니지만, 주장에 대해 확신을 가지기에 충분한 출처를 갖는 것이 중요합니다.
- 좋은 리서치 에이전트는 사용자의 질문에 완전하고 포괄적으로 답해야 합니다.
- 딥 리서치 에이전트는 비용이 많이 듭니다. 사용자는 매우 우수하고 상세한 답변을 기대합니다. 이 응답에서 필요한 모든 정보를 얻어야 하며, 일반적으로 후속 질문을 할 필요가 없어야 합니다.
- 모든 주장에 대해 인용이 제공되어야 하며, 읽고 이해하기 쉬운 방식으로 형식화되어야 합니다.

중요:
이 두 구현은 다르게 리서치를 수행했으므로 다른 정보와 다른 출처를 가질 수 있습니다. 이것은 평가해야 할 핵심 사항입니다.
어떤 에이전트가 더 나은 출처를 찾고 질문에 더 잘 답할 수 있었습니까? 가장 중요한 #1은 답변의 품질과 포괄성입니다.

이러한 기준을 염두에 두고, 선호하는 응답을 선택하고 그 이유를 설명해 주세요!
"""

class HeadToHeadRanking(BaseModel):
    reasoning: str = Field(description="선호하는 답변을 선택한 이유에 대한 추론. 상세한 설명이어야 합니다!")
    preferred_answer: int = Field(description="1과 2 중 선호하는 답변, 1은 첫 번째 응답, 2는 두 번째 응답입니다.")


def head_to_head_evaluator(inputs: dict, outputs: list[dict]) -> list:
    grader_llm = ChatAnthropic(
        model="claude-opus-4-20250514",
        max_tokens=20000,
        thinking={"type": "enabled", "budget_tokens": 16000},
    )

    response = grader_llm.with_structured_output(HeadToHeadRanking).invoke(HEAD_TO_HEAD_PROMPT.format(
        question=inputs["messages"][0]["content"],
        answer_a=outputs[0].get("final_report", "N/A"),
        answer_b=outputs[1].get("final_report", "N/A"),
    ))

    if response.preferred_answer == 1:
        scores = [1, 0]
    elif response.preferred_answer == 2:
        scores = [0, 1]
    else:
        scores = [0, 0]
    return scores


ALL_THREE_PROMPT = """
딥 리서치 에이전트의 세 가지 다른 구현을 테스트하고 있습니다. 이 리서치 에이전트는 주어진 질문에 대해 깊이 있는 리서치를 수행하도록 설계되었습니다.

질문은 다음과 같았습니다:
{question}

첫 번째 구현의 응답:
{answer_a}

두 번째 구현의 응답:
{answer_b}

세 번째 구현의 응답:
{answer_c}

이러한 에이전트를 평가하기 위해 다음 기준을 염두에 두세요:
- 좋은 리서치 에이전트는 질문에 답하기에 충분한 출처를 조사해야 합니다. 이러한 출처는 다양하고 고품질이어야 합니다. 더 많은 출처가 항상 더 좋은 것은 아니지만, 주장에 대해 확신을 가지기에 충분한 출처를 갖는 것이 중요합니다.
- 좋은 리서치 에이전트는 사용자의 질문에 완전하고 포괄적으로 답해야 합니다.
- 딥 리서치 에이전트는 비용이 많이 듭니다. 사용자는 매우 우수하고 상세한 답변을 기대합니다. 이 응답에서 필요한 모든 정보를 얻어야 하며, 일반적으로 후속 질문을 할 필요가 없어야 합니다.
- 모든 주장에 대해 인용이 제공되어야 하며, 읽고 이해하기 쉬운 방식으로 형식화되어야 합니다.

중요:
이 세 구현은 다르게 리서치를 수행했으므로 다른 정보와 다른 출처를 가질 수 있습니다. 이것은 평가해야 할 핵심 사항입니다.
어떤 에이전트가 더 나은 출처를 찾고 질문에 더 잘 답할 수 있었습니까? 가장 중요한 #1은 답변의 품질과 포괄성입니다.

이러한 기준을 염두에 두고, 응답을 1부터 3까지 순위를 매겨 주세요. 1은 가장 좋은 응답, 2는 두 번째로 좋은 응답, 3은 가장 나쁜 응답입니다.
그리고 선택한 순위에 대한 이유를 설명해 주세요!
"""

class Rankings(BaseModel):
    reasoning: str = Field(description="선호하는 답변을 선택한 이유에 대한 추론. 상세한 설명이어야 합니다!")
    preferred_answer: int = Field(description="1과 3 중 선호하는 답변, 1은 첫 번째 응답, 2는 두 번째 응답, 3은 세 번째 응답입니다.")
    second_best_answer: int = Field(description="1과 3 중 두 번째로 좋은 답변, 1은 첫 번째 응답, 2는 두 번째 응답, 3은 세 번째 응답입니다.")
    worst_answer: int = Field(description="1과 3 중 가장 나쁜 답변, 1은 첫 번째 응답, 2는 두 번째 응답, 3은 세 번째 응답입니다.")

def free_for_all_evaluator(inputs: dict, outputs: list[dict]) -> list:
    grader_llm = ChatAnthropic(
        model="claude-opus-4-20250514",
        max_tokens=20000,
        thinking={"type": "enabled", "budget_tokens": 16000},
    )

    response = grader_llm.with_structured_output(Rankings).invoke(ALL_THREE_PROMPT.format(
        question=inputs["messages"][0]["content"],
        answer_a=outputs[0].get("final_report", "N/A"),
        answer_b=outputs[1].get("final_report", "N/A"),
        answer_c=outputs[2].get("final_report", "N/A"),
    ))

    scores = [0, 0, 0]
    scores[response.preferred_answer - 1] = 1
    scores[response.second_best_answer - 1] = .5
    scores[response.worst_answer - 1] = 0
    return scores

single_agent = "DR Single Agent - Tavily #-87e8a6c0"
multi_agent_supervisor = "DR Supervisor: Multi Agent - Tavily #-cd25e7e3"
multi_agent_supervisor_v2 = "DR Supervisor: Multi Agent - Tavily (v2) #-40967f53"
multi_agent_workflow = "DR MAW - Tavily #-c6818a83"


# evaluate_comparative(
#     (single_agent_experiment_name, multi_agent_supervisor_experiment_name, multi_agent_workflow_experiment_name),  # Replace with the names/IDs of your experiments
#     evaluators=[free_for_all_evaluator],
#     randomize_order=True,
# )

evaluate_comparative(
    (single_agent, multi_agent_supervisor_v2),  # Replace with the names/IDs of your experiments
    evaluators=[head_to_head_evaluator],
    randomize_order=True,
)