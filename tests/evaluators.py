from typing import cast
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from open_deep_research.utils import get_today_str
from tests.prompts import RELEVANCE_PROMPT, STRUCTURE_PROMPT, GROUNDEDNESS_PROMPT, OVERALL_QUALITY_PROMPT, CORRECTNESS_PROMPT, COMPLETENESS_PROMPT

eval_model = ChatOpenAI(
    model="gpt-4.1",
)

def _format_input_query(inputs: dict) -> str:
    messages = inputs["messages"]
    if len(messages) == 1:
        return messages[0]["content"]

    role_to_string_format_map = {
        "user": "<user_input>\n{content}\n</user_input>",
        "assistant": "<assistant_follow_up>\n{content}\n</assistant_follow_up>",
    }

    return "\n\n".join([role_to_string_format_map[message["role"]].format(content=message["content"]) for message in messages])


class OverallQualityScore(BaseModel):
    """특정 기준에 대한 보고서의 전반적인 품질을 평가합니다."""
    research_depth: int = Field(description="보고서가 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")
    source_quality: int = Field(description="보고서가 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")
    analytical_rigor: int = Field(description="보고서가 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")
    practical_value: int = Field(description="보고서가 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")
    balance_and_objectivity: int = Field(description="보고서가 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")
    writing_quality: int = Field(description="보고서가 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")

def eval_overall_quality(inputs: dict, outputs: dict):
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    user_input_content = f"""User input: {query}\n\nReport: \n\n{final_report}\n\nEvaluate whether the report meets the criteria and provide detailed justification for your evaluation."""
    if isinstance(eval_model, ChatAnthropic):
        user_input_content = [{
            "type": "text",
            "text": user_input_content,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }]
    eval_result = cast(OverallQualityScore, eval_model.with_structured_output(OverallQualityScore).invoke([
        {"role": "system", "content": OVERALL_QUALITY_PROMPT.format(today=get_today_str())},
        {"role": "user", "content": user_input_content}
    ]))
    return [
        {"key": "research_depth_score", "score": eval_result.research_depth / 5},
        {"key": "source_quality_score", "score": eval_result.source_quality / 5},
        {"key": "analytical_rigor_score", "score": eval_result.analytical_rigor / 5},
        {"key": "practical_value_score", "score": eval_result.practical_value / 5},
        {"key": "balance_and_objectivity_score", "score": eval_result.balance_and_objectivity / 5},
        {"key": "writing_quality_score", "score": eval_result.writing_quality / 5},
    ]


class RelevanceScore(BaseModel):
    """특정 기준에 대한 보고서의 관련성을 평가합니다."""
    reasoning: str = Field(description="보고서의 구체적인 예시를 포함한 점수의 이유.")
    score: int = Field(description="보고서가 관련성에 대해 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")

def eval_relevance(inputs: dict, outputs: dict):
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    user_input_content = f"""User input: {query}\n\nReport: \n\n{final_report}\n\nEvaluate whether the report meets the criteria and provide detailed justification for your evaluation."""
    if isinstance(eval_model, ChatAnthropic):
        user_input_content = [{
            "type": "text",
            "text": user_input_content,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }]

    eval_result = cast(RelevanceScore, eval_model.with_structured_output(RelevanceScore).invoke([
        {"role": "system", "content": RELEVANCE_PROMPT.format(today=get_today_str())},
        {"role": "user", "content": user_input_content}
    ]))
    return {"key": "relevance_score", "score": eval_result.score / 5, "comment": eval_result.reasoning}


class StructureScore(BaseModel):
    """특정 기준에 대한 보고서의 구조를 평가합니다."""
    reasoning: str = Field(description="보고서의 구체적인 예시를 포함한 점수의 이유.")
    score: int = Field(description="보고서가 구조와 흐름에 대해 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")

def eval_structure(inputs: dict, outputs: dict):
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    user_input_content = STRUCTURE_PROMPT.format(user_question=query, report=final_report, today=get_today_str())
    if isinstance(eval_model, ChatAnthropic):
        user_input_content = [{
            "type": "text",
            "text": user_input_content,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }]

    eval_result = cast(StructureScore, eval_model.with_structured_output(StructureScore).invoke([
        {"role": "user", "content": user_input_content}
    ]))
    return {"key": "structure_and_cohesiveness_score", "score": eval_result.score / 5, "comment": eval_result.reasoning}


class CorrectnessScore(BaseModel):
    """특정 기준에 대한 보고서의 정확성을 평가합니다."""
    reasoning: str = Field(description="보고서의 구체적인 예시를 포함한 점수의 이유.")
    score: int = Field(description="보고서가 정확성에 대해 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")

def eval_correctness(inputs: dict, outputs: dict, reference_outputs: dict):
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    answer = reference_outputs["answer"]
    user_input_content = CORRECTNESS_PROMPT.format(user_question=query, report=final_report, answer=answer, today=get_today_str())
    if isinstance(eval_model, ChatAnthropic):
        user_input_content = [{
            "type": "text",
            "text": user_input_content,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }]

    eval_result = cast(CorrectnessScore, eval_model.with_structured_output(CorrectnessScore).invoke([
        {"role": "user", "content": user_input_content}
    ]))
    return {"key": "correctness_score", "score": eval_result.score / 5, "comment": eval_result.reasoning}

class GroundednessClaim(BaseModel):
    """보고서에서 추출한 주장과 컨텍스트에 근거가 있는지 여부"""
    claim: str = Field(description="보고서에서 추출된 주장.")
    grounded: bool = Field(description="주장이 컨텍스트에 근거가 있는지 여부.")

class GroundednessScore(BaseModel):
    """주장을 추출하고 컨텍스트에 근거가 있는지 평가합니다"""
    claims: list[GroundednessClaim] = Field(description="보고서에서 추출된 모든 주장과 컨텍스트에 근거가 있는지 여부.")

def eval_groundedness(inputs: dict, outputs: dict):
    final_report = outputs["final_report"]
    context = str(outputs["raw_notes"])

    user_input_content = GROUNDEDNESS_PROMPT.format(context=context, report=final_report, today=get_today_str())
    if isinstance(eval_model, ChatAnthropic):
        user_input_content = [{
            "type": "text",
            "text": user_input_content,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }]

    eval_result = cast(GroundednessScore, eval_model.with_structured_output(GroundednessScore).with_retry(stop_after_attempt=3).invoke([
        {"role": "user", "content": user_input_content},
    ]))
    # 0-1로 정규화
    grounded_claims = [claim for claim in eval_result.claims if claim.grounded]
    return {"key": "groundedness_score", "score": len(grounded_claims) / len(eval_result.claims), "comment": str(eval_result.claims)}


class CompletenessScore(BaseModel):
    """특정 기준에 대한 보고서의 완전성을 평가합니다."""
    reasoning: str = Field(description="보고서의 구체적인 예시를 포함한 점수의 이유.")
    score: int = Field(description="보고서가 완전성에 대해 제공된 기준을 충족하는지 보여주는 1-5 정수 점수 (1 = 전혀 충족하지 않음, 5 = 모든 기준 충족).")

def eval_completeness(inputs: dict, outputs: dict):
    query = _format_input_query(inputs)
    final_report = outputs["final_report"]
    research_brief = outputs["research_brief"]
    user_input_content = COMPLETENESS_PROMPT.format(user_question=query, research_brief=research_brief, report=final_report, today=get_today_str())
    if isinstance(eval_model, ChatAnthropic):
        user_input_content = [{
            "type": "text",
            "text": user_input_content,
            "cache_control": {"type": "ephemeral", "ttl": "1h"}
        }]

    eval_result = cast(CompletenessScore, eval_model.with_structured_output(CompletenessScore).invoke([
        {"role": "user", "content": user_input_content}
    ]))
    return {"key": "completeness_score", "score": eval_result.score / 5, "comment": eval_result.reasoning}