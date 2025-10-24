"""Deep Research 에이전트의 메인 LangGraph 구현."""

import asyncio
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    filter_messages,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from open_deep_research.configuration import (
    Configuration,
)
from open_deep_research.prompts import (
    clarify_with_user_instructions,
    compress_research_simple_human_message,
    compress_research_system_prompt,
    final_report_generation_prompt,
    lead_researcher_prompt,
    research_system_prompt,
    transform_messages_into_research_topic_prompt,
)
from open_deep_research.state import (
    AgentInputState,
    AgentState,
    ClarifyWithUser,
    ConductResearch,
    ResearchComplete,
    ResearcherOutputState,
    ResearcherState,
    ResearchQuestion,
    SupervisorState,
)
from open_deep_research.utils import (
    anthropic_websearch_called,
    get_all_tools,
    get_api_key_for_model,
    get_model_token_limit,
    get_notes_from_tool_calls,
    get_today_str,
    is_token_limit_exceeded,
    openai_websearch_called,
    remove_up_to_last_ai_message,
    think_tool,
)

# 에이전트 전체에서 사용할 구성 가능한 모델 초기화
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)

async def clarify_with_user(state: AgentState, config: RunnableConfig) -> Command[Literal["write_research_brief", "__end__"]]:
    """사용자 메시지를 분석하고 연구 범위가 불명확한 경우 명확화 질문을 합니다.

    이 함수는 연구를 진행하기 전에 사용자의 요청에 명확화가 필요한지 판단합니다.
    명확화가 비활성화되어 있거나 필요하지 않으면 바로 연구로 진행합니다.

    Args:
        state: 사용자 메시지를 포함하는 현재 에이전트 상태
        config: 모델 설정 및 선호사항이 포함된 런타임 구성

    Returns:
        명확화 질문으로 종료하거나 연구 브리프로 진행하는 Command
    """
    # Step 1: Configuration에서 allow_clarification가 활성화되어 있는지 확인
    configurable = Configuration.from_runnable_config(config)
    if not configurable.allow_clarification:
        # 명확화 단계를 건너뛰고 바로 연구로 진행
        return Command(goto="write_research_brief")

    # Step 2: 구조화된 명확화 분석을 위해 모델 준비
    messages = state["messages"]
    model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }

    # 구조화된 출력 및 재시도 로직으로 모델 구성
    clarification_model = (
        configurable_model
        .with_structured_output(ClarifyWithUser)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(model_config)
    )

    # Step 3: 명확화가 필요한지 분석
    prompt_content = clarify_with_user_instructions.format(
        messages=get_buffer_string(messages),
        date=get_today_str()
    )
    response = await clarification_model.ainvoke([HumanMessage(content=prompt_content)])

    # Step 4: 명확화 분석 결과에 따라 라우팅
    if response.need_clarification:
        # 사용자에게 명확화 질문으로 종료
        return Command(
            goto=END,
            update={"messages": [AIMessage(content=response.question)]}
        )
    else:
        # 검증 메시지와 함께 연구로 진행
        return Command(
            goto="write_research_brief",
            update={"messages": [AIMessage(content=response.verification)]}
        )


async def write_research_brief(state: AgentState, config: RunnableConfig) -> Command[Literal["research_supervisor"]]:
    """사용자 메시지를 구조화된 연구 브리프로 변환하고 슈퍼바이저를 초기화합니다.

    이 함수는 사용자의 메시지를 분석하여 연구 슈퍼바이저를 안내할 집중적인
    연구 브리프를 생성합니다. 또한 적절한 프롬프트와 지시사항으로 초기 슈퍼바이저
    컨텍스트를 설정합니다.

    Args:
        state: 사용자 메시지를 포함하는 현재 에이전트 상태
        config: 모델 설정이 포함된 런타임 구성

    Returns:
        초기화된 컨텍스트와 함께 연구 슈퍼바이저로 진행하는 Command
    """
    # Step 1: 구조화된 출력을 위해 연구 모델 설정
    configurable = Configuration.from_runnable_config(config)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }

    # 구조화된 연구 질문 생성을 위해 모델 구성
    research_model = (
        configurable_model
        .with_structured_output(ResearchQuestion)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Step 2: 사용자 메시지로부터 구조화된 연구 브리프 생성
    prompt_content = transform_messages_into_research_topic_prompt.format(
        messages=get_buffer_string(state.get("messages", [])),
        date=get_today_str()
    )
    response = await research_model.ainvoke([HumanMessage(content=prompt_content)])

    # Step 3: 연구 브리프와 지시사항으로 슈퍼바이저 초기화
    supervisor_system_prompt = lead_researcher_prompt.format(
        date=get_today_str(),
        max_concurrent_research_units=configurable.max_concurrent_research_units,
        max_researcher_iterations=configurable.max_researcher_iterations
    )
    
    return Command(
        goto="research_supervisor", 
        update={
            "research_brief": response.research_brief,
            "supervisor_messages": {
                "type": "override",
                "value": [
                    SystemMessage(content=supervisor_system_prompt),
                    HumanMessage(content=response.research_brief)
                ]
            }
        }
    )


async def supervisor(state: SupervisorState, config: RunnableConfig) -> Command[Literal["supervisor_tools"]]:
    """연구 전략을 계획하고 researcher에게 위임하는 리드 연구 슈퍼바이저입니다.

    슈퍼바이저는 연구 브리프를 분석하고 연구를 관리 가능한 작업으로 분해하는 방법을 결정합니다.
    전략적 계획을 위해 think_tool을 사용하거나, 하위 researcher에게 작업을 위임하기 위해 ConductResearch를,
    또는 결과에 만족하면 ResearchComplete를 사용할 수 있습니다.

    Args:
        state: 메시지와 연구 컨텍스트가 포함된 현재 슈퍼바이저 상태
        config: 모델 설정이 포함된 런타임 구성

    Returns:
        도구 실행을 위해 supervisor_tools로 진행하는 Command
    """
    # Step 1: 사용 가능한 도구로 슈퍼바이저 모델 구성
    configurable = Configuration.from_runnable_config(config)
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }

    # 사용 가능한 도구: 연구 위임, 완료 신호, 전략적 사고
    lead_researcher_tools = [ConductResearch, ResearchComplete, think_tool]

    # 도구, 재시도 로직, 모델 설정으로 모델 구성
    research_model = (
        configurable_model
        .bind_tools(lead_researcher_tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Step 2: 현재 컨텍스트를 기반으로 슈퍼바이저 응답 생성
    supervisor_messages = state.get("supervisor_messages", [])
    response = await research_model.ainvoke(supervisor_messages)

    # Step 3: 상태를 업데이트하고 도구 실행으로 진행
    return Command(
        goto="supervisor_tools",
        update={
            "supervisor_messages": [response],
            "research_iterations": state.get("research_iterations", 0) + 1
        }
    )

async def supervisor_tools(state: SupervisorState, config: RunnableConfig) -> Command[Literal["supervisor", "__end__"]]:
    """연구 위임 및 전략적 사고를 포함하여 슈퍼바이저가 호출한 도구를 실행합니다.

    이 함수는 세 가지 유형의 슈퍼바이저 도구 호출을 처리합니다:
    1. think_tool - 대화를 계속하는 전략적 성찰
    2. ConductResearch - 하위 researcher에게 연구 작업을 위임
    3. ResearchComplete - 연구 단계 완료를 신호

    Args:
        state: 메시지와 반복 횟수가 포함된 현재 슈퍼바이저 상태
        config: 연구 제한 및 모델 설정이 포함된 런타임 구성

    Returns:
        슈퍼비전 루프를 계속하거나 연구 단계를 종료하는 Command
    """
    # Step 1: 현재 상태를 추출하고 종료 조건 확인
    configurable = Configuration.from_runnable_config(config)
    supervisor_messages = state.get("supervisor_messages", [])
    research_iterations = state.get("research_iterations", 0)
    most_recent_message = supervisor_messages[-1]

    # 연구 단계의 종료 기준 정의
    exceeded_allowed_iterations = research_iterations > configurable.max_researcher_iterations
    no_tool_calls = not most_recent_message.tool_calls
    research_complete_tool_call = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    # 종료 조건이 충족되면 종료
    if exceeded_allowed_iterations or no_tool_calls or research_complete_tool_call:
        return Command(
            goto=END,
            update={
                "notes": get_notes_from_tool_calls(supervisor_messages),
                "research_brief": state.get("research_brief", "")
            }
        )

    # Step 2: 모든 도구 호출을 함께 처리 (think_tool과 ConductResearch 모두)
    all_tool_messages = []
    update_payload = {"supervisor_messages": []}

    # think_tool 호출 처리 (전략적 성찰)
    think_tool_calls = [
        tool_call for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "think_tool"
    ]
    
    for tool_call in think_tool_calls:
        reflection_content = tool_call["args"]["reflection"]
        all_tool_messages.append(ToolMessage(
            content=f"Reflection recorded: {reflection_content}",
            name="think_tool",
            tool_call_id=tool_call["id"]
        ))
    
    # ConductResearch 호출 처리 (연구 위임)
    conduct_research_calls = [
        tool_call for tool_call in most_recent_message.tool_calls
        if tool_call["name"] == "ConductResearch"
    ]

    if conduct_research_calls:
        try:
            # 리소스 고갈을 방지하기 위해 동시 연구 단위 제한
            allowed_conduct_research_calls = conduct_research_calls[:configurable.max_concurrent_research_units]
            overflow_conduct_research_calls = conduct_research_calls[configurable.max_concurrent_research_units:]

            # 연구 작업을 병렬로 실행
            research_tasks = [
                researcher_subgraph.ainvoke({
                    "researcher_messages": [
                        HumanMessage(content=tool_call["args"]["research_topic"])
                    ],
                    "research_topic": tool_call["args"]["research_topic"]
                }, config)
                for tool_call in allowed_conduct_research_calls
            ]

            tool_results = await asyncio.gather(*research_tasks)

            # 연구 결과로 도구 메시지 생성
            for observation, tool_call in zip(tool_results, allowed_conduct_research_calls):
                all_tool_messages.append(ToolMessage(
                    content=observation.get("compressed_research", "연구 보고서 합성 오류: 최대 재시도 횟수 초과"),
                    name=tool_call["name"],
                    tool_call_id=tool_call["id"]
                ))

            # 초과 연구 호출은 오류 메시지로 처리
            for overflow_call in overflow_conduct_research_calls:
                all_tool_messages.append(ToolMessage(
                    content=f"오류: 이미 최대 동시 연구 단위 수를 초과했으므로 이 연구를 실행하지 않았습니다. {configurable.max_concurrent_research_units}개 이하의 연구 단위로 다시 시도해주세요.",
                    name="ConductResearch",
                    tool_call_id=overflow_call["id"]
                ))

            # 모든 연구 결과에서 원시 노트 집계
            raw_notes_concat = "\n".join([
                "\n".join(observation.get("raw_notes", []))
                for observation in tool_results
            ])

            if raw_notes_concat:
                update_payload["raw_notes"] = [raw_notes_concat]

        except Exception as e:
            # 연구 실행 오류 처리
            if is_token_limit_exceeded(e, configurable.research_model) or True:
                # 토큰 제한 초과 또는 기타 오류 - 연구 단계 종료
                return Command(
                    goto=END,
                    update={
                        "notes": get_notes_from_tool_calls(supervisor_messages),
                        "research_brief": state.get("research_brief", "")
                    }
                )

    # Step 3: 모든 도구 결과와 함께 명령 반환
    update_payload["supervisor_messages"] = all_tool_messages
    return Command(
        goto="supervisor",
        update=update_payload
    )

# 슈퍼바이저 서브그래프 구성
# 연구 위임 및 조정을 관리하는 슈퍼바이저 워크플로우 생성
supervisor_builder = StateGraph(SupervisorState, config_schema=Configuration)

# 연구 관리를 위한 슈퍼바이저 노드 추가
supervisor_builder.add_node("supervisor", supervisor)           # 메인 슈퍼바이저 로직
supervisor_builder.add_node("supervisor_tools", supervisor_tools)  # 도구 실행 핸들러

# 슈퍼바이저 워크플로우 엣지 정의
supervisor_builder.add_edge(START, "supervisor")  # 슈퍼바이저 진입점

# 메인 워크플로우에서 사용할 슈퍼바이저 서브그래프 컴파일
supervisor_subgraph = supervisor_builder.compile()

async def researcher(state: ResearcherState, config: RunnableConfig) -> Command[Literal["researcher_tools"]]:
    """특정 주제에 대해 집중적인 연구를 수행하는 개별 researcher입니다.

    이 researcher은 슈퍼바이저로부터 특정 연구 주제를 받아서 사용 가능한 도구
    (검색, think_tool, MCP 도구)를 사용하여 포괄적인 정보를 수집합니다.
    검색 사이에 전략적 계획을 위해 think_tool을 사용할 수 있습니다.

    Args:
        state: 메시지와 주제 컨텍스트가 포함된 현재 researcher 상태
        config: 모델 설정 및 도구 가용성이 포함된 런타임 구성

    Returns:
        도구 실행을 위해 researcher_tools로 진행하는 Command
    """
    # Step 1: 구성을 로드하고 도구 가용성 검증
    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])

    # 사용 가능한 모든 연구 도구 가져오기 (검색, MCP, think_tool)
    tools = await get_all_tools(config)
    if len(tools) == 0:
        raise ValueError(
            "연구를 수행할 도구를 찾을 수 없습니다: 검색 API를 구성하거나 "
            "MCP 도구를 구성에 추가해주세요."
        )

    # Step 2: 도구로 researcher 모델 구성
    research_model_config = {
        "model": configurable.research_model,
        "max_tokens": configurable.research_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.research_model, config),
        "tags": ["langsmith:nostream"]
    }

    # MCP 컨텍스트가 있으면 시스템 프롬프트 준비
    researcher_prompt = research_system_prompt.format(
        mcp_prompt=configurable.mcp_prompt or "",
        date=get_today_str()
    )

    # 도구, 재시도 로직, 설정으로 모델 구성
    research_model = (
        configurable_model
        .bind_tools(tools)
        .with_retry(stop_after_attempt=configurable.max_structured_output_retries)
        .with_config(research_model_config)
    )

    # Step 3: 시스템 컨텍스트와 함께 researcher 응답 생성
    messages = [SystemMessage(content=researcher_prompt)] + researcher_messages
    response = await research_model.ainvoke(messages)

    # Step 4: 상태를 업데이트하고 도구 실행으로 진행
    return Command(
        goto="researcher_tools",
        update={
            "researcher_messages": [response],
            "tool_call_iterations": state.get("tool_call_iterations", 0) + 1
        }
    )

# 도구 실행 헬퍼 함수
async def execute_tool_safely(tool, args, config):
    """오류 처리와 함께 도구를 안전하게 실행합니다."""
    try:
        return await tool.ainvoke(args, config)
    except Exception as e:
        return f"도구 실행 오류: {str(e)}"


async def researcher_tools(state: ResearcherState, config: RunnableConfig) -> Command[Literal["researcher", "compress_research"]]:
    """검색 도구 및 전략적 사고를 포함하여 researcher이 호출한 도구를 실행합니다.

    이 함수는 다양한 유형의 researcher 도구 호출을 처리합니다:
    1. think_tool - 연구 대화를 계속하는 전략적 성찰
    2. 검색 도구 (tavily_search, web_search) - 정보 수집
    3. MCP 도구 - 외부 도구 통합
    4. ResearchComplete - 개별 연구 작업 완료를 신호

    Args:
        state: 메시지와 반복 횟수가 포함된 현재 researcher 상태
        config: 연구 제한 및 도구 설정이 포함된 런타임 구성

    Returns:
        연구 루프를 계속하거나 압축으로 진행하는 Command
    """
    # Step 1: 현재 상태를 추출하고 조기 종료 조건 확인
    configurable = Configuration.from_runnable_config(config)
    researcher_messages = state.get("researcher_messages", [])
    most_recent_message = researcher_messages[-1]

    # 도구 호출이 없으면 조기 종료 (네이티브 웹 검색 포함)
    has_tool_calls = bool(most_recent_message.tool_calls)
    has_native_search = (
        openai_websearch_called(most_recent_message) or
        anthropic_websearch_called(most_recent_message)
    )

    if not has_tool_calls and not has_native_search:
        return Command(goto="compress_research")

    # Step 2: 기타 도구 호출 처리 (검색, MCP 도구 등)
    tools = await get_all_tools(config)
    tools_by_name = {
        tool.name if hasattr(tool, "name") else tool.get("name", "web_search"): tool
        for tool in tools
    }

    # 모든 도구 호출을 병렬로 실행
    tool_calls = most_recent_message.tool_calls
    tool_execution_tasks = [
        execute_tool_safely(tools_by_name[tool_call["name"]], tool_call["args"], config)
        for tool_call in tool_calls
    ]
    observations = await asyncio.gather(*tool_execution_tasks)

    # 실행 결과로부터 도구 메시지 생성
    tool_outputs = [
        ToolMessage(
            content=observation,
            name=tool_call["name"],
            tool_call_id=tool_call["id"]
        )
        for observation, tool_call in zip(observations, tool_calls)
    ]

    # Step 3: 늦은 종료 조건 확인 (도구 처리 후)
    exceeded_iterations = state.get("tool_call_iterations", 0) >= configurable.max_react_tool_calls
    research_complete_called = any(
        tool_call["name"] == "ResearchComplete"
        for tool_call in most_recent_message.tool_calls
    )

    if exceeded_iterations or research_complete_called:
        # 연구를 종료하고 압축으로 진행
        return Command(
            goto="compress_research",
            update={"researcher_messages": tool_outputs}
        )

    # 도구 결과와 함께 연구 루프 계속
    return Command(
        goto="researcher",
        update={"researcher_messages": tool_outputs}
    )

async def compress_research(state: ResearcherState, config: RunnableConfig):
    """연구 결과를 간결하고 구조화된 요약으로 압축하고 합성합니다.

    이 함수는 researcher의 모든 연구 결과, 도구 출력, AI 메시지를 받아서
    모든 중요한 정보와 결과를 보존하면서 깨끗하고 포괄적인 요약으로 정제합니다.

    Args:
        state: 축적된 연구 메시지가 포함된 현재 researcher 상태
        config: 압축 모델 설정이 포함된 런타임 구성

    Returns:
        압축된 연구 요약과 원시 노트를 포함하는 딕셔너리
    """
    # Step 1: 압축 모델 구성
    configurable = Configuration.from_runnable_config(config)
    synthesizer_model = configurable_model.with_config({
        "model": configurable.compression_model,
        "max_tokens": configurable.compression_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.compression_model, config),
        "tags": ["langsmith:nostream"]
    })

    # Step 2: 압축을 위한 메시지 준비
    researcher_messages = state.get("researcher_messages", [])

    # 연구 모드에서 압축 모드로 전환하는 지시사항 추가
    researcher_messages.append(HumanMessage(content=compress_research_simple_human_message))

    # Step 3: 토큰 제한 문제에 대한 재시도 로직으로 압축 시도
    synthesis_attempts = 0
    max_attempts = 3

    while synthesis_attempts < max_attempts:
        try:
            # 압축 작업에 집중한 시스템 프롬프트 생성
            compression_prompt = compress_research_system_prompt.format(date=get_today_str())
            messages = [SystemMessage(content=compression_prompt)] + researcher_messages

            # 압축 실행
            response = await synthesizer_model.ainvoke(messages)

            # 모든 도구 및 AI 메시지에서 원시 노트 추출
            raw_notes_content = "\n".join([
                str(message.content)
                for message in filter_messages(researcher_messages, include_types=["tool", "ai"])
            ])

            # 성공적인 압축 결과 반환
            return {
                "compressed_research": str(response.content),
                "raw_notes": [raw_notes_content]
            }

        except Exception as e:
            synthesis_attempts += 1

            # 이전 메시지 제거를 통해 토큰 제한 초과 처리
            if is_token_limit_exceeded(e, configurable.research_model):
                researcher_messages = remove_up_to_last_ai_message(researcher_messages)
                continue

            # 기타 오류의 경우 재시도 계속
            continue

    # Step 4: 모든 시도가 실패한 경우 오류 결과 반환
    raw_notes_content = "\n".join([
        str(message.content)
        for message in filter_messages(researcher_messages, include_types=["tool", "ai"])
    ])

    return {
        "compressed_research": "연구 보고서 합성 오류: 최대 재시도 횟수 초과",
        "raw_notes": [raw_notes_content]
    }

# researcher 서브그래프 구성
# 특정 주제에 대한 집중적인 연구를 수행하기 위한 개별 researcher 워크플로우 생성
researcher_builder = StateGraph(
    ResearcherState,
    output=ResearcherOutputState,
    config_schema=Configuration
)

# 연구 실행 및 압축을 위한 researcher 노드 추가
researcher_builder.add_node("researcher", researcher)                 # 메인 researcher 로직
researcher_builder.add_node("researcher_tools", researcher_tools)     # 도구 실행 핸들러
researcher_builder.add_node("compress_research", compress_research)   # 연구 압축

# researcher 워크플로우 엣지 정의
researcher_builder.add_edge(START, "researcher")           # researcher 진입점
researcher_builder.add_edge("compress_research", END)      # 압축 후 종료점

# 슈퍼바이저의 병렬 실행을 위한 researcher 서브그래프 컴파일
researcher_subgraph = researcher_builder.compile()

async def final_report_generation(state: AgentState, config: RunnableConfig):
    """토큰 제한을 위한 재시도 로직과 함께 최종 종합 연구 보고서를 생성합니다.

    이 함수는 수집된 모든 연구 결과를 받아서 구성된 보고서 생성 모델을 사용하여
    잘 구조화된 포괄적인 최종 보고서로 합성합니다.

    Args:
        state: 연구 결과 및 컨텍스트를 포함하는 에이전트 상태
        config: 모델 설정 및 API 키가 포함된 런타임 구성

    Returns:
        최종 보고서와 초기화된 상태를 포함하는 딕셔너리
    """
    # Step 1: 연구 결과를 추출하고 상태 초기화 준비
    notes = state.get("notes", [])
    cleared_state = {"notes": {"type": "override", "value": []}}
    findings = "\n".join(notes)

    # Step 2: 최종 보고서 생성 모델 구성
    configurable = Configuration.from_runnable_config(config)
    writer_model_config = {
        "model": configurable.final_report_model,
        "max_tokens": configurable.final_report_model_max_tokens,
        "api_key": get_api_key_for_model(configurable.final_report_model, config),
        "tags": ["langsmith:nostream"]
    }

    # Step 3: 토큰 제한 재시도 로직으로 보고서 생성 시도
    max_retries = 3
    current_retry = 0
    findings_token_limit = None

    while current_retry <= max_retries:
        try:
            # 모든 연구 컨텍스트를 포함한 포괄적인 프롬프트 생성
            final_report_prompt = final_report_generation_prompt.format(
                research_brief=state.get("research_brief", ""),
                messages=get_buffer_string(state.get("messages", [])),
                findings=findings,
                date=get_today_str()
            )

            # 최종 보고서 생성
            final_report = await configurable_model.with_config(writer_model_config).ainvoke([
                HumanMessage(content=final_report_prompt)
            ])

            # 성공적인 보고서 생성 반환
            return {
                "final_report": final_report.content,
                "messages": [final_report],
                **cleared_state
            }

        except Exception as e:
            # 점진적 잘라내기로 토큰 제한 초과 오류 처리
            if is_token_limit_exceeded(e, configurable.final_report_model):
                current_retry += 1

                if current_retry == 1:
                    # 첫 번째 재시도: 초기 잘라내기 제한 결정
                    model_token_limit = get_model_token_limit(configurable.final_report_model)
                    if not model_token_limit:
                        return {
                            "final_report": f"최종 보고서 생성 오류: 토큰 제한이 초과되었지만 모델의 최대 컨텍스트 길이를 확인할 수 없습니다. deep_researcher/utils.py의 모델 맵에 이 정보를 업데이트해주세요. {e}",
                            "messages": [AIMessage(content="토큰 제한으로 인해 보고서 생성 실패")],
                            **cleared_state
                        }
                    # 잘라내기를 위한 문자 근사값으로 토큰 제한의 4배 사용
                    findings_token_limit = model_token_limit * 4
                else:
                    # 이후 재시도: 매번 10%씩 감소
                    findings_token_limit = int(findings_token_limit * 0.9)

                # 결과를 잘라내고 재시도
                findings = findings[:findings_token_limit]
                continue
            else:
                # 토큰 제한 아닌 오류: 즉시 오류 반환
                return {
                    "final_report": f"최종 보고서 생성 오류: {e}",
                    "messages": [AIMessage(content="오류로 인해 보고서 생성 실패")],
                    **cleared_state
                }

    # Step 4: 모든 재시도가 소진된 경우 실패 결과 반환
    return {
        "final_report": "최종 보고서 생성 오류: 최대 재시도 횟수 초과",
        "messages": [AIMessage(content="최대 재시도 후 보고서 생성 실패")],
        **cleared_state
    }

# 메인 Deep Researcher 그래프 구성
# 사용자 입력부터 최종 보고서까지 완전한 심층 연구 워크플로우 생성
deep_researcher_builder = StateGraph(
    AgentState,
    input=AgentInputState,
    config_schema=Configuration
)

# 완전한 연구 프로세스를 위한 메인 워크플로우 노드 추가
deep_researcher_builder.add_node("clarify_with_user", clarify_with_user)           # 사용자 명확화 단계
deep_researcher_builder.add_node("write_research_brief", write_research_brief)     # 연구 계획 단계
deep_researcher_builder.add_node("research_supervisor", supervisor_subgraph)       # 연구 실행 단계
deep_researcher_builder.add_node("final_report_generation", final_report_generation)  # 보고서 생성 단계

# 순차 실행을 위한 메인 워크플로우 엣지 정의
deep_researcher_builder.add_edge(START, "clarify_with_user")                       # 진입점
deep_researcher_builder.add_edge("research_supervisor", "final_report_generation") # 연구에서 보고서로
deep_researcher_builder.add_edge("final_report_generation", END)                   # 최종 종료점

# 완전한 Deep Researcher 워크플로우 컴파일
deep_researcher = deep_researcher_builder.compile()