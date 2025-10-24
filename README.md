# 🔬 Open Deep Research

<img width="1388" height="298" alt="full_diagram" src="https://github.com/user-attachments/assets/12a2371b-8be2-4219-9b48-90503eb43c69" />

딥 리서치는 가장 인기 있는 에이전트 애플리케이션 중 하나로 부상했습니다. 이것은 간단하고 구성 가능한 완전 오픈소스 딥 리서치 에이전트로, 다양한 모델 제공업체, 검색 도구, MCP 서버에서 작동합니다. 성능은 많은 인기 있는 딥 리서치 에이전트와 동등합니다 ([Deep Research Bench 리더보드 참조](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard)).

<img width="817" height="666" alt="Screenshot 2025-07-13 at 11 21 12 PM" src="https://github.com/user-attachments/assets/052f2ed3-c664-4a4f-8ec2-074349dcaa3f" />

### 🔥 최근 업데이트

**2025년 8월 14일**: [여기](https://academy.langchain.com/courses/deep-research-with-langgraph)에서 무료 강좌를 확인하세요 (강좌 저장소는 [여기](https://github.com/langchain-ai/deep_research_from_scratch)). Open Deep Research 구축에 관한 내용입니다.

**2025년 8월 7일**: GPT-5를 추가하고 GPT-5 결과로 Deep Research Bench 평가를 업데이트했습니다.

**2025년 8월 2일**: 전체 점수 0.4344로 [Deep Research Bench 리더보드](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard)에서 6위를 달성했습니다.

**2025년 7월 30일**: 초기 구현에서 현재 버전으로의 진화 과정에 대한 [블로그 포스트](https://rlancemartin.github.io/2025/07/30/bitter_lesson/)를 읽어보세요.

**2025년 7월 16일**: [블로그](https://blog.langchain.com/open-deep-research/)에서 자세한 내용을 확인하고, 빠른 개요를 위한 [비디오](https://www.youtube.com/watch?v=agGiWUpxkhg)를 시청하세요.

### 🚀 빠른 시작

1. 저장소를 복제하고 가상 환경을 활성화합니다:
```bash
git clone https://github.com/langchain-ai/open_deep_research.git
cd open_deep_research
uv venv
source .venv/bin/activate  # Windows의 경우: .venv\Scripts\activate
```

2. 의존성을 설치합니다:
```bash
uv sync
# 또는
uv pip install -r pyproject.toml
```

3. 환경 변수를 사용자 정의하기 위해 `.env` 파일을 설정합니다 (모델 선택, 검색 도구 및 기타 구성 설정용):
```bash
cp .env.example .env
```

4. LangGraph 서버로 로컬에서 에이전트를 실행합니다:

```bash
# 의존성을 설치하고 LangGraph 서버를 시작합니다
uvx --refresh --from "langgraph-cli[inmem]" --with-editable . --python 3.11 langgraph dev --allow-blocking
```

이렇게 하면 브라우저에서 LangGraph Studio UI가 열립니다.

```
- 🚀 API: http://127.0.0.1:2024
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- 📚 API Docs: http://127.0.0.1:2024/docs
```

`messages` 입력 필드에 질문을 입력하고 `Submit`을 클릭하세요. "Manage Assistants" 탭에서 다른 구성을 선택할 수 있습니다.

### ⚙️ 구성

#### LLM :brain:

Open Deep Research는 [init_chat_model() API](https://python.langchain.com/docs/how_to/chat_models_universal_init/)를 통해 다양한 LLM 제공업체를 지원합니다. 여러 가지 작업에 LLM을 사용합니다. 자세한 내용은 [configuration.py](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/configuration.py) 파일의 모델 필드를 참조하세요. LangGraph Studio UI를 통해 액세스할 수 있습니다.

- **요약(Summarization)** (기본값: `openai:gpt-4.1-mini`): 검색 API 결과를 요약합니다
- **리서치(Research)** (기본값: `openai:gpt-4.1`): 검색 에이전트를 구동합니다
- **압축(Compression)** (기본값: `openai:gpt-4.1`): 리서치 결과를 압축합니다
- **최종 보고서 모델(Final Report Model)** (기본값: `openai:gpt-4.1`): 최종 보고서를 작성합니다

> 참고: 선택한 모델은 [structured outputs](https://python.langchain.com/docs/integrations/chat/)과 [tool calling](https://python.langchain.com/docs/how_to/tool_calling/)을 지원해야 합니다.

> 참고: OpenRouter의 경우 [이 가이드](https://github.com/langchain-ai/open_deep_research/issues/75#issuecomment-2811472408)를 따르고, Ollama를 통한 로컬 모델은 [설정 지침](https://github.com/langchain-ai/open_deep_research/issues/65#issuecomment-2743586318)을 참조하세요.

#### Search API :mag:

Open Deep Research는 다양한 검색 도구를 지원합니다. 기본적으로 [Tavily](https://www.tavily.com/) 검색 API를 사용합니다. MCP와 완벽하게 호환되며 Anthropic과 OpenAI의 네이티브 웹 검색과 함께 작동합니다. 자세한 내용은 [configuration.py](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/configuration.py) 파일의 `search_api`와 `mcp_config` 필드를 참조하세요. LangGraph Studio UI를 통해 액세스할 수 있습니다.

#### 기타

Open Deep Research의 동작을 사용자 정의하는 다양한 설정은 [configuration.py](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/configuration.py)의 필드를 참조하세요. 

### 📊 평가

Open Deep Research는 [Deep Research Bench](https://huggingface.co/spaces/Ayanami0730/DeepResearch-Leaderboard)를 사용한 평가를 위해 구성되었습니다. 이 벤치마크는 22개 분야(예: 과학 및 기술, 비즈니스 및 금융)의 도메인 전문가가 제작한 100개의 박사 수준 리서치 작업(영어 50개, 중국어 50개)으로 구성되어 있으며, 실제 딥 리서치 요구 사항을 반영합니다. 2가지 평가 지표가 있지만, 리더보드는 RACE 점수를 기반으로 합니다. 이는 LLM-as-a-judge(Gemini)를 사용하여 일련의 지표에 걸쳐 전문가가 작성한 골든 세트 보고서와 비교하여 리서치 보고서를 평가합니다.

#### 사용법

> 경고: 100개 예제를 실행하는 데 모델 선택에 따라 약 $20-$100의 비용이 발생할 수 있습니다.

데이터셋은 [이 링크를 통해 LangSmith에서](https://smith.langchain.com/public/c5e7a6ad-fdba-478c-88e6-3a388459ce8b/d) 사용할 수 있습니다. 평가를 시작하려면 다음 명령을 실행하세요:

```bash
# LangSmith 데이터셋에서 종합 평가 실행
python tests/run_evaluate.py
```

이렇게 하면 `YOUR_EXPERIMENT_NAME`이라는 이름의 LangSmith 실험 링크가 제공됩니다. 완료되면 Deep Research Bench에 제출할 수 있는 JSONL 파일로 결과를 추출하세요.

```bash
python tests/extract_langsmith_data.py --project-name "YOUR_EXPERIMENT_NAME" --model-name "you-model-name" --dataset-name "deep_research_bench"
```

이렇게 하면 필요한 형식으로 `tests/expt_results/deep_research_bench_model-name.jsonl`이 생성됩니다. 생성된 JSONL 파일을 Deep Research Bench 저장소의 로컬 클론으로 이동하고 평가 제출을 위한 [Quick Start 가이드](https://github.com/Ayanami0730/deep_research_bench?tab=readme-ov-file#quick-start)를 따르세요.

#### 결과 

| 이름 | 커밋 | 요약 | 리서치 | 압축 | 총 비용 | 총 토큰 | RACE 점수 | 실험 |
|------|--------|---------------|----------|-------------|------------|--------------|------------|------------|
| GPT-5 | [ca3951d](https://github.com/langchain-ai/open_deep_research/pull/168/commits) | openai:gpt-4.1-mini | openai:gpt-5 | openai:gpt-4.1 |  | 204,640,896 | 0.4943 | [링크](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-613c-4bda-8bde-f64f0422bbf3/compare?selectedSessions=4d5941c8-69ce-4f3d-8b3e-e3c99dfbd4cc&baseline=undefined) |
| 기본값 | [6532a41](https://github.com/langchain-ai/open_deep_research/commit/6532a4176a93cc9bb2102b3d825dcefa560c85d9) | openai:gpt-4.1-mini | openai:gpt-4.1 | openai:gpt-4.1 | $45.98 | 58,015,332 | 0.4309 | [링크](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-6[…]ons=cf4355d7-6347-47e2-a774-484f290e79bc&baseline=undefined) |
| Claude Sonnet 4 | [f877ea9](https://github.com/langchain-ai/open_deep_research/pull/163/commits/f877ea93641680879c420ea991e998b47aab9bcc) | openai:gpt-4.1-mini | anthropic:claude-sonnet-4-20250514 | openai:gpt-4.1 | $187.09 | 138,917,050 | 0.4401 | [링크](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-6[…]ons=04f6002d-6080-4759-bcf5-9a52e57449ea&baseline=undefined) |
| Deep Research Bench 제출 | [c0a160b](https://github.com/langchain-ai/open_deep_research/commit/c0a160b57a9b5ecd4b8217c3811a14d8eff97f72) | openai:gpt-4.1-nano | openai:gpt-4.1 | openai:gpt-4.1 | $87.83 | 207,005,549 | 0.4344 | [링크](https://smith.langchain.com/o/ebbaf2eb-769b-4505-aca2-d11de10372a4/datasets/6e4766ca-6[…]ons=e6647f74-ad2f-4cb9-887e-acb38b5f73c0&baseline=undefined) |

### 🚀 배포 및 사용

#### LangGraph Studio

[빠른 시작](#-빠른-시작)을 따라 로컬에서 LangGraph 서버를 시작하고 LangGraph Studio에서 에이전트를 테스트하세요.

#### 호스팅 배포

[LangGraph Platform](https://langchain-ai.github.io/langgraph/concepts/#deployment-options)에 쉽게 배포할 수 있습니다.

#### Open Agent Platform

Open Agent Platform(OAP)은 비기술 사용자가 자신만의 에이전트를 구축하고 구성할 수 있는 UI입니다. OAP는 사용자가 자신의 요구 사항과 해결하고자 하는 문제에 가장 적합한 다양한 MCP 도구와 검색 API로 Deep Researcher를 구성할 수 있게 해줍니다.

Open Deep Research를 OAP의 공개 데모 인스턴스에 배포했습니다. API 키만 추가하면 Deep Researcher를 직접 테스트해 볼 수 있습니다! [여기](https://oap.langchain.com)에서 시도해 보세요.

자신만의 OAP 인스턴스를 배포하고 사용자가 사용할 수 있도록 자신만의 커스텀 에이전트(Deep Researcher와 같은)를 만들 수도 있습니다.
1. [Open Agent Platform 배포](https://docs.oap.langchain.com/quickstart)
2. [OAP에 Deep Researcher 추가](https://docs.oap.langchain.com/setup/agents)

### 레거시 구현 🏛️

`src/legacy/` 폴더에는 자동화된 리서치에 대한 대안적 접근 방식을 제공하는 두 가지 초기 구현이 포함되어 있습니다. 현재 구현보다는 성능이 떨어지지만, 딥 리서치에 대한 다양한 접근 방식을 이해하는 데 유용한 아이디어를 제공합니다.

#### 1. Workflow 구현 (`legacy/graph.py`)
- **Plan-and-Execute**: human-in-the-loop 계획을 포함한 구조화된 workflow
- **순차 처리**: 반영과 함께 섹션을 하나씩 생성
- **인터랙티브 제어**: 보고서 계획에 대한 피드백 및 승인 허용
- **품질 중심**: 반복적인 개선을 통한 정확성 강조

#### 2. Multi-Agent 구현 (`legacy/multi_agent.py`)
- **Supervisor-Researcher 아키텍처**: 조정된 multi-agent 시스템
- **병렬 처리**: 여러 researcher가 동시에 작업
- **속도 최적화**: 동시성을 통한 더 빠른 보고서 생성
- **MCP 지원**: 광범위한 Model Context Protocol 통합
