import logging
import os
import tempfile
from typing import List, Optional, Set, Tuple

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.chains.summarize import load_summarize_chain
from langchain_core.language_models import BaseLanguageModel
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.docstore.document import Document
from langchain.prompts import PromptTemplate
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyMuPDFLoader
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Document Intelligence API", version="1.0.0")

# Enable CORS for local frontends (e.g., Vite on 5173) and optional extra origins
allowed_origins = os.getenv("CORS_ALLOW_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in allowed_origins if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ActionItem(BaseModel):
    task: str
    owner: Optional[str] = None
    deadline: Optional[str] = None
    dependencies: List[str] = Field(default_factory=list)


class ActionList(BaseModel):
    actions: List[ActionItem]


def _read_text_bytes(filename: str, data: bytes) -> str:
    if filename.lower().endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    if filename.lower().endswith(".pdf"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            loader = PyMuPDFLoader(tmp_path)
            docs = loader.load()
            parts = [doc.page_content for doc in docs if doc.page_content]
            if not parts:
                raise HTTPException(status_code=400, detail="PDF text could not be extracted")
            return "\n".join(parts)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    raise HTTPException(status_code=400, detail="Only .txt and .pdf files are supported")


def _chunk(text: str) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    return splitter.create_documents([text])


def _dedupe_bullets(text: str) -> List[str]:
    cleaned: List[str] = []
    seen: Set[str] = set()
    for line in text.splitlines():
        normalized = line.lstrip("-• ").strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(normalized)
    return cleaned


def _run_map_reduce(text: str, map_template: str, combine_template: str, llm: BaseLanguageModel) -> str:
    docs = _chunk(text)
    map_prompt = PromptTemplate(input_variables=["text"], template=map_template)
    combine_prompt = PromptTemplate(input_variables=["text"], template=combine_template)
    chain = load_summarize_chain(
        llm=llm,
        chain_type="map_reduce",
        map_prompt=map_prompt,
        combine_prompt=combine_prompt,
        verbose=False,
    )
    result = chain.invoke({"input_documents": docs})
    if isinstance(result, str):
        return result
    return result.get("output_text", "")


class ChatOpenAINoUsage(ChatOpenAI):
    """ChatOpenAI wrapper that drops usage aggregation to avoid combine errors."""

    def _combine_llm_outputs(self, llm_outputs):
        # Ignore usage aggregation; prevent dict addition issues from provider responses.
        return {}


def _build_llm() -> BaseLanguageModel:
    return ChatOpenAINoUsage(model="gpt-4o", temperature=0)


def _make_agent(
    name: str,
    description: str,
    system_instruction: str,
    map_template: str,
    combine_template: str,
    llm: BaseLanguageModel,
) -> AgentExecutor:
    def tool_fn(text: str) -> str:
        return _run_map_reduce(text, map_template, combine_template, llm)

    tool = StructuredTool.from_function(
        name=name,
        description=description,
        func=tool_fn,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_instruction),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )

    agent = create_tool_calling_agent(llm, [tool], prompt)
    return AgentExecutor(agent=agent, tools=[tool], verbose=False)


def _extract_actions_structured(text: str, llm: BaseLanguageModel) -> List[ActionItem]:
    structured_llm = llm.with_structured_output(ActionList)
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are the Action & Dependency Extraction Agent. Extract only concrete, non-duplicated "
                    "tasks with owner, deadline, and dependencies. Do not invent data; leave fields empty when "
                    "unknown. Merge near-duplicates by keeping the most specific phrasing."
                ),
            ),
            (
                "human",
                (
                    "From the text below, list action items as JSON. Each item must include: "
                    "task (string), owner (string or null), deadline (string or null), dependencies "
                    "(array of strings; empty if none). Use concise verb-first tasks, keep dates as written, "
                    "and include cross-task dependencies only when explicit. Avoid repeating the same task. "
                    "Text:\n{text}"
                ),
            ),
        ]
    )

    aggregated: List[ActionItem] = []
    seen: Set[Tuple[str, str, str]] = set()

    for doc in _chunk(text):
        messages = prompt.format_messages(text=doc.page_content)
        try:
            parsed: ActionList = structured_llm.invoke(messages)
        except Exception:
            logger.exception("Structured action extraction failed for a chunk")
            continue

        for item in parsed.actions:
            key = (
                item.task.strip().lower(),
                (item.owner or "").strip().lower(),
                (item.deadline or "").strip().lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            cleaned_deps = [dep.strip() for dep in item.dependencies if dep.strip()]
            aggregated.append(
                ActionItem(
                    task=item.task.strip(),
                    owner=item.owner.strip() if item.owner else None,
                    deadline=item.deadline.strip() if item.deadline else None,
                    dependencies=cleaned_deps,
                )
            )

    return aggregated


@app.post("/analyze")
async def analyze_document(file: UploadFile = File(...)):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    text = _read_text_bytes(file.filename or "", data)
    if not text.strip():
        raise HTTPException(status_code=400, detail="No text content detected")

    llm = _build_llm()

    summary_agent = _make_agent(
        name="context_summary",
        description="Summarizes text preserving intent, constraints, decisions, and outcomes.",
        system_instruction=(
            "You are the Context-Aware Summary Agent. Preserve intent, constraints, critical "
            "decisions, outcomes, dates, and metrics. Respond in 6-10 crisp bullets. Do not repeat "
            "ideas; merge overlaps and prefer the most specific wording."
        ),
        map_template=(
            "Summarize this portion in 4-8 tight bullets. Preserve intent, constraints, decisions, "
            "outcomes, dates, and metrics. Avoid duplication and prefer action-oriented phrasing.\n{text}"
        ),
        combine_template=(
            "Merge the partial summaries into a single concise list (6-10 bullets). Maintain intent, "
            "constraints, decisions, critical outcomes, dates, and metrics. Remove duplicates, merge "
            "near-similar points, and keep the most specific version.\n{text}"
        ),
        llm=llm,
    )

    risks_agent = _make_agent(
        name="risks_extractor",
        description="Finds unresolved questions, missing data, assumptions, and risks.",
        system_instruction=(
            "You are the Risk & Open-Issues Agent. List unresolved questions, missing data, "
            "assumptions, and risks. Focus on potential failure modes and unknowns. Deduplicate "
            "overlapping concerns and keep phrasing concise."
        ),
        map_template=(
            "Identify unresolved questions, missing data, assumptions, and risks in this portion. "
            "Return 3-6 bullets focusing on potential failure modes or unknowns. Collapse "
            "overlapping items and avoid repetition.\n{text}"
        ),
        combine_template=(
            "Combine and refine partial risk lists into 5-10 bullets. Highlight unresolved questions, "
            "missing data, assumptions, and risks; remove duplicates and merge similar issues.\n{text}"
        ),
        llm=llm,
    )

    actions_agent = _make_agent(
        name="actions_extractor",
        description="Extracts concrete action items with owners, deadlines, and dependencies when present.",
        system_instruction=(
            "You are the Action Extraction Agent. Identify concrete, non-duplicated tasks. "
            "Prefer verb-first phrasing, include owner and deadline when stated, and note explicit "
            "dependencies. Do not invent data. Merge near-duplicates by keeping the most specific wording."
        ),
        map_template=(
            "List action items from this portion. Each bullet: task; include owner and deadline when given; "
            "include explicit dependencies. Keep concise and avoid repetition. Return 3-8 bullets.\n{text}"
        ),
        combine_template=(
            "Merge the partial action lists into a single concise set (6-12 bullets). Remove duplicates, merge "
            "near-similar tasks, and preserve owners, deadlines, and dependencies when present.\n{text}"
        ),
        llm=llm,
    )

    summary_raw = summary_agent.invoke({"input": text})["output"].strip()
    summary = _dedupe_bullets(summary_raw)
    logger.info("Summary agent output: %s", summary)
    actions_agent_raw = actions_agent.invoke({"input": text})["output"].strip()
    actions = _dedupe_bullets(actions_agent_raw)
    logger.info("Actions agent output: %s", actions)
    risks_raw = risks_agent.invoke({"input": text})["output"].strip()
    risks = _dedupe_bullets(risks_raw)
    logger.info("Risks agent output: %s", risks)

    return {
        "summary": summary,
        "actions": actions,
        "risks": risks,
    }


@app.get("/health")
async def health_check():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
